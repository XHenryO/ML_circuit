"""Run in an isolated interpreter with demo first. Read-only on both source experiments."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEMO = ROOT.parent / "demo"
INV = ROOT.parent / "Inverse-main"
sys.path[:0] = [str(DEMO), str(INV / "script")]
import inverse_step4a as old
import unisize_step3c as new
from ctle_dataset_loader import jread, sha, truth
from evaluation.metrics import circuit_metrics
from inverse import evaluation as ev
from inverse.physical_sd import recover
from stage4c_batch_support import BatchDriver, csv_rows, hash_files, require

RUN = ROOT / "results/inverse/STEP3C" / new.RUN
BASE = DEMO / "results/inverse/STEP4A" / old.RUN
RESULTS = INV / "dataset/setup/inverse"
ARCHIVE = DEMO / "reports/inverse_step4a_physical_analysis/tables"
MAN = "spectre_candidate_manifest.json"
KEY = ["topology", "target_uid"]
METRICS = [
    p + "_" + b
    for p in ("true1201", "true200")
    for b in ("full", "core", "lf", "weighted")
]
METHODS = ["NN", "Random_GNN", "NN_GNN", "UniSizeNet"]


def inputs():
    require(
        sha(RUN / MAN)
        == new.DIGEST
        == jread(RUN / "run_metadata.json")["manifest_sha256"]
        and sha(BASE / MAN)
        == old.DIGEST
        == jread(BASE / "run_metadata.json")["manifest_sha256"],
        "Frozen run",
    )
    a, b = jread(BASE / MAN), jread(RUN / MAN)
    new.validate(b)
    require(
        hash_files(BASE, b["config"]["source"]) == b["config"]["source"],
        "Target source changed",
    )
    targets = pd.read_csv(BASE / "targets.csv")
    with np.load(BASE / "targets.npz") as z:
        require(
            np.array_equal(targets.target_uid, z["target_uid"])
            and np.array_equal(z["hz200"], z["frequency_hz"][z["indices"]]),
            "Target UID/grid",
        )
        hz, ix = z["frequency_hz"], z["indices"]
        db = 20 * np.log10(abs(z["response"]))
        require(
            np.allclose(db[:, ix], z["target_db"], atol=1e-8, rtol=0),
            "Target magnitude",
        )
    wanted = {}
    for t, c, y in zip(targets.itertuples(), b["candidates"], db, strict=True):
        k = (t.topology, t.target_uid)
        require(
            k == (c["topology"], c["target_uid"]) and t.category == c["category"],
            "Pairing order",
        )
        wanted[k] = (t.category, y)
    allrows = a["candidates"] + b["candidates"]
    require(
        len(allrows) == 160
        and {(c["topology"], c["target_uid"], c["method"]) for c in allrows}
        == {(*k, m) for k in wanted for m in METHODS},
        "Four-method coverage",
    )
    return allrows, wanted, hz, ix


def published(folder, rows, hz, is_new):
    module = new if is_new else old
    d = folder / "data"
    summary = jread(folder / "summary.json")
    require(
        summary == jread(d / "summary.json")
        and summary["run_id"] == module.RUN
        and set(summary["data_sha256"]) == set(BatchDriver.data_names()),
        "Incomplete publication",
    )
    if is_new:
        stem = next(k for k, v in new.TOPS.items() if v == folder.name)
        driver, _ = new.prepare(stem, new.DEFAULT, True, status_only=True)
        if (folder / "identity.json").exists():
            require(
                jread(folder / "identity.json") == new.identity_for(driver),
                "Return run identity",
            )
        new.verify_data(driver, rows, d)
    manifest = csv_rows(d, "sampling_manifest")
    require(
        [m["sample_id"] for m in manifest] == [c["candidate_uid"] for c in rows]
        and all(
            m["candidate_uid"] == m["sample_id"]
            and truth(m["technical_success"]) is not None
            and int(m["launch_count"]) in (1, 2)
            for m in manifest
        ),
        "Manifest order/status",
    )
    return ev.load_physical(folder, rows, module.DIGEST, hz)


def sd_history(folder, rows, hz):
    # A PSF-only observation is supplemental. It never becomes a completed launch here.
    result = {}
    if not (folder / "identity.json").exists():
        return result
    identity = jread(folder / "identity.json")
    ref = INV / "dataset/setup/stage4/SD-CTLE/stage4b"
    require(
        identity["manifest_sha256"] == old.DIGEST
        and hash_files(ref, identity["reference"]) == identity["reference"],
        "SD identity",
    )
    audit = ARCHIVE / "candidate_identity_validation.csv"
    for c in rows:
        cid = c["candidate_uid"]
        p = folder / "_work_tmp/fixed" / cid
        if not (p / "execution.json").exists():
            continue
        require(
            jread(p / "parameters.json") == dict(c["parameters_si"], sample_id=cid),
            "SD SI",
        )
        if (p / "record.json").is_file():
            rec = old.checked_record(p, cid)
            require(
                not rec["technical_reason"]
                and rec["execution"]["status"] == "completed",
                "Historical SD record",
            )
            raw = np.loadtxt(p / "ac.tsv")
            h = np.load(p / "response.npy")
            source = "checkpoint"
        elif (
            cid == "S4A_026"
            and (p / "psf").exists()
            and audit.exists()
            and len(list(p.parent.glob("S4A_*/record.json"))) >= 25
        ):
            row = pd.read_csv(audit).set_index("candidate_uid").loc[cid]
            require(
                row.deck_sha256 == sha(p / "input.scs")
                and row.execution_sha256 == sha(p / "execution.json")
                and all(
                    sha(p / "psf" / n) == row[n]
                    for n in ("acResp.ac", "dcOp.dc", "dcOpInfo.info")
                ),
                "PSF identity",
            )
            raw, h, rec = recover(INV, p)
            source = "PSF_supplement"
        else:
            continue
        ip, im, op, om = (raw[:, 1::3] + 1j * raw[:, 2::3]).T
        require(
            np.allclose(raw[:, ::3], hz[:, None], rtol=1e-10, atol=0)
            and np.allclose((op - om) / (ip - im), h, rtol=1e-12, atol=0),
            "SD port reconstruction",
        )
        result[cid] = dict(
            ac=h,
            op_pass=truth(rec["validation"]["numeric_op_pass"]),
            power_w=rec["circuit_op"]["p_vdd_w"],
            technical_success=True if source == "checkpoint" else None,
            launches=rec["launch_count"],
            source=source,
        )
    return result


def history(rows, hz):
    result = {}
    for top in new.DIMS:
        batch = [
            c for c in rows if c["topology"] == top and c["method"] != "UniSizeNet"
        ]
        folder = RESULTS / "step4a" / old.RUN / top
        if (folder / "summary.json").is_file():
            result.update(published(folder, batch, hz, False))
        elif top == "SD-CTLE":
            result.update(sd_history(folder, batch, hz))
    return result


def score(rows, physical, wanted, hz, ix):
    output = []
    for c in rows:
        cid = c["candidate_uid"]
        cat, target = wanted[c["topology"], c["target_uid"]]
        item = physical.get(cid, {})
        complete = item.get("technical_success") is not None
        tech = item.get("technical_success")
        op = item.get("op_pass")
        r = dict(
            candidate_uid=cid,
            topology=c["topology"],
            target_uid=c["target_uid"],
            category=cat,
            method=c["method"],
            source=item.get("source", "published" if complete else "missing"),
            complete=complete,
            technical_success=tech,
            launches=item.get("launches"),
            technical_reason=item.get("technical_reason"),
            op=("unknown" if op is None else "pass" if op else "fail")
            if tech
            else "unconfirmed"
            if not complete
            else "NA",
            boundary_corrected=c.get("boundary_corrected"),
            domain=c.get("domain"),
            quantized=any(
                c["parameters_si"][k] != v
                for k, v in c.get("raw_prediction_si", {}).items()
                if k in ("w_finger_m", "l_m", "ws_finger_m", "ls_m")
            )
            if "raw_prediction_si" in c
            else None,
        )
        if tech:
            h = item["ac"]
            require(
                h.shape == hz.shape
                and np.isfinite(h).all()
                and np.isfinite(item["power_w"]),
                "Invalid response/power",
            )
            r["power_w"] = item["power_w"]
            if (abs(h) > 0).all():
                mag = 20 * np.log10(abs(h))
                r.update(ev.errors("true1201", mag, target, hz))
                r.update(ev.errors("true200", mag[ix], target[ix], hz[ix]))
                cm = circuit_metrics(hz, np.stack([mag, target]))
                for k in (
                    "lf_gain_db",
                    "peak_gain_db",
                    "peaking_db",
                    "peak_frequency_ghz",
                    "post_3db_ghz",
                ):
                    r[k] = cm[k].iat[0]
                    r["target_" + k] = cm[k].iat[1]
                r["post_3db_available"] = bool(np.isfinite(cm.post_3db_ghz.iat[0]))
        for tol in ev.TOLERANCES:
            r[f"success_{tol}db"] = (
                bool(
                    tech
                    and op
                    and max(
                        r.get("true1201_full", np.inf), r.get("true1201_core", np.inf)
                    )
                    <= tol
                )
                if complete
                else None
            )
        output.append(r)
    data = pd.DataFrame(output)
    require(not data.duplicated(KEY + ["method"]).any(), "Duplicate target-method")
    return data.reindex(columns=data.columns.union(METRICS + ["power_w"], sort=False))


def summarize(data):
    groups = [("overall", "ALL", data)]
    for k in ("topology", "category"):
        groups.extend((k, label, g) for label, g in data.groupby(k))
    stats, pairs = [], []
    for scope, label, group in groups:
        for method, part in group.groupby("method"):
            n = len(part)
            confirmed = int(part.complete.sum())
            r = dict(
                scope=scope,
                group=label,
                method=method,
                requested=n,
                completed=confirmed,
                missing=n - confirmed,
                coverage=confirmed / n,
                technical_failed=int(part.technical_success.eq(False).sum()),
                op_fail=int(part.op.eq("fail").sum()),
                op_unknown=int(part.op.eq("unknown").sum()),
                op_pass=int(part.op.eq("pass").sum()),
                ac_error_n=int(part.true1201_full.count()),
            )
            for tol in ev.TOLERANCES:
                k = f"success_{tol}db"
                count = int(part[k].eq(True).sum())
                r[k + "_count"] = count
                r[k + "_rate"] = count / n if confirmed == n else None
                r[k + "_lower"] = count / n
                r[k + "_upper"] = (count + n - confirmed) / n
            for k in METRICS + ["power_w"]:
                r[k + "_median"] = (
                    part[k].dropna().median() if part[k].count() else None
                )
            stats.append(r)
        for a, b in combinations(METHODS, 2):
            left, right = [group[group.method == m].set_index(KEY) for m in (a, b)]
            for k in METRICS:
                delta = (right[k] - left[k]).dropna()
                pairs.append(
                    dict(
                        scope=scope,
                        group=label,
                        method_a=a,
                        method_b=b,
                        metric=k,
                        paired_n=len(delta),
                        median_b_minus_a=delta.median() if len(delta) else None,
                        b_better=int((delta < -1e-9).sum()),
                        a_better=int((delta > 1e-9).sum()),
                        tied=int((abs(delta) <= 1e-9).sum()),
                    )
                )
    return pd.DataFrame(stats), pd.DataFrame(pairs)


def evaluate():
    rows, wanted, hz, ix = inputs()
    parent = RESULTS / "step3c" / new.RUN
    pending = [
        str(parent / top / "summary.json")
        for top in new.DIMS
        if not (parent / top / "summary.json").is_file()
    ]
    if pending:
        print("PENDING_SPECTRE", *pending, sep="\n")
        return
    phys = {}
    for top in new.DIMS:
        selected = [
            c for c in rows if c["method"] == "UniSizeNet" and c["topology"] == top
        ]
        phys.update(published(parent / top, selected, hz, True))
    phys.update(history(rows, hz))
    data = score(rows, phys, wanted, hz, ix)
    stats, pairs = summarize(data)
    out = RUN / "physical_analysis"
    out.mkdir(exist_ok=True)
    for name, df in [
        ("candidate_comparison", data),
        ("statistics", stats),
        ("paired_errors", pairs),
    ]:
        df.to_csv(out / (name + ".csv"), index=False)
    status = dict(
        run_id=new.RUN,
        manifest_sha256=new.DIGEST,
        source_sha256=old.DIGEST,
        model_b="COMPLETE",
        comparison="COMPLETE" if data.complete.all() else "PENDING_STEP4A",
        missing=data.loc[~data.complete, "candidate_uid"].tolist(),
    )
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf8")
    print(status, out)


if __name__ == "__main__":
    require(sys.argv[1:] == [new.RUN], "Use step3c.py evaluate")
    evaluate()
