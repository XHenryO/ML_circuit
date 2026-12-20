"""Step 4A frozen run only. Run from demo with python -B -m inverse.physical_analysis."""

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest

from ctle_dataset_loader import jread, sha, truth
from evaluation.metrics import circuit_metrics
from inverse import evaluation as ev
from inverse.physical_sd import recover

DEMO = ev.DEMO
ROOT = DEMO.parent / "Inverse-main"
RUN = DEMO / "results/inverse/STEP4A" / ev.RUN
DB = DEMO / "dataset_4abc"
S = ev.SPECTRE / ev.RUN
DIGEST = "6b8930ca357a916688b97f323d63cd2453bb44a5ce494ba6ee609b71de5be37e"
NN, R, G = "NN", "Random_GNN", "NN_GNN"
METHODS = [NN, R, G]
TOLS = [0.1, 0.25, 0.5, 1, 2]
MET = ["full", "core", "weighted"]
EPS = 1e-9
B = 10000
SEED = 20261219
KEY = ["target_uid", "topology", "category", "method", "candidate_uid"]


def csv(path, **kw):
    return pd.read_csv(path, float_precision="round_trip", **kw)


def dump(path, x):
    path.write_text(
        json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False, default=lambda v: v.item()),
        encoding="utf8",
    )


def save(name, x):
    df = pd.DataFrame(x)
    df.to_csv(OUT / "tables" / (name + ".csv"), index=False)
    return df


def db(x):
    return 20 * np.log10(abs(x))


def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x) ** 2, axis=axis))


def ratio(x, y):
    return x / y if y else np.nan


def corr(x, y, how="spearman"):
    xy = pd.DataFrame({"x": np.array(x, dtype=float), "y": np.array(y, dtype=float)}).dropna()
    return xy.x.corr(xy.y, method=how) if len(xy) >= 3 and xy.nunique().min() > 1 else np.nan


def masks(f):
    return {
        "full": f > 0,
        "lf": f <= 1e8,
        "mid": (f > 1e8) & (f < 5e9),
        "pre": (f >= 5e9) & (f < 1e10),
        "core": (f >= 1e10) & (f <= 4e10),
        "upper": (f > 4e10) & (f <= 6e10),
        "high": f > 6e10,
    }


def errs(x, f):
    v = {k: rms(x[:, i], 1) for k, i in masks(f).items()}
    v["weighted"] = np.hypot(v["full"], v["core"]) / np.sqrt(2)
    v["mae"] = abs(x).mean(1)
    v["max_abs"] = abs(x).max(1)
    v["lf_bias"] = x[:, masks(f)["lf"]].mean(1)
    return pd.DataFrame(v)


def groups(x, keys):
    yield "ALL", "ALL", x
    for key in keys:
        for label, g in x.groupby(key, sort=False):
            yield key, label, g


def deck_check(p, c, design, topo):
    deck = (p / "input.scs").read_text().replace("\\", "")
    names = dict(
        re.findall(r"(\w+)\s*=\s*(\S+)", next(l for l in deck.splitlines() if l.startswith("parameters ")))
    )
    assert all(float(names[x["netlist"]]) == c["parameters_si"][x["field"]] for x in design["parameters"])
    assert all(float(names[k]) == v for k, v in {"Vin": 0.5, "Vdd": 0.9, "Vdc": 0.5, "CL": 4e-14}.items())
    assert all(
        x in deck
        for x in [
            "section=top_tt",
            "temp=27 tnom=27",
            "phase=180",
            "phase=0",
            "acResp ac start=100k stop=100G dec=200",
            "dc=ibias",
        ]
    )
    for dev in topo["devices"]:
        line = next(l for l in deck.splitlines() if l.startswith(dev["name"] + " ("))
        suffix = "s" if dev["name"] in ["M6", "M7"] else ""
        assert {"multi=1", "nr=8", "wr=W" + suffix, "lr=L" + suffix} <= set(line.split())
        assert "(" + " ".join(dev[k] for k in "dgsb") + ")" in line
    if c["topology"] == "CTLE-Path":
        assert deck.count("I14 (net5 0) isource dc=ibiass type=dc") == 1


def audit():
    meta = jread(RUN / "run_metadata.json")
    doc = jread(RUN / "spectre_candidate_manifest.json")
    assert sha(RUN / "spectre_candidate_manifest.json") == meta["manifest_sha256"] == DIGEST
    assert all(sha(RUN / f) == h for f, h in doc["files"].items())
    assert doc["run_id"] == meta["run_id"] == ev.RUN and doc["checkpoint_sha256"] == meta["checkpoint_sha256"]
    assert sha(DB / "data_splits.npz") == meta["identity"]["data"]["signature"]["split_sha"]
    x = csv(RUN / "candidate_results.csv")
    cp = csv(RUN / "candidate_parameters.csv")
    tg = csv(RUN / "targets.csv").set_index("target_uid", verify_integrity=True)
    assert len(tg) == 40 and len(x) == x.candidate_uid.nunique() == 120 and set(x.target_uid) == set(tg.index)
    assert all(set(u.method) == set(METHODS) and len(u) == 3 for _, u in x.groupby("target_uid"))
    assert (x.groupby(["method", "topology"]).size() == 10).all()
    assert np.array_equal(x.topology, tg.loc[x.target_uid].topology)
    x["category"] = tg.loc[x.target_uid].category.values
    x["short"] = x.target_uid.str.split("|").str[-1]
    x["target_power_w"] = tg.loc[x.target_uid].power_w.values
    x["difficulty_rmse_db"] = tg.loc[x.target_uid].difficulty_rmse_db.values
    z = np.load(RUN / "targets.npz")
    f, ix = z["frequency_hz"], z["indices"]
    assert len(ix) == 200 and len(f) == 1201 and (np.diff(f) > 0).all() and (np.diff(ix) > 0).all()
    assert np.allclose(f[[0, -1]], [1e5, 1e11]) and list(ix) == meta["identity"]["data"]["indices"]
    assert np.array_equal(z["target_uid"], tg.index) and np.array_equal(z["hz200"], f[ix])
    np.testing.assert_allclose(db(z["response"])[:, ix], z["target_db"], atol=1e-8)
    target = z["response"][tg.index.get_indexer(x.target_uid)]
    pred = np.load(RUN / "predictions.npz")
    assert np.array_equal(pred["candidate_uid"], x.candidate_uid) and np.array_equal(pred["hz200"], f[ix])
    H = np.full(target.shape, np.nan + 1j * np.nan)
    ids = []
    aux = []
    info = []
    for top, u in x.groupby("topology", sort=False):
        folder = S / top
        identity = jread(folder / "identity.json")
        ref = ROOT / "dataset/setup/stage4" / top / "stage4b"
        assert identity["manifest_sha256"] == DIGEST
        assert all(sha(ref / k) == v for k, v in identity["reference"].items()), top
        topo = jread(ref / "topology.json")
        design = jread(DB / top / "design.json")
        paths = {p.parent.name: p.parent for p in folder.rglob("execution.json")}
        published = (folder / "summary.json").exists()
        if published:
            summ = jread(folder / "summary.json")
            assert summ == jread(folder / "data/summary.json") and summ["run_id"] == ev.RUN
            phys = ev.load_physical(folder, [doc["candidates"][i] for i in u.index], DIGEST, f)
            manifest = csv(folder / "data/sampling_manifest.csv").set_index("sample_id")
            assert list(manifest.index) == list(u.candidate_uid)
            assert np.array_equal(np.load(folder / "data/frequency.npy"), f)
            assert list(csv(folder / "data/response_metrics.csv").sample_id) == list(manifest.index)
            assert list(csv(folder / "data/mos_op.csv").sample_id.unique()) == list(manifest.index)
        for i, r in u.iterrows():
            c = doc["candidates"][i]
            cid = r.candidate_uid
            keys = ["candidate_uid", "target_uid", "topology", "method", "init_uid", "prediction_row"]
            assert all(c[k] == r[k] for k in keys) and c["prediction_row"] == i
            assert all(c[k] == cp.loc[i, k] for k in keys[:4])
            assert c["parameters_si"] == json.loads(r.quantized_si) and all(
                cp.loc[i, k] == v for k, v in c["parameters_si"].items()
            )
            assert c["config_sha256"] == meta["config_sha256"] == doc["files"]["optimization_config.yaml"]
            assert c["design_sha256"] == sha(DB / top / "design.json")
            if published:
                assert all(manifest.loc[cid, k] == c[k] for k in keys + ["config_sha256", "design_sha256"])
            ident = {k: c[k] for k in keys + ["config_sha256", "design_sha256"]}
            ident.update(
                manifest_sha256=DIGEST,
                windows_ok=True,
                linux_mapping="published" if published else "via UID + manifest",
                si_verified=False,
            )
            ids.append(ident)
            if cid not in paths:
                assert not published
                info.append({"source": "missing", "ac_valid": False, "op": "unknown", "launches_observed": 0})
                ident.update(linux_mapping="unavailable")
                continue
            p = paths[cid]
            assert jread(p / "parameters.json") == dict(c["parameters_si"], sample_id=cid)
            assert (
                jread(p / "execution.json")["status"] == "completed"
                and jread(p / "execution.json")["returncode"] == 0
            )
            deck_check(p, c, design, topo)
            ident.update(
                si_verified=True, deck_sha256=sha(p / "input.scs"), execution_sha256=sha(p / "execution.json")
            )
            if (p / "record.json").exists():
                rec = jread(p / "record.json")
                digest = rec.pop("record_sha256")
                assert (
                    digest
                    == hashlib.sha256(
                        (
                            json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
                        ).encode()
                    ).hexdigest()
                )
                assert (
                    rec["sample_id"] == cid
                    and rec["manifest_sha256"] == DIGEST
                    and not rec["technical_reason"]
                )
                assert (
                    rec["execution"] == jread(p / "execution.json")
                    and rec["deck_sha256"] == ident["deck_sha256"]
                )
                assert sha(p / "response.npy") == rec["response_sha256"]
                ident.update(record_sha256=digest, response_sha256=rec["response_sha256"])
                raw = np.loadtxt(p / "ac.tsv")
                h = np.load(p / "response.npy")
                source = "published" if published else "checkpoint"
            else:
                assert cid == "S4A_026" and not published
                raw, h, rec = recover(ROOT, p)
                source = "PSF_supplement"
                ident.update({file.name: sha(file) for file in (p / "psf").glob("*") if file.is_file()})
            assert len(rec["mos_op"]) == len(topo["devices"])
            assert all(
                np.isfinite(float(m[k]))
                for m in rec["mos_op"]
                for k in ["vgs_v", "vds_v", "vth_v", "vdsat_v", "id_a", "gm_s", "gds_s"]
            )
            assert raw.shape == (1201, 12) and np.isfinite(raw).all()
            grid_error = abs(raw[:, ::3] / f[:, None] - 1).max()
            assert grid_error < 1e-10 and (abs(h) > 0).all() and np.isfinite(h).all()
            ip, im, op, om = (raw[:, 1::3] + 1j * raw[:, 2::3]).T
            assert np.allclose(ip, 0.5) and np.allclose(im, -0.5)
            direct = (op - om) / (ip - im)
            np.testing.assert_allclose(h, direct, rtol=1e-12, atol=0)
            ident.update(
                max_axis_rel=grid_error,
                max_mag_diff_db=abs(db(direct) - db(h)).max(),
                max_phase_diff_deg=abs(np.angle(direct / h, deg=True)).max(),
                source=source,
            )
            v = rec["validation"]
            circuit = rec["circuit_op"]
            passed = truth(v["numeric_op_pass"])
            assert all(
                truth(v[k])
                for k in ["parameter_valid", "ac_data_pass", "frequency_grid_pass", "op_data_pass"]
            )
            assert passed is not None and np.isfinite(circuit["p_vdd_w"])
            if published:
                assert np.array_equal(h, phys[cid]["ac"]) and passed == phys[cid]["op_pass"]
                assert (
                    circuit["p_vdd_w"] == phys[cid]["power_w"]
                    and manifest.loc[cid, "deck_sha256"] == ident["deck_sha256"]
                )
            H[i] = h
            info.append(
                {
                    "source": source,
                    "ac_valid": True,
                    "launches_observed": rec["launch_count"],
                    "op": "pass" if passed else "fail",
                    "power_mw": circuit["p_vdd_w"] * 1e3,
                    "reason": v["failure_reason"],
                    "warning_count": v["warning_count"],
                    "lf_phase_deg": np.angle(h[0], deg=True),
                    "simulation_s": v["simulation_time_s"],
                }
            )
            if top == "CTLE-Path":
                assert circuit["i_ibiass1_a"] == c["parameters_si"]["ibiass_a"]
                extra = {
                    "candidate_uid": cid,
                    "i14_a": circuit["i_ibiass1_a"],
                    "init_ibiass_a": json.loads(r.init_si)["ibiass_a"],
                    "vout_cm_v": circuit["vout_cm_v"],
                }
                for m in rec["mos_op"]:
                    if m["device_name"] in ["M6", "M7"]:
                        extra.update(
                            {
                                m["device_name"] + "_" + k: m[k]
                                for k in [
                                    "gm_s",
                                    "vgs_v",
                                    "vds_v",
                                    "id_a",
                                    "saturation_margin_v",
                                    "region_raw",
                                ]
                            }
                        )
                aux.append(extra)
    assert list(x.candidate_uid) == [e["candidate_uid"] for e in ids]
    save("candidate_identity_validation", ids)
    assert x.quantized_si.nunique() == 119
    assert (
        np.array_equal(H[4], H[16])
        and x.init_uid[4] == x.init_uid[16]
        and x.target_uid[4] != x.target_uid[16]
    )
    return pd.concat([x, pd.DataFrame(info)], axis=1), f, ix, target, pred, H, pd.DataFrame(aux)


def historical(x, f, target):
    meta = jread(RUN / "run_metadata.json")["identity"]
    assert (
        sha(DB / "splits.csv") == meta["splits_csv"]
        and sha(DB / "manifest.json") == meta["data"]["signature"]["manifest_sha"]
    )
    checks = jread(DB / "manifest.json")["files"]
    split = csv(DB / "splits.csv").set_index("uid", verify_integrity=True)
    init = np.empty_like(target)
    details = []
    for top, g in x.groupby("topology", sort=False):
        folder = DB / top
        assert all(
            sha(folder / k) == checks[top + "/" + k]
            for k in ["dataset.csv", "design.json", "ac_response.npz"]
        )
        cfg = jread(folder / "design.json")
        keys = cfg["order"]
        dataset = csv(folder / "dataset.csv", usecols=["uid", "power_w", *keys]).set_index(
            "uid", verify_integrity=True
        )
        frame = split.loc[dataset.index]
        pool = frame.query("split=='train' and ac_valid and numeric_op_pass")
        assert (
            frame.loc[g.init_uid].index.isin(pool.index).all()
            and frame.loc[g.target_uid].split.eq("val").all()
        )
        with np.load(folder / "ac_response.npz") as z:
            assert np.array_equal(z["frequency"], f) and np.array_equal(z["sample_ids"], dataset.index)
            ii = frame.loc[g.init_uid].merged_row.values
            tt = frame.loc[g.target_uid].merged_row.values
            for k, y in [("H_real", target.real), ("H_imag", target.imag)]:
                a = z[k]
                np.testing.assert_array_equal(a[tt], y[g.index])
                (init.real if k == "H_real" else init.imag)[g.index] = a[ii]
        sp = {j["field"]: j for j in cfg["parameters"]}
        for i, r in g.iterrows():
            start = dataset.loc[r.init_uid]
            orig = json.loads(r.init_si)
            final = json.loads(r.quantized_si)
            assert all(start[k] == orig[k] for k in keys)
            bounds = cfg["sampling"][r.init_stage]["groups"][r.init_group]["bounds_si"]
            local = dataset.loc[
                pool[(pool.stage == r.init_stage) & (pool.sampling_group == r.init_group)].index, keys
            ]
            at = {"group": [], "train": [], "radius_only": []}
            low, high = map(json.loads, [r.local_min_si, r.local_max_si])
            close = lambda a, b: np.isclose(a, b, rtol=1e-9, atol=0)
            hit = []
            for k in keys:
                b = bounds.get(k, (sp[k]["min"], sp[k]["max"]))
                if isinstance(b, dict):
                    b = [b["lower"], b["upper"]]
                if close(final[k], low[k]) or close(final[k], high[k]):
                    hit.append(k)
                    if any(close(final[k], y) for y in b):
                        at["group"].append(k)
                    if any(close(final[k], y) for y in [local[k].min(), local[k].max()]):
                        at["train"].append(k)
                    if k not in at["group"] + at["train"]:
                        at["radius_only"].append(k)
            assert len(hit) == r.boundary_count
            change = {k: final[k] / orig[k] - 1 for k in keys}
            details.append(
                dict(
                    init_db_power_mw=start.power_w * 1000,
                    init_op="pass",
                    rms_relative_change=rms(list(change.values())),
                    largest_change=max(change, key=lambda k: abs(change[k])),
                    **{k + "_fields": ",".join(v) for k, v in at.items()},
                )
            )
    ref = np.load(RUN / "nn_responses.npz")
    assert np.array_equal(ref["candidate_uid"], x[x.method == NN].candidate_uid) and np.array_equal(
        ref["frequency_hz"], f
    )
    np.testing.assert_array_equal(ref["response"], init[x.method.eq(NN)])
    return init, pd.DataFrame(details)


def history(x):
    h = csv(RUN / "optimization_history.csv")
    a = csv(RUN / "all_starts.csv")
    keys = ["target_uid", "method", "start"]
    assert len(a) == 240 and a.selected.sum() == 80 and len(h) == 48240
    assert h.groupby(keys).iteration.apply(lambda v: np.array_equal(v, np.arange(201))).all()
    assert np.isfinite(h.loss_db2).all()
    path = h[h.target_uid.str.startswith("CTLE-Path")]
    assert len(path) == 12060 and (path.grad_ibiass_a == 0).all()
    s = a[a.selected].set_index(keys, verify_integrity=True)
    sel = x[x.method != NN].set_index(keys)
    for col in ["init_uid", "best_iteration", "quantized_si", "loss_db2"]:
        assert s.loc[sel.index, col].equals(sel[col])
    hh = h.groupby(keys).loss_db2
    np.testing.assert_allclose(hh.min().loc[sel.index], sel.continuous_loss_db2, atol=1e-8)
    recent = h[h.iteration <= 180].groupby(keys).loss_db2.min() - hh.min()
    x["last20_drop_db2"] = [
        recent.loc[(r.target_uid, r.method, r.start)] if r.method != NN else np.nan for r in x.itertuples()
    ]


def circuit(a, f):
    good = np.isfinite(a).all(1)
    d = circuit_metrics(f, a[good])
    d.index = np.where(good)[0]
    for ghz in [10, 25, 40, 50]:
        d[f"gain_{ghz}ghz_db"] = [np.interp(np.log10(ghz * 1e9), np.log10(f), z) for z in a[good]]
    return d.reindex(range(len(a)))


def build():
    x, f, ix, target, pred, H, aux = audit()
    init, detail = historical(x, f, target)
    history(x)
    t = db(target)
    p = pred["quantized_db"]
    h = db(H)
    b = db(init)
    j = f[ix]
    existing = csv(OUT / "evaluation/candidate_comparison.csv")
    assert np.array_equal(existing.candidate_uid, x.candidate_uid)
    x = pd.concat(
        [
            x,
            detail,
            existing[["novel_vs_all_train", "legal_grid_and_box", "delta_relative", "max_relative_change"]],
        ],
        axis=1,
    )
    raw = {
        "pred200": (p - t[:, ix], j),
        "true200": (h[:, ix] - t[:, ix], j),
        "true1201": (h - t, f),
        "surrogate200": (p - h[:, ix], j),
        "init1201": (b - t, f),
        "init200": (b[:, ix] - t[:, ix], j),
        "initial_pred": (pred["initial_db"] - t[:, ix], j),
        "continuous": (pred["continuous_db"] - t[:, ix], j),
    }
    x = pd.concat([x] + [errs(y, hz).add_prefix(k + "_") for k, (y, hz) in raw.items()], axis=1)
    for key, col in [
        ("pred200", "loss_db2"),
        ("initial_pred", "initial_pred_loss_db2"),
        ("continuous", "continuous_loss_db2"),
        ("init200", "init_true_loss_db2"),
    ]:
        np.testing.assert_allclose(x[key + "_weighted"] ** 2, x[col], atol=1e-8)
    for col in existing:
        if col.startswith(("pred200_", "true1201_", "true200_", "surrogate200_")):
            mask = existing[col].notna()
            np.testing.assert_allclose(x.loc[mask, col], existing.loc[mask, col], atol=1e-11, rtol=0)
    x["gap200"] = x.true200_full - x.pred200_full
    x["gap1201"] = x.true1201_full - x.pred200_full
    x["op_pass"] = x.op.eq("pass")
    x["technical_success"] = x.ac_valid
    x["gain_from_start"] = x.init1201_weighted - x.true1201_weighted
    x["pred_drop_db2"] = x.initial_pred_loss_db2 - x.loss_db2
    x["pred_drop_db"] = x.initial_pred_weighted - x.pred200_weighted
    x["quantization_delta_db"] = x.pred200_weighted - x.continuous_weighted
    x["boundary"] = x.boundary_count > 0
    for k in TOLS:
        for pre in ["pred200", "true200", "true1201"]:
            x[f"{pre}_ok_{k}"] = (x[pre + "_full"] <= k) & (x[pre + "_core"] <= k)
        x[f"success_{k}"] = x.ac_valid & x.op_pass & x[f"true1201_ok_{k}"]
        if k != 0.1:
            mask = x.source.eq("published")
            assert np.array_equal(x.loc[mask, f"success_{k}"], existing.loc[mask, f"success_{k}db"])
    for m, v in zip(METHODS, [[3, 22, 33, 38], [1, 5, 10, 24], [36, 37, 38, 39]]):
        assert [x.loc[x.method == m, f"pred200_ok_{k}"].sum() for k in TOLS[1:]] == v
    np.savez_compressed(
        OUT / "curves.npz",
        candidate_uid=x.candidate_uid.to_numpy(str),
        target_uid=x.target_uid.to_numpy(str),
        frequency_hz=f,
        indices=ix,
        target=target,
        initial=init,
        pred_db=p,
        spectre=H,
    )
    c = {
        k: circuit(y, hz)
        for k, y, hz in [
            ("target", t, f),
            ("actual", h, f),
            ("init", b, f),
            ("target200", t[:, ix], j),
            ("pred200", p, j),
            ("actual200", h[:, ix], j),
        ]
    }
    cols = [k for k in c["target"] if k.endswith("_db") or k in ("peak_frequency_ghz", "post_3db_ghz")]
    cf = pd.concat([x[KEY]] + [v.add_prefix(k + "_") for k, v in c.items()], axis=1)
    save("circuit_values", cf)
    stats = []
    statuses = []
    for scope, label, g in groups(x, ["method", "topology"]):
        ii = g.index
        for k, v in c.items():
            for fld in ["peak_location", "crossing_status"]:
                for state, n in v.loc[ii, fld].fillna("unavailable").value_counts().items():
                    statuses.append(
                        {"scope": scope, "label": label, "curve": k, "field": fld, "status": state, "n": n}
                    )
        for a, y in [
            ("pred200", "target200"),
            ("actual", "target"),
            ("pred200", "actual200"),
            ("actual200", "target200"),
            ("actual200", "actual"),
            ("target200", "target"),
        ]:
            for col in cols:
                delta = (c[a].loc[ii, col] - c[y].loc[ii, col]).dropna()
                e = abs(delta)
                stats.append(
                    {
                        "scope": scope,
                        "label": label,
                        "comparison": a + "-" + y,
                        "metric": col,
                        "n": len(e),
                        "bias": delta.mean(),
                        "mae": e.mean(),
                        "median": e.median(),
                        "p90": e.quantile(0.9),
                        "p95": e.quantile(0.95),
                        "maximum": e.max(),
                    }
                )
    save("circuit_metric_comparison", stats)
    save("circuit_status", statuses)
    diff = h - b
    phase = np.full_like(h, np.nan)
    ok = x.ac_valid.values
    phase[ok] = np.angle(H[ok] / init[ok], deg=True)
    repro = pd.concat(
        [
            x[
                KEY
                + [
                    "source",
                    "init_uid",
                    "init_si",
                    "quantized_si",
                    "init_op",
                    "op",
                    "init_db_power_mw",
                    "power_mw",
                ]
            ],
            errs(diff, f),
            cf.filter(regex="^(init_|actual_)"),
        ],
        axis=1,
    )
    repro["phase_max_deg"] = abs(phase).max(1)
    repro["phase_rms_deg"] = rms(phase, 1)
    repro["power_delta_mw"] = x.power_mw - x.init_db_power_mw
    for col in cols:
        repro["delta_" + col] = c["actual"][col] - c["init"][col]
    save("nn_simulation_reproducibility", repro[x.method == NN])
    for key in ["lf_gain_db", "peaking_db"]:
        x["match_" + key] = c["actual"][key] - c["target"][key]
        x["proxy_" + key] = c["pred200"][key] - c["actual200"][key]
    aux["delta_ibiass_a"] = aux.i14_a - aux.init_ibiass_a
    x["initial_phase_deg"] = np.angle(init[:, 0], deg=True)
    x["target_phase_deg"] = np.angle(target[:, 0], deg=True)
    x["phase_change_deg"] = np.angle(H[:, 0] * init[:, 0].conjugate(), deg=True)
    save("path_special_analysis", x.merge(aux, on="candidate_uid", validate="one_to_one"))
    save("candidate_physical_results", x)
    save("op_failures", x[x.op == "fail"])
    return x, raw


def summarize(x, raw):
    audits = []
    bands = []
    freq = []
    perf = []
    rates = []
    conf = []
    gap = []
    scopes = list(groups(x, ["topology", "category", "op"]))
    scopes += [
        ("evidence", k, y)
        for k, y in [
            ("published", x[x.source == "published"]),
            ("record_or_published", x[x.source.isin(["checkpoint", "published"])]),
            ("common", x[x.groupby("target_uid").ac_valid.transform("all")]),
            ("new", x[x.method != NN]),
            ("without_path", x[x.topology != "CTLE-Path"]),
            ("exclude_PATH_4C_D_001218", x[x.short != "PATH_4C_D_001218"]),
        ]
    ]
    for scope, label, z in scopes:
        for m, g in [("ALL", z), *z.groupby("method")]:
            v = g[g.ac_valid]
            n = len(g)
            nv = len(v)
            idn = {"scope": scope, "label": label, "method": m, "n": n, "valid": nv}
            audits.append(
                dict(
                    **idn,
                    published=(g.source == "published").sum(),
                    checkpoint=(g.source == "checkpoint").sum(),
                    psf=(g.source == "PSF_supplement").sum(),
                    launches_observed=g.launches_observed.sum(),
                    technical_success=nv,
                    technical_failure_observed=0,
                    retries_observed=(g.launches_observed - 1).clip(lower=0).sum(),
                    missing=n - nv,
                    op_pass=g.op_pass.sum(),
                    op_fail=(g.op == "fail").sum(),
                    op_unknown=n - nv,
                    nonfinite_observed=0,
                    si_mismatch_observed=0,
                    axis_mismatch_observed=0,
                )
            )
            if nv:
                res = dict(
                    **idn,
                    tech_rate=nv / n,
                    op_count=g.op_pass.sum(),
                    op_rate=g.op_pass.mean(),
                    power_mw=v.power_mw.mean(),
                    power_median_mw=v.power_mw.median(),
                    success_power_mw=v[v.success_1].power_mw.mean(),
                    optimization_s=g.optimization_s.sum(),
                    query_s=g.query_s.sum(),
                    mae=v.true1201_mae.mean(),
                    max_abs=v.true1201_max_abs.max(),
                    mean=v.true1201_full.mean(),
                    p50=v.true1201_full.median(),
                    p90=v.true1201_full.quantile(0.9),
                    p95=v.true1201_full.quantile(0.95),
                    maximum=v.true1201_full.max(),
                    gap_mean=v.gap200.mean(),
                    pred_all=rms(g.pred200_full),
                    **{
                        col: rms(v[col])
                        for col in x
                        if col.startswith(("true1201_", "pred200_", "true200_", "surrogate200_"))
                        and col.split("_")[-1] in MET + ["lf"]
                    },
                )
                perf.append(res)
                for key in ("true1201", "surrogate200", "true200"):
                    y, hz = raw[key]
                    y = y[v.index]
                    if key == "surrogate200":
                        freq.append(
                            pd.DataFrame(
                                dict(**idn, hz=hz, bias=y.mean(0), rmse=rms(y, 0), mae=abs(y).mean(0))
                            )
                        )
                    for name, mask in masks(hz).items():
                        e = y[:, mask]
                        a = rms(e, 1)
                        bands.append(
                            dict(
                                **idn,
                                kind=key,
                                band=name,
                                points=mask.sum(),
                                rmse=rms(e),
                                bias=e.mean(),
                                mae=abs(e).mean(),
                                mean=a.mean(),
                                p50=np.median(a),
                                p90=np.quantile(a, 0.9),
                                p95=np.quantile(a, 0.95),
                                max_abs=abs(e).max(),
                                abs_p50=np.median(abs(e)),
                                abs_p90=np.quantile(abs(e), 0.9),
                                abs_p95=np.quantile(abs(e), 0.95),
                            )
                        )
                a = v.gap200
                gap.append(
                    dict(
                        **idn,
                        mean=a.mean(),
                        median=a.median(),
                        positive=(a > 0).mean(),
                        negative=(a < 0).mean(),
                        p90=a.quantile(0.9),
                        p95=a.quantile(0.95),
                        maximum=a.max(),
                        minimum=a.min(),
                        optimistic=x.loc[a.idxmax(), "candidate_uid"],
                        conservative=x.loc[a.idxmin(), "candidate_uid"],
                        pearson=corr(v.pred200_full, v.true200_full, "pearson"),
                        spearman=corr(v.pred200_full, v.true200_full),
                    )
                )
            for k in TOLS:
                pr = g[f"pred200_ok_{k}"]
                a = g[f"true200_ok_{k}"]
                b = g[f"true1201_ok_{k}"]
                ok = g[f"success_{k}"]
                rates.append(
                    dict(
                        **idn,
                        tolerance=k,
                        pred=pr.sum(),
                        pred_verified=(pr & g.ac_valid).sum(),
                        actual200=a.sum(),
                        actual1201=b.sum(),
                        op=g.op_pass.sum(),
                        ac_ok_op_fail=(b & (g.op == "fail")).sum(),
                        op_only=(~b & g.op_pass).sum(),
                        physical=ok.sum(),
                        rate=ok.mean(),
                        upper=(ok.sum() + n - nv) / n,
                        conditional=ratio(ok.sum(), nv),
                        technical_failure_observed=0,
                        missing=n - nv,
                    )
                )
                for version, test in [("A", a), ("B", ok)]:
                    tp = (pr & test).sum()
                    tn = (~pr & ~test & g.ac_valid).sum()
                    fp = (pr & ~test & g.ac_valid).sum()
                    fn = (~pr & test).sum()
                    assert tp + tn + fp + fn == nv
                    conf.append(
                        dict(
                            **idn,
                            tolerance=k,
                            version=version,
                            tp=tp,
                            tn=tn,
                            fp=fp,
                            fn=fn,
                            unverified_positive=(pr & ~g.ac_valid).sum(),
                            precision=ratio(tp, tp + fp),
                            recall=ratio(tp, tp + fn),
                            f1=ratio(2 * tp, 2 * tp + fp + fn),
                            fdr=ratio(fp, tp + fp),
                            false_omission=ratio(fn, tn + fn),
                            precision_lower=ratio(tp, pr.sum()),
                            precision_upper=ratio(tp + pr[~g.ac_valid].sum(), pr.sum()),
                        )
                    )
    save("simulation_audit", audits)
    # Keep the distinction between a raw record and an official publication visible.
    save("evidence_levels", x[KEY + ["source", "launches_observed", "op", "ac_valid"]])
    per = save("performance_by_scope", perf)
    for key, name in [("ALL", "method"), ("topology", "topology"), ("category", "target_category")]:
        save(name + "_comparison", per[(per.scope == key) & (per.method != "ALL")])
    band = save("frequency_band_comparison", bands)
    save("surrogate_error_summary", band[band.kind == "surrogate200"])
    save("surrogate_frequency_error", pd.concat(freq))
    save("prediction_gap", gap)
    save("physical_success_rates", rates)
    save("success_confusion_matrix", conf)
    save(
        "op_power_comparison",
        per[
            [
                "scope",
                "label",
                "method",
                "n",
                "valid",
                "op_count",
                "op_rate",
                "power_mw",
                "power_median_mw",
                "success_power_mw",
            ]
        ],
    )
    save("predicted_vs_actual_success", pd.DataFrame(rates).query("scope=='ALL' and method!='ALL'"))
    return per


def bootstrap(df, rng):
    return np.hstack(
        [
            rng.choice(idx, (B, len(idx)))
            for idx in df.reset_index(drop=True).groupby(["topology", "category"]).indices.values()
        ]
    )


def ci(a, idx):
    return np.quantile(np.asarray(a)[idx].mean(1), [0.025, 0.975])


def exact(a, b):
    return binomtest(int(a), int(a + b)).pvalue if a + b else 1.0


def paired(x):
    rng = np.random.default_rng(SEED)
    stats = []
    gains = []
    success = []
    quad = []
    initstats = []
    initdetail = []
    for A, M in [(G, NN), (G, R), (R, NN)]:
        a, b = [x[x.method == m].set_index("target_uid", verify_integrity=True) for m in [A, M]]
        b = b.loc[a.index]
        pair = a[["topology", "category", "short"]].copy()
        pair["available"] = a.ac_valid & b.ac_valid
        pair["both_op"] = a.op_pass & b.op_pass
        pair["op_change"] = (a.op_pass.astype(int) - b.op_pass.astype(int)).where(pair.available)
        for prefix, u in [("a", a), ("b", b)]:
            for k in [
                "candidate_uid",
                "op",
                "source",
                "pred200_full",
                "true200_full",
                "true1201_full",
                "true1201_core",
                "true1201_weighted",
                "surrogate200_full",
            ]:
                pair[prefix + "_" + k] = u[k]
        tag = A + "_vs_" + M
        if M == NN:
            for code, base, mask in [
                ("A", b, a.method.eq(G)),
                ("B", a, a.method.eq(G)),
                ("C", b, a.method.eq(G) & (a.start == 1)),
                ("D", a, a.method.eq(R)),
            ]:
                if not mask.any():
                    continue
                if code == "C":
                    assert (a.loc[mask, "init_uid"] == b.loc[mask, "init_uid"]).all()
                    assert (a.loc[mask, "init_si"] == b.loc[mask, "init_si"]).all()
                for grid in ["200", "1201"]:
                    for metric in MET:
                        orig = base[("init" if code in "BD" else "true") + grid + "_" + metric][mask]
                        after = a["true" + grid + "_" + metric][mask]
                        d = after - orig
                        initstats.append(
                            {
                                "comparison": code,
                                "grid": grid,
                                "metric": metric,
                                "n": len(d),
                                "valid": d.count(),
                                "improved": (d < -EPS).sum(),
                                "worsened": (d > EPS).sum(),
                                "tied": (d.abs() <= EPS).sum(),
                                "before": orig[d.notna()].mean(),
                                "after": after[d.notna()].mean(),
                                "mean": d.mean(),
                                "median": d.median(),
                            }
                        )
                        initdetail.append(
                            pd.DataFrame(
                                {
                                    "comparison": code,
                                    "grid": grid,
                                    "metric": metric,
                                    "candidate_uid": a.candidate_uid[mask],
                                    "reference_uid": (base.init_uid if code in "BD" else base.candidate_uid)[
                                        mask
                                    ],
                                    "before": orig,
                                    "after": after,
                                    "delta": d,
                                }
                            ).reset_index()
                        )
        for k in TOLS:
            sa = a[f"success_{k}"].astype(int)
            sb = b[f"success_{k}"].astype(int)
            pair[f"success_change_{k}"] = (sa - sb).where(pair.available)
            for scope, z in [("requests_confirmed", pair), ("verified", pair[pair.available])]:
                v = (sa - sb).loc[z.index]
                lo, hi = ci(v, bootstrap(z, rng))
                plus = (v == 1).sum()
                minus = (v == -1).sum()
                success.append(
                    {
                        "pair": tag,
                        "tolerance": k,
                        "scope": scope,
                        "n": len(z),
                        "a": sa.loc[z.index].sum(),
                        "b": sb.loc[z.index].sum(),
                        "delta": v.mean(),
                        "ci_low": lo,
                        "ci_high": hi,
                        "plus": plus,
                        "minus": minus,
                        "mcnemar": exact(plus, minus) if scope == "verified" else np.nan,
                        "missing_min": (v.sum() - (~b.loc[z.index].ac_valid).sum()) / len(z),
                        "missing_max": (v.sum() + (~a.loc[z.index].ac_valid).sum()) / len(z),
                    }
                )
        for metric in MET:
            name = "true1201_" + metric
            pair["delta_" + metric] = a[name] - b[name]
            pair["relative_gain_" + metric] = -pair["delta_" + metric] / b[name].where(b[name] > 1e-6)
            for grid in ["200", "1201"]:
                pred = b["pred200_" + metric] - a["pred200_" + metric]
                actual = b["true" + grid + "_" + metric] - a["true" + grid + "_" + metric]
                eq = (pred.abs() <= EPS) | (actual.abs() <= EPS)
                sign = np.select(
                    [
                        actual.isna(),
                        eq,
                        (pred > 0) & (actual > 0),
                        (pred > 0) & (actual < 0),
                        (pred < 0) & (actual > 0),
                    ],
                    ["unavailable", "tie", "++", "+-", "-+"],
                    default="--",
                )
                gains.append(
                    pd.DataFrame(
                        {
                            "pair": tag,
                            "metric": metric,
                            "grid": grid,
                            "predicted": pred,
                            "actual": actual,
                            "quadrant": sign,
                            "overestimate": pred - actual,
                        }
                    ).reset_index()
                )
                valid = actual.notna()
                plus = (sign == "++").sum()
                rev = (sign == "+-").sum()
                pos = (valid & (pred > EPS)).sum()
                quad.append(
                    {
                        "pair": tag,
                        "metric": metric,
                        "grid": grid,
                        "valid": valid.sum(),
                        "pred_better_all": (pred > EPS).sum(),
                        "pred_better": pos,
                        "actual_better": (actual > EPS).sum(),
                        "both": plus,
                        "reverse": rev,
                        "minus_plus": (sign == "-+").sum(),
                        "minus_minus": (sign == "--").sum(),
                        "ties": (sign == "tie").sum(),
                        "conversion": ratio(plus, pos),
                        "reverse_per_pred": ratio(rev, pos),
                        "reverse_per_valid": rev / valid.sum(),
                        "pred_mean": pred[valid].mean(),
                        "actual_mean": actual.mean(),
                        "overestimate": (pred - actual).mean(),
                    }
                )
        for scope, label, g in list(groups(pair, ["topology", "category"])) + [
            ("sensitivity", "exclude_PATH_4C_D_001218", pair[pair.short != "PATH_4C_D_001218"]),
            (
                "sensitivity",
                "published_only",
                pair[pair.a_source.eq("published") & pair.b_source.eq("published")],
            ),
        ]:
            for subset in ["available", "both_op"]:
                z = g[g[subset]]
                if not len(z):
                    continue
                idx = bootstrap(z, rng)
                for metric in MET:
                    d = z["delta_" + metric]
                    lo, hi = ci(d, idx)
                    imp = (d < -EPS).sum()
                    bad = (d > EPS).sum()
                    rel = z["relative_gain_" + metric]
                    stats.append(
                        {
                            "pair": tag,
                            "scope": scope,
                            "label": label,
                            "subset": subset,
                            "metric": metric,
                            "n": len(g),
                            "valid": len(z),
                            "unavailable": (~g.available).sum(),
                            "excluded_op": g.available.sum() - len(z),
                            "improved": imp,
                            "worsened": bad,
                            "tied": len(z) - imp - bad,
                            "fraction": imp / len(z),
                            "mean": d.mean(),
                            "median": d.median(),
                            "mean_gain": -d.mean(),
                            "median_gain": -d.median(),
                            "mean_abs": d.abs().mean(),
                            "median_abs": d.abs().median(),
                            "winner_mean": -d[d < -EPS].mean(),
                            "winner_median": -d[d < -EPS].median(),
                            "relative_mean": rel.mean(),
                            "relative_median": rel.median(),
                            "best_uid": d.idxmin(),
                            "worst_uid": d.idxmax(),
                            "minimum": d.min(),
                            "maximum": d.max(),
                            "ci_low": lo,
                            "ci_high": hi,
                            "sign_p": exact(imp, bad),
                            "op_gained": (z.op_change == 1).sum(),
                            "op_lost": (z.op_change == -1).sum(),
                            "success_gained": (z.success_change_1 == 1).sum(),
                            "success_lost": (z.success_change_1 == -1).sum(),
                        }
                    )
        save("paired_" + tag.lower(), pair.reset_index())
    save("paired_bootstrap", stats)
    save("paired_success", success)
    save("predicted_gain_vs_actual_gain", pd.concat(gains))
    save("gain_conversion", quad)
    save("initialization_gain_analysis", initstats)
    save("initialization_by_target", pd.concat(initdetail))


def diagnostics(x, raw):
    assoc = []
    strata = []
    contrib = []
    for key in ["true1201", "surrogate200"]:
        y, f = raw[key]
        for m, g in [("ALL", x), *x.groupby("method")]:
            for band, mask in masks(f).items():
                ss = np.nansum(y[g.index][:, mask] ** 2)
                pp = np.nansum(y[g[g.topology == "CTLE-Path"].index][:, mask] ** 2)
                contrib.append(
                    {"kind": key, "method": m, "band": band, "total_ss": ss, "path_ss": pp, "share": pp / ss}
                )
    save("path_sse_share", contrib)
    for name, g in [("ALL", x), ("new", x[x.method != NN]), *x.groupby("method")]:
        for scope, key, u in groups(g, ["topology"]):
            v = u[u.ac_valid].copy()
            v["op_fail"] = v.op.eq("fail")
            for feature in [
                "nearest_train_rms",
                "boundary_count",
                "rms_relative_change",
                "best_iteration",
                "pred_drop_db2",
                "pred_drop_db",
                "initial_pred_weighted",
                "init1201_weighted",
                "quantization_delta_db",
            ]:
                for result in [
                    "true1201_full",
                    "true1201_weighted",
                    "surrogate200_full",
                    "gap200",
                    "op_fail",
                    "success_1",
                    "gain_from_start",
                ]:
                    assoc.append(
                        {
                            "method": name,
                            "topology": key,
                            "feature": feature,
                            "outcome": result,
                            "n": len(v),
                            "rho": corr(v[feature], v[result]),
                        }
                    )
            for k in ["train_fields", "group_fields", "radius_only_fields"]:
                u = u.assign(**{k: u[k].fillna("").ne("")})
            for field in [
                "boundary",
                "train_fields",
                "group_fields",
                "radius_only_fields",
                "convergence",
                "start",
                "boundary_count",
            ]:
                for level, w in u.groupby(field):
                    a = w[w.ac_valid]
                    strata.append(
                        {
                            "method": name,
                            "topology": key,
                            "field": field,
                            "level": level,
                            "n": len(w),
                            "valid": len(a),
                            "op": w.op_pass.sum(),
                            "success": w.success_1.sum(),
                            "rate": w.success_1.mean(),
                            "median": a.true1201_full.median(),
                            "full": rms(a.true1201_full) if len(a) else np.nan,
                            "proxy_median": a.surrogate200_full.median(),
                            "proxy": rms(a.surrogate200_full) if len(a) else np.nan,
                            "weight_median": a.true1201_weighted.median(),
                            "gain": a.gain_from_start.median(),
                        }
                    )
    save("parameter_distance_analysis", assoc)
    save("boundary_analysis", strata)
    chosen = {}

    def pick(r, reason):
        chosen.setdefault(r.short, []).append(reason)

    n, r, g = [x[x.method == m].set_index("target_uid", drop=False) for m in METHODS]
    for metric in ["full", "weighted"]:
        delta = g["true1201_" + metric] - n["true1201_" + metric]
        pick(g.loc[delta.idxmin()], "largest gain " + metric)
        pick(g.loc[delta.idxmax()], "largest loss " + metric)
    pick(
        g.loc[g[g["pred200_ok_0.25"]].true1201_weighted.idxmax()],
        "predicted dual 0.25, largest physical weighted error",
    )
    pick(r.loc[r[r.op_pass].true1201_weighted.idxmin()], "best random")
    pick(n.loc[n.true1201_weighted.idxmin()], "best retrieval")
    for _, v in x[x.success_1].groupby("topology"):
        pick(v.loc[v.surrogate200_full.idxmin()], "closest proxy success")
    for _, v in g[g.success_1].groupby("topology"):
        pick(v.loc[v.true1201_weighted.idxmin()], "best NN_GNN success")
    for _, row in x[x.op == "fail"].iterrows():
        pick(row, "OP fail")
    for k in ["SD_4B_001333", "IND_4A_000731", "ARC_4B_001911", "MP_4A_000767", "PATH_4C_D_001218"]:
        chosen.setdefault(k, []).append("requested")
    case = x[x.short.isin(chosen)].copy()
    case["case_reason"] = case.short.map(lambda k: " / ".join(chosen[k]))
    save("representative_cases", case)


def main():
    global OUT
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEMO / "reports/inverse_step4a_physical_analysis")
    parser.add_argument(
        "--resume-analysis", action="store_true", help="Refresh only a previous physical-analysis directory"
    )
    args = parser.parse_args()
    OUT = args.out.resolve()
    if args.resume_analysis:
        assert OUT.parent == DEMO / "reports" and OUT.name.startswith("inverse_step4a_physical_analysis")
        assert jread(OUT / "evaluation/status.json")["manifest_sha256"] == DIGEST
        if (OUT / "run_metadata.json").exists():
            prior = jread(OUT / "run_metadata.json")
            assert prior["missing"] == sorted(
                set(csv(RUN / "candidate_results.csv").candidate_uid)
                - {p.parent.name for p in S.rglob("execution.json")}
            ), "Evidence changed. Use a fresh --out directory."
    else:
        OUT.mkdir()
    for sub in ["tables", "cases", "figures"]:
        (OUT / sub).mkdir(exist_ok=True)
    ev.evaluate(RUN, ev.SPECTRE, OUT / "evaluation")
    x, raw = build()
    per = summarize(x, raw)
    paired(x)
    diagnostics(x, raw)
    from inverse.physical_figures import plots

    plots(OUT)
    meta = {
        "time_utc": datetime.now(UTC).isoformat(),
        "run_id": ev.RUN,
        "manifest_sha256": DIGEST,
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "inputs": [p.relative_to(DEMO.parent).as_posix() for p in [RUN, S, DB]],
        "bootstrap": B,
        "seed": SEED,
        "strata": ["topology", "category"],
        "command": "python -B -m inverse.physical_analysis " + " ".join(sys.argv[1:]),
        "evidence": x.source.value_counts().to_dict(),
        "missing": x.loc[~x.ac_valid, "candidate_uid"].tolist(),
        "inputs_sha256": {
            p.relative_to(DEMO.parent).as_posix(): sha(p)
            for p in [
                *S.glob("*/summary.json"),
                *S.glob("*/identity.json"),
                RUN / "run_metadata.json",
                DB / "manifest.json",
                *Path(__file__).parent.glob("physical*.py"),
            ]
        },
    }
    dump(OUT / "run_metadata.json", meta)
    payload = {
        "status": "PARTIAL_RETURN" if meta["missing"] else "COMPLETE",
        "evidence": meta["evidence"],
        "missing": meta["missing"],
        "methods": per.query("scope=='ALL' and method!='ALL'").to_dict("records"),
    }
    for table in [
        "physical_success_rates",
        "paired_bootstrap",
        "gain_conversion",
        "paired_success",
        "success_confusion_matrix",
    ]:
        v = csv(OUT / "tables" / (table + ".csv"))
        if "scope" in v and table != "paired_success":
            v = v[v.scope == "ALL"]
        payload[table] = json.loads(v.to_json(orient="records", double_precision=12))
    dump(OUT / "analysis_summary.json", payload)
    print(payload["status"], meta["evidence"], meta["missing"])


if __name__ == "__main__":
    main()
