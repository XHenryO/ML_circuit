"""Independent checks against the raw frozen grids and supplied rounded reference values."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from inverse.stratified_analysis import (
    CASES,
    DEFAULT,
    OLD,
    RUN,
    TOLS,
    G,
    M,
    digest,
    dump,
    old_digest,
)


def verify(out):
    if not __debug__:
        raise RuntimeError("Checks disabled")

    def read(k):
        return pd.read_csv(out / "tables" / (k + ".csv"))

    meta = json.loads((out / "run_metadata.json").read_text(encoding="utf8"))
    assert meta["v1_digest"] == old_digest()
    for f, h in meta["inputs"].items():
        assert digest(RUN.parents[4] / f) == h, f
    table = read("candidate_metrics").set_index("candidate_uid")
    z = np.load(OLD / "curves.npz")
    tar = np.load(RUN / "targets.npz")
    p = np.load(RUN / "predictions.npz")
    curves = dict(zip(tar["target_uid"], tar["response"]))
    indices = tar["indices"]
    tgt = pd.read_csv(RUN / "targets.csv").set_index("target_uid")

    def mag(v):
        return 10 * np.log10(v.real**2 + v.imag**2)

    def rms(v):
        return math.sqrt(math.fsum(q * q for q in v) / len(v))

    core = np.flatnonzero((tar["frequency_hz"] >= 1e10) & (tar["frequency_hz"] <= 4e10))
    errors = []
    for j, cid in enumerate(z["candidate_uid"]):
        h = z["spectre"][j]
        if not np.isfinite(h).all():
            assert table.loc[cid, "source"] == "missing"
            continue
        t = z["target_uid"][j]
        y = mag(h)
        e = y - mag(curves[t])
        m = table.loc[cid, "method"]
        d = {
            "target": t,
            "method": m,
            "candidate_uid": cid,
            "category": tgt.loc[t, "category"],
            "actual": rms(e),
            "core": rms(e[core]),
            "surrogate": rms(y[indices] - p["quantized_db"][list(p["candidate_uid"]).index(cid)]),
        }
        for k in TOLS:
            assert bool(table.loc[cid, f"success_{k}"]) == (
                table.loc[cid, "op"] == "pass" and max(d["actual"], d["core"]) <= k
            )
        errors.append(d)
    ref = pd.DataFrame(errors)
    full = ref[ref.groupby("target").target.transform("size") == 3]
    tests = {"C": full, "A3": full[full.category != "difficult"], "B": full[full.category == "difficult"]}
    for i, names in enumerate([[], CASES[1:], CASES[:1], CASES]):
        tests[f"D{i}"] = full[~full.target.str.split("|").str[-1].isin(names)]
    comp = read("method_comparison").set_index(["scope", "method"])
    # Rounded external references are checks only. They never enter the estimates.
    refs = {
        ("D0", "surrogate"): [1.0101, 0.4249, 1.7073],
        ("D3", "surrogate"): [0.3542, 0.3732, 0.2644],
        ("A3", "surrogate"): [0.3291, 0.3885, 0.2639],
        ("D0", "actual"): [0.5844, 3.5187, 1.5915],
        ("D3", "actual"): [0.4231, 3.2360, 0.2438],
    }
    checks = []
    diff = []
    for scope, data in tests.items():
        for i, m in enumerate(M):
            q = data[data.method == m]
            for k, fld in [
                ("actual", "true1201_full_pooled"),
                ("surrogate", "surrogate200_full_pooled"),
                ("core", "true1201_core"),
            ]:
                val = rms(q[k])
                diff.append(abs(val - comp.loc[(scope, m), fld]))
                if (scope, k) in refs:
                    check = refs[scope, k][i]
                    checks.append(
                        {
                            "scope": scope,
                            "metric": k,
                            "method": m,
                            "computed": val,
                            "supplied": check,
                            "within_rounding": bool(abs(val - check) < 0.00005),
                        }
                    )
    for cid, vals in [("S4A_117", [6.11, 2.40]), ("S4A_120", [91.62, 95.38])]:
        for key, check in zip(["surrogate", "actual"], vals):
            v = full[full.method == G].set_index("candidate_uid")[key]
            value = 100 * v[cid] ** 2 / math.fsum(v**2)
            checks.append(
                {
                    "scope": "C",
                    "metric": key + "_share_pct",
                    "candidate": cid,
                    "computed": value,
                    "supplied": check,
                    "within_rounding": bool(abs(value - check) < 0.005),
                }
            )
        folder = out / "abnormal_cases" / cid
        assert len(pd.read_csv(folder / "trajectory.csv")) == 1206
        assert len(pd.read_csv(folder / "parameter_comparison.csv")) == 22
        assert len(pd.read_csv(folder / "op_comparison.csv")) == 24
        freq = pd.read_csv(folder / "frequency_response.csv")
        assert len(freq) == 1201 and freq.NN_GNN_pred_db.count() == 200
        np.testing.assert_array_equal(np.flatnonzero(freq.prediction_index), indices)
    assert max(diff) < 1e-10
    ff = read("squared_error_contribution")
    np.testing.assert_allclose(ff.groupby(["scope", "method", "metric"]).share.sum(), 1)
    assert (
        len(
            read("leave_one_out_influence").query("scope=='C' and metric=='true1201_full' and stat=='pooled'")
        )
        == len(full) // 3
    )
    for f in out.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", f.read_text(encoding="utf8")):
            assert (f.parent / link).exists(), link
    imgs = list(out.rglob("*.png"))
    assert len(imgs) >= 23
    for f in imgs:
        with Image.open(f) as im:
            assert min(im.info["dpi"]) >= 300
            im.verify()
        pdf = f.with_suffix(".pdf").read_bytes()
        assert pdf.startswith(b"%PDF") and b"%%EOF" in pdf[-40:]
    res = {
        "verified_rows": len(ref),
        "common_targets": len(full) // 3,
        "pooled_checks": len(diff),
        "max_abs_error": max(diff),
        "image_pairs": len(imgs),
        "csv_files": len(list(out.rglob("*.csv"))),
        "v1_unchanged": True,
        "checks": checks,
    }
    dump(out / "verification.json", res)
    print({k: v for k, v in res.items() if k != "checks"}, [q for q in checks if not q["within_rounding"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT)
    verify(ap.parse_args().out)
