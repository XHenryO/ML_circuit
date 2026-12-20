"""Independent scalar replay from four port traces, plus deliverable checks."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from inverse.physical_sd import decode

DEMO = Path(__file__).resolve().parents[1]
RUN = "run_20261219T145748Z"
BASE = DEMO / "results/inverse/STEP4A" / RUN
S = DEMO.parent / "Inverse-main/dataset/setup/inverse/step4a" / RUN


def check(out):
    if not __debug__:
        raise RuntimeError("Use assertions")

    def read(k):
        return pd.read_csv(out / "tables" / (k + ".csv"))

    z = np.load(BASE / "targets.npz")
    pred = np.load(BASE / "predictions.npz")
    targets = dict(zip(z["target_uid"], z["response"]))
    indices = list(z["indices"])
    core = [i for i, f in enumerate(z["frequency_hz"]) if 1e10 <= f <= 4e10]
    cc = [i for i, j in enumerate(indices) if j in core]

    def rmse(e):
        return math.sqrt(math.fsum(y * y for y in e) / len(e))

    def mag(h):
        return 10 * math.log10(h.real * h.real + h.imag * h.imag)

    paths = {p.parent.name: p.parent for p in S.rglob("execution.json")}
    data = read("candidate_physical_results").set_index("candidate_uid")
    assert len(data) == 120
    maxdiff = 0
    store = {}
    for c in json.loads((BASE / "spectre_candidate_manifest.json").read_text())["candidates"]:
        uid = c["candidate_uid"]
        row = data.loc[uid]
        if uid not in paths:
            assert row.source == "missing" and pd.isna(row.true1201_full)
            continue
        p = paths[uid]
        if (p / "ac.tsv").exists():
            raw = np.loadtxt(p / "ac.tsv")
            v = json.loads((p / "record.json").read_text())["validation"]
            op = str(v["numeric_op_pass"]).lower() in ("true", "pass", "1")
        else:
            raw, _ = decode(p)
            op = row.op == "pass"  # no independent OP extraction here
        act = [
            mag((complex(v[7], v[8]) - complex(v[10], v[11])) / (complex(v[1], v[2]) - complex(v[4], v[5])))
            for v in raw
        ]
        target = list(map(mag, targets[c["target_uid"]]))
        pr = pred["quantized_db"][list(pred["candidate_uid"]).index(uid)]
        diff = [a - b for a, b in zip(act, target, strict=True)]
        short = [diff[i] for i in indices]
        pe = [a - target[b] for a, b in zip(pr, indices)]
        err = {}
        score = {}
        for name, e, mask in [
            ("true1201", diff, core),
            ("true200", short, cc),
            ("pred200", pe, cc),
            ("surrogate200", [a - act[b] for a, b in zip(pr, indices)], cc),
        ]:
            full = rmse(e)
            mid = rmse([e[i] for i in mask])
            score[name] = max(full, mid)
            for band, num in [("full", full), ("core", mid), ("weighted", math.sqrt((full**2 + mid**2) / 2))]:
                col = name + "_" + band
                maxdiff = max(maxdiff, abs(num - row[col]))
                err[col] = num
        for k in [0.1, 0.25, 0.5, 1, 2]:
            err[f"success_{k}"] = op and score["true1201"] <= k
            assert row[f"success_{k}"] == err[f"success_{k}"]
        store[c["target_uid"], c["method"]] = err
    assert maxdiff < 1e-10
    methods = {}
    for m, v in read("method_comparison").set_index("method").iterrows():
        obs = [rec for (_, k), rec in store.items() if k == m]
        methods[m] = {k: int(sum(item[k] for item in obs)) for k in obs[0] if k.startswith("success")}
        for k in obs[0]:
            if not k.startswith("success"):
                assert abs(rmse([item[k] for item in obs]) - v[k]) < 1e-10
    pairs = []
    for r in read("paired_bootstrap").query("scope=='ALL' and subset=='available'").itertuples():
        a, b = r.pair.split("_vs_")
        col = "true1201_" + r.metric
        d = [store[t, a][col] - store[t, b][col] for t in targets if (t, a) in store and (t, b) in store]
        assert (
            abs(math.fsum(d) / len(d) - r.mean) < 1e-11
            and sum(y < -1e-9 for y in d) == r.improved
            and len(d) == r.valid
        )
        pairs.append([r.pair, r.metric, r.improved, r.worsened])
    png = list(out.rglob("*.png"))
    assert len(png) == 12 + read("representative_cases").short.nunique()
    for file in png:
        with Image.open(file) as im:
            assert min(im.info["dpi"]) >= 300
            im.verify()
        pdf = file.with_suffix(".pdf").read_bytes()
        assert pdf.startswith(b"%PDF") and b"%%EOF" in pdf[-50:]
    for file in out.rglob("*.md"):
        for dest in re.findall(r"\]\(([^)]+)\)", file.read_text(encoding="utf8")):
            assert (file.parent / dest).exists(), dest
    for file in out.glob("*.json"):
        json.loads(file.read_text(encoding="utf8"))
    for file in (out / "tables").glob("*.csv"):
        assert len(pd.read_csv(file)) > 0
    info = {
        "verified_ac": len(store),
        "maximum_scalar_error_db": maxdiff,
        "success": methods,
        "paired": pairs,
        "image_pairs": len(png),
        "tables": len(list((out / "tables").glob("*.csv"))),
        "note": "PSF supplement shares the decoder and OP predicate. Scalar magnitude and metric calculations independent.",
    }
    (out / "verification.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEMO / "reports/inverse_step4a_physical_analysis")
    check(parser.parse_args().out)
