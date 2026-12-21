"""Independent checkpoint replay. Local train arrays never enter the review directory."""

import shutil

import numpy as np
import pandas as pd
import torch

from oxf import atomic, now
from oxf_core import gpu, host
from oxf_engine import BEST, evaluate
from reg01 import ident, load
from reg_engine import (
    BASE,
    OUT,
    PLAN,
    ROOT,
    csv,
    extra,
    make,
    read,
    require,
    sha,
    tensor_hash,
)


@torch.no_grad()
def verify(top, index):
    start = now()
    hist = BASE / "histories"
    pred = BASE / "predictions"
    hist.mkdir(exist_ok=True)
    pred.mkdir(exist_ok=True)
    records = []
    hashes = {}
    streams = {}
    weights = {}
    with np.load(BASE / "shared.npz") as ref:
        shared = dict(ref)
    for row in index:
        name = row["name"]
        d = OUT / row["run"]
        pg = read(d / "progress.json")
        require(pg["status"] == "COMPLETE" and pg["steps"] == 37500, name)
        for f, h in pg["hashes"].items():
            require(sha(d / f) == h, f)
        h = csv(d / "history.csv")
        require(
            len(h) == 300
            and h.optimizer_steps.tolist() == list(range(125, 37501, 125))
            and h.uid_sha.equals(streams.setdefault(row["seed"], h.uid_sha)),
            "sampling",
        )
        require(np.isfinite(h.select_dtypes("number")).all().all(), "finite history")
        shutil.copyfile(d / "history.csv", hist / (name + ".csv"))
        hashes["histories/" + name + ".csv"] = sha(d / "history.csv")
        runmetrics = {}
        for key in [*BEST, "last"]:
            f = d / (key + ".pt")
            s = load(f)
            epoch = h[BEST[key]].argmin() + 1 if key in BEST else 300
            require(
                s["epoch"] == len(s["history"]) == s["scheduler"]["last_epoch"] == epoch
                and s["identity"] == ident(row)
                and s["initial"] == row["initial"]
                and s["scaler"] == top.stats,
                "identity or selection",
            )
            require(
                s["optimizer_steps"] == 125 * epoch
                and all(
                    int(v["step"]) == 125 * epoch
                    for v in s["optimizer"]["state"].values()
                ),
                "optimizer",
            )
            model = make(row)
            model.load_state_dict(s["model"], strict=True)
            val, a = evaluate(top, model, 2, "val")
            train, _ = evaluate(top, model, 2, "train")
            for col, v in {**val, **extra(train, val)}.items():
                require(
                    v == s["history"][-1][col] == h.iloc[epoch - 1][col],
                    f"{name} {key} {col}",
                )
            for field in ["frequency", "target", "uid", "truth"]:
                require(np.array_equal(a.pop(field), shared[field]), "shared " + field)
            require(
                np.array_equal(top.dom.project(a["candidate"])[0], a["candidate"]),
                "projection",
            )
            a["raw_db"] = host(top.predict(gpu(a["raw"])))
            require(np.isfinite(a["raw_db"]).all(), "raw dB")
            for k in ["raw_db", "candidate_db", "continuous_db"]:
                z = ((a[k] - shared["gnn_mean"]) / shared["gnn_scale"]).astype(
                    "float32"
                )
                if np.array_equal(z * shared["gnn_scale"] + shared["gnn_mean"], a[k]):
                    a[k] = z
            path = pred / (name + "_" + key + ".npz")
            np.savez_compressed(path, **a)
            hashes["predictions/" + path.name] = sha(path)
            state_hash = tensor_hash(model.state_dict())
            weights[(row["variant"], row["seed"], key)] = state_hash
            runmetrics[key] = dict(
                train=train,
                val=val,
                epoch=int(epoch),
                state_hash=state_hash,
                weight_sha=sha(f),
            )
            records.append(
                dict(
                    name=name,
                    variant=row["variant"],
                    seed=row["seed"],
                    checkpoint=key,
                    epoch=epoch,
                    steps=epoch * 125,
                    weight_sha=sha(f),
                    state_hash=state_hash,
                    prediction_sha=sha(path),
                    **extra(train, val),
                )
            )
        atomic(d / "metrics.json", runmetrics)
        top.proxy.check()
        print("VERIFIED", name, flush=True)
    df = pd.DataFrame(records)
    require(len(df) == 63, "checkpoints")
    atomic(BASE / "fixed.csv", df)
    hashes["fixed.csv"] = sha(BASE / "fixed.csv")
    hashes["run_index.csv"] = sha(BASE / "run_index.csv")
    for f, digest in read(PLAN)["files"].items():
        require(sha(BASE / f) == digest, "frozen " + f)
        hashes[f] = digest
    match = {
        str(seed): all(
            weights["R0", seed, k] == weights["R3", seed, k] for k in [*BEST, "last"]
        )
        for seed in streams
    }
    atomic(
        BASE / "recheck.json",
        dict(
            start=start,
            end=now(),
            plan=sha(PLAN),
            runs=21,
            updates=787500,
            checkpoints=63,
            exact=True,
            paired_order=True,
            train=4000,
            val=500,
            checks="strict model, optimizer steps, order, history, train/validation replay, selection, UID and projection",
            r3_equals_r0=match,
            code=sha(ROOT / "reg_check.py"),
            files=hashes,
        ),
    )

