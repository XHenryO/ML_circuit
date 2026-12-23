"""Recheck new and historic weights, including A-D where available."""

import shutil

import numpy as np
import pandas as pd
import torch

from dropout01 import (
    BASE,
    KEYS,
    PLAN,
    PREV,
    ROOT,
    atomic,
    csv,
    folder,
    identity,
    load_arrays,
    make,
    now,
    old,
    read,
    replay,
    require,
    sha,
    tensor_hash,
)
from dropout_select import selections
from oxf_engine import evaluate
from reg_engine import extra as old_extra


@torch.no_grad()
def verify(top, index):
    start = now()
    hist = BASE / "histories"
    pred = BASE / "predictions"
    hist.mkdir(exist_ok=True)
    pred.mkdir(exist_ok=True)
    shared = load_arrays(BASE / "shared.npz")
    orig = read(PREV / "plan.json")["plan"]["index"]
    fixed = []
    available = []
    hashes = {}
    columns = {}
    for r in index:
        d = folder(r)
        name = r["name"]
        new = r["origin"] == "NEW"
        prog = read(d / "progress.json")
        require(prog["status"] == "COMPLETE" and prog["steps"] == 37500, "unfinished")
        for k, v in prog["hashes"].items():
            require(sha(d / k) == v, k)
        meta = (
            identity(r)
            if new
            else old.ident(next(row for row in orig if row["name"] == r["source_name"]))
        )
        h = csv(d / "history.csv")
        require(
            h.optimizer_steps.tolist() == list(range(125, 37501, 125))
            and np.isfinite(h.select_dtypes("number")).all().all(),
            "log",
        )
        require(
            h[["uid_sha", "rng_sha", "lr"]].equals(
                columns.setdefault(r["seed"], h[["uid_sha", "rng_sha", "lr"]])
            ),
            "RNG, LR or order",
        )
        shutil.copyfile(d / "history.csv", hist / (name + ".csv"))
        hashes[f"histories/{name}.csv"] = sha(d / "history.csv")
        flag, select = selections(h)
        epochs = {}

        def register(k, n, path, digest, model_hash):
            info = dict(
                name=name,
                rule=k,
                epoch=n,
                weight_path=path,
                weight_sha=digest,
                state_hash=model_hash,
                status="VERIFIED" if path else "LOG_ONLY",
            )
            available.append(info)
            if path:
                epochs[n] = (path, digest, model_hash)

        for key in KEYS:
            a, info = replay(top, r, key, meta)
            for k in ["uid", "target", "truth", "frequency"]:
                require(np.array_equal(a.pop(k), shared[k]), "shared")
            for k in ["raw_db", "candidate_db", "continuous_db"]:
                x = ((a[k] - shared["gnn_mean"]) / shared["gnn_scale"]).astype(
                    "float32"
                )
                if np.array_equal(x * shared["gnn_scale"] + shared["gnn_mean"], a[k]):
                    a[k] = x
            path = pred / f"{name}_{key}.npz"
            np.savez_compressed(path, **a)
            digest = sha(path)
            hashes[path.relative_to(BASE).as_posix()] = digest
            fixed.append(
                dict(
                    name=name,
                    variant=r["variant"],
                    seed=r["seed"],
                    dropout=r["dropout"],
                    origin=r["origin"],
                    checkpoint=key,
                    prediction_sha=digest,
                    **info,
                )
            )
            register(
                key,
                info["epoch"],
                (d / (key + ".pt")).relative_to(ROOT).as_posix(),
                info["weight_sha"],
                info["state_hash"],
            )
        if new:
            require(
                all(
                    (d / "front" / f"{i + 1:03d}.pt").exists()
                    for i in np.flatnonzero(flag)
                ),
                "incomplete front",
            )
        for k in "ABCD":
            n = select[k]
            if n in epochs:
                register(k, n, *epochs[n])
                continue
            if not new:
                register(k, n, "", "", "")
                continue
            path = d / "front" / f"{n:03d}.pt"
            state = old.load(path)
            require(state["epoch"] == n and state["identity"] == meta, "front identity")
            model = make(r)
            model.load_state_dict(state["model"], strict=True)
            val, _ = evaluate(top, model, 2, "val")
            train, _ = evaluate(top, model, 2, "train")
            for col, v in {**val, **old_extra(train, val)}.items():
                require(v == h.iloc[n - 1][col], "front replay " + col)
            register(
                k,
                n,
                path.relative_to(ROOT).as_posix(),
                sha(path),
                tensor_hash(model.state_dict()),
            )
        if new:
            atomic(d / "selection.json", [x for x in available if x["name"] == name])
        top.proxy.check()
        print("CHECKED", name, select, flush=True)
    require(len(fixed) == 63 and len(available) == 147, "coverage")
    for file, values in [("fixed.csv", fixed), ("availability.csv", available)]:
        atomic(BASE / file, pd.DataFrame(values))
        hashes[file] = sha(BASE / file)
    hashes["run_index.csv"] = sha(BASE / "run_index.csv")
    hashes.update(read(PLAN)["files"])
    atomic(
        BASE / "recheck.json",
        dict(
            start=start,
            end=now(),
            runs=21,
            historical=9,
            new=12,
            updates_new=450000,
            plan=sha(PLAN),
            checkpoints=63,
            new_primary=36,
            historical_primary=27,
            new_tradeoff=48,
            historical_tradeoff_log_only=sum(
                x["status"] == "LOG_ONLY" for x in available
            ),
            paired_streams=True,
            source={
                p: sha(ROOT / p) for p in ["dropout_check.py", "dropout_select.py"]
            },
            files=hashes,
        ),
    )
