"""Strict reload of both cohorts. Never modify the ab01 files."""

import numpy as np
import pandas as pd
import torch

from oxf import atomic, load_state, now
from oxf_core import fingerprint
from scale_data import BASE, OUT, PLAN, ROOT, C, csv, read, require, sha
from scale_engine import RULES, fixed


def verify_one(r, top, old):
    path = ROOT / r["run"] if old else OUT / r["new"]
    out = OUT / r["new"] / ("AB" if old else "ABC")
    h = csv(path / "history.csv")
    require(len(h) == 300 and h.epoch.tolist() == list(range(1, 301)), "history")
    if old:
        archive = read(path / "metrics.json")
        keys = ["best_param", "best_freq", "last"]
    else:
        prog = read(path / "progress.json")
        require(
            prog["status"] == "COMPLETE"
            and prog["steps"] == 71400
            and h.steps.tolist() == list(range(238, 71401, 238)),
            "steps",
        )
        for f, digest in prog["files"].items():
            require(sha(path / f) == digest, f)
        keys = [*RULES, "step37500", "last"]
        for i in range(1, 301):
            batch = csv(path / "batches" / f"{i:03d}.csv")
            require(
                batch.n.tolist() == [32] * 237 + [16]
                and np.isclose(
                    np.average(batch.total, weights=batch.n),
                    h.total.iloc[i - 1],
                    rtol=1e-13,
                ),
                "batch count or mean",
            )
    checks = []
    for key in keys:
        p = path / (key + ".pt")
        if old:
            state = load_state(path, read(path / "config.json"), key)
            epoch = state["epoch"]
            steps = epoch * 125
            target = archive[key]
            require(target["sha"] == sha(p) and target["epoch"] == epoch, "old digest")
        else:
            state = torch.load(p, map_location="cpu", weights_only=True)
            steps = state["steps"]
            step = key == "step37500"
            epoch = 158 if step else state["epoch"]
            require(
                state["identity"] == dict(**r, plan=sha(PLAN))
                and state["initial"] == r["initial"]
                and state["scheduler"]["last_epoch"]
                == len(state["history"])
                == epoch - int(step),
                "new identity",
            )
            require(
                steps == (37500 if step else epoch * 238)
                and all(
                    int(v["step"]) == steps
                    for v in state["optimizer"]["state"].values()
                ),
                "optimizer state",
            )
            require(
                (not step or state["batch"] == 134)
                and (key not in RULES or h[RULES[key]].argmin() + 1 == epoch)
                and (key != "last" or epoch == 300),
                "selection",
            )
            require(
                fingerprint(
                    top.ds["train"].rows.uid.iloc[state["order"].numpy()].tolist()
                )
                == h.uid_sha.iloc[epoch - 1],
                "epoch order",
            )
            target = state["fixed"] if step else h.iloc[epoch - 1]
        model = top.fresh()
        model.load_state_dict(state["model"], strict=True)
        folder = out / key
        folder.mkdir(parents=True, exist_ok=True)
        vals = fixed(top, model, int(r["trial"][1]), folder)
        if old:
            for split in ["train", "val"]:
                for m in ["candidate_mean", "z_mse"]:
                    require(
                        np.isclose(
                            vals[f"{split}_ab_{m}"],
                            target[split][m],
                            rtol=1e-13,
                            atol=0,
                        ),
                        f"old replay {split} {m}",
                    )
            with (
                np.load(path / (key + ".npz")) as ref,
                np.load(folder / "val.npz") as arr,
            ):
                for name in ref.files:
                    require(
                        np.array_equal(
                            ref[name],
                            arr[name] if name == "frequency" else arr[name][:500],
                        ),
                        f"old arrays {name}",
                    )
        else:
            for name, val in vals.items():
                require(val == target[name], f"{key} {name} drift")
        hashes = {}
        for split, n in [("train", 7600), ("val", 950)]:
            file = folder / (split + ".npz")
            with np.load(file) as a:
                require(
                    len(a["uid"]) == len(set(a["uid"])) == n
                    and set(a["uid"]) == set(top.ds[split].rows.uid)
                    and np.array_equal(
                        top.dom.project(a["candidate"])[0], a["candidate"]
                    ),
                    "UID or projection",
                )
            hashes[split + "_sha"] = sha(file)
        rec = dict(
            trial=r["trial"],
            topology=top.t,
            cohort=out.name,
            key=key,
            epoch=epoch,
            steps=steps,
            lr=state["lr"] if key == "step37500" else h.lr.iloc[epoch - 1],
            sha=sha(p),
            **hashes,
            **vals,
        )
        atomic(folder / "metrics.json", rec)
        checks.append(rec)
        print(
            "RELOADED",
            r["new"],
            out.name,
            key,
            epoch,
            round(vals["val_ab_candidate_mean"], 7),
            flush=True,
        )
    top.proxy.check()
    return checks


def verify(rows, tops):
    start = now()
    records = []
    for r in rows:
        for old in [True, False]:
            records.extend(verify_one(r, tops[r["topology"]], old))
    for t in tops:
        a, b = [csv(OUT / r["new"] / "history.csv") for r in rows if r["topology"] == t]
        require(
            a.uid_sha.equals(b.uid_sha) and a.rng_sha.equals(b.rng_sha),
            "sampler streams",
        )
    df = pd.DataFrame(records)
    require(len(df) == 72, "incomplete")
    for tr, v in zip(C["trials"], [0.42403, 0.43538]):
        require(
            abs(
                df[
                    (df.trial == tr) & (df.key == "best_freq")
                ].val_ab_candidate_mean.mean()
                - v
            )
            < 0.00001,
            "AB equal",
        )
    atomic(BASE / "fixed.csv", df)
    atomic(
        BASE / "recheck.json",
        dict(
            start=start,
            end=now(),
            plan=sha(PLAN),
            fixed=sha(BASE / "fixed.csv"),
            check_code=sha(ROOT / "scale_check.py"),
            weights=len(df),
            paired_streams=True,
            updates=571200,
        ),
    )
