"""Independent study entry. Run from demo-UniSize."""

import argparse, msvcrt, time
from scale_data import BASE, OUT, PLAN, C, ROOT, REP, setup, csv, read, require, sha
from scale_engine import Scale, smoke, traces
from utils.io_tools import new_run, fingerprint
from oxf import atomic, now
from oxf_core import ck
import torch
import pandas as pd
import numpy as np


def progress(rows, save=False):
    index = []
    for row in rows:
        p = OUT / row["new"] / "progress.json"
        info = (
            read(p)
            if p.exists()
            else dict(epoch=0, steps=0, status="PENDING", seconds=0)
        )
        index.append(
            dict(
                **{k: v for k, v in row.items() if k != "archive"},
                **{k: v for k, v in info.items() if k != "files"},
            )
        )
    df = pd.DataFrame(index)
    if save:
        atomic(BASE / "run_index.csv", df)
    print(
        df[["trial", "topology", "epoch", "steps", "seconds", "status"]].to_string(
            index=False
        ),
        flush=True,
    )
    if df.epoch.sum():
        print(
            "remaining minutes",
            round((2400 - df.epoch.sum()) * df.seconds.sum() / df.epoch.sum() / 60, 2),
            flush=True,
        )


def prepare():
    rows, tops, g, a = setup()
    sources = [
        "scale_release.py",
        "scale_data.py",
        "scale_engine.py",
        "abc_scale01.py",
        "configs/abc_scale01.json",
        "configs/unisize_abc_01.yaml",
        "configs/dataset_4abc.lock.json",
    ]
    plan = dict(
        config=C,
        ab_plan=C["ab_plan"],
        architecture=read(REP / "plan.json")["config"],
        source={p: sha(ROOT / p) for p in sources},
        index=rows,
        identity=fingerprint(a),
        selection="AB500 first minimum; ABC950 secondary; fixed 300 epochs and step 37500",
    )
    if PLAN.exists():
        old = read(PLAN)
        require(
            sha(PLAN) == (BASE / "plan.sha256").read_text() and plan == old["plan"],
            "study drift",
        )
        for f, h in old["files"].items():
            require(sha(BASE / f) == h, f)
    else:
        d = new_run(ROOT / "results/smoke_tests" / C["task"])
        tests = {}
        for t, top in tops.items():
            traces(top)
            for row in rows:
                if row["topology"] != t:
                    continue
                path = d / row["new"]
                path.mkdir()
                tests[row["new"]] = smoke(top, row, path)
                print("PASS", row["new"], tests[row["new"]], flush=True)
            np.savez_compressed(
                BASE / f"{t}_reference.npz",
                uid=top.ds["val"].rows.uid.to_numpy(str),
                response=top.ref,
            )
        atomic(BASE / "groups.csv", g)
        atomic(BASE / "preflight.json", dict(**a, tests=tests, smoke=str(d)))
        files = ["groups.csv", "preflight.json"] + [f"{t}_reference.npz" for t in tops]
        atomic(
            PLAN, dict(plan=plan, utc=now(), files={f: sha(BASE / f) for f in files})
        )
        (BASE / "plan.sha256").write_text(sha(PLAN))
        print("FROZEN", sha(PLAN), flush=True)
    return rows, tops


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def train(row, top):
    d = OUT / row["new"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "batches").mkdir(exist_ok=True)
    prev = read(d / "progress.json") if (d / "progress.json").exists() else {}
    if prev.get("status") == "COMPLETE":
        for f, h in prev["files"].items():
            require(sha(d / f) == h, f)
        return
    ident = dict(**row, plan=sha(PLAN))
    atomic(d / "config.json", ident)
    atomic(d / "scaler.json", top.stats)
    if not hasattr(top, "graphs"):
        traces(top)
    last = d / "last.pt"
    s = load(last) if last.exists() else None
    e = Scale(top, ident, d, s)
    require(e.steps == len(e.history) * 238, "phase")
    if s:
        for k, n in e.best.items():
            if n == len(e.history):
                ck.save(d / (k + ".pt"), s)
    tic = time.perf_counter()
    print(now(), "TRAIN", row["new"], "from", e.steps, flush=True)
    while len(e.history) < 300:
        changed = e.epoch()
        s = e.state()
        ck.save(last, s)
        for k in changed:
            ck.save(d / (k + ".pt"), s)
        n = len(e.history)
        info = dict(
            epoch=n,
            steps=e.steps,
            seconds=prev.get("seconds", 0) + time.perf_counter() - tic,
            status="RUNNING",
            utc=now(),
            **e.best,
        )
        atomic(d / "progress.json", info)
        if n % 10 == 0 or n == 1:
            atomic(d / "history.csv", pd.DataFrame(e.history))
            print(row["new"], n, e.steps, round(info["seconds"], 2), e.best, flush=True)
    top.proxy.check()
    require(e.steps == 71400, "update count")
    atomic(d / "history.csv", pd.DataFrame(e.history))
    files = ["config.json", "scaler.json", "history.csv"] + [
        k + ".pt" for k in [*e.best, "step37500", "last"]
    ]
    atomic(
        d / "progress.json",
        dict(
            epoch=300,
            steps=e.steps,
            seconds=prev.get("seconds", 0) + time.perf_counter() - tic,
            status="COMPLETE",
            utc=now(),
            files={f: sha(d / f) for f in files},
            **e.best,
        ),
    )


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "command",
        choices=["preflight", "start", "resume", "status", "recheck", "export"],
    )
    cmd = arg.parse_args().command
    if cmd == "status":
        return (
            progress(read(PLAN)["plan"]["index"])
            if PLAN.exists()
            else print("Preflight pending")
        )
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / "study.lock").open("a+b") as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        if cmd == "export":
            from scale_report import export

            return export()
        rows, tops = prepare()
        progress(rows, True)
        if cmd == "preflight":
            return
        if cmd == "recheck":
            from scale_check import verify

            return verify(rows, tops)
        for row in rows:
            train(row, tops[row["topology"]])
            progress(rows, True)
        for t in tops:
            a, b = [
                csv(OUT / r["new"] / "history.csv") for r in rows if r["topology"] == t
            ]
            require(
                a.uid_sha.equals(b.uid_sha) and a.rng_sha.equals(b.rng_sha),
                "paired streams",
            )
        print("TRAINING COMPLETE 571200", flush=True)


if __name__ == "__main__":
    main()
