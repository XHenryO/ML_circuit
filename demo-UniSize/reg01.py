"""UNISIZE-AB-REG-01. Local, single-writer, no registration."""

import argparse
import msvcrt
import time
import shutil
import numpy as np
import pandas as pd
import torch
from oxf import atomic, now, load_state
from oxf_engine import same
from reg_engine import (
    C,
    CFG,
    BASE,
    OUT,
    ROOT,
    HIST,
    PLAN,
    REP,
    Reg,
    setup,
    rows,
    smoke,
    require,
    sha,
    ck,
    read,
    csv,
)
from utils.io_tools import new_run, fingerprint


def prepare():
    top, audit, g, ref = setup()
    index = rows()
    files = ["reg_engine.py", "reg01.py", "configs/reg01.json", "scale_release.py"]
    plan = dict(
        config=C,
        baseline=CFG,
        code={p: sha(ROOT / p) for p in files},
        history_code=read(REP / "plan.json")["code"],
        audit=fingerprint(audit),
        index=index,
    )
    if PLAN.exists():
        prev = read(PLAN)
        require(
            sha(PLAN) == (BASE / "plan.sha256").read_text() and prev["plan"] == plan,
            "plan drift",
        )
        for f, h in prev["files"].items():
            require(sha(BASE / f) == h, f)
    else:
        folder = new_run(ROOT / "results/smoke_tests" / C["task"])
        tests = {}
        for r in index[::3]:
            tests[r["variant"]] = smoke(top, r, folder)
            print("SMOKE", r["variant"], tests[r["variant"]], flush=True)
        require(
            index[0]["initial"] == audit["historical"]["row"]["initial"], "seed44 init"
        )
        for seed in C["seeds"]:
            for width in [128, 256]:
                require(
                    len(
                        {
                            r["initial"]
                            for r in index
                            if r["seed"] == seed and r["model"]["hidden_dim"] == width
                        }
                    )
                    == 1,
                    "paired init",
                )
        atomic(BASE / "dataset_audit.json", audit)
        atomic(BASE / "smoke.json", dict(tests=tests, folder=str(folder)))
        atomic(
            BASE / "training_config.json",
            dict(
                **C,
                base=CFG,
                adam_betas=[0.9, 0.999],
                eps=1e-8,
                sampler="CPU generator after seeded width-256 init; one validation seed per epoch",
                precision="FP32 model, historical mixed and dB loss precision",
            ),
        )
        atomic(BASE / "groups.csv", g)
        atomic(
            BASE / "model_architecture.csv",
            pd.DataFrame(
                [
                    dict(
                        variant=r["variant"],
                        parameters=r["parameters"],
                        model_bytes=r["model_bytes"],
                        output_dim=8,
                        attention_dropout=0,
                        **r["model"],
                    )
                    for r in index[::3]
                ]
            ),
        )
        np.savez_compressed(
            BASE / "shared.npz",
            uid=g.uid.to_numpy(str),
            reference=ref,
            target=top.ds["val"].input_magnitude_db,
            truth=top.ds["val"].si,
            frequency=top.hz,
            gnn_mean=top.proxy.mean.cpu().numpy(),
            gnn_scale=top.proxy.sd.cpu().numpy(),
        )
        shutil.copyfile(HIST / "history.csv", BASE / "historical_26.csv")
        fixed = [
            "dataset_audit.json",
            "groups.csv",
            "model_architecture.csv",
            "shared.npz",
            "training_config.json",
            "smoke.json",
            "historical_26.csv",
        ]
        atomic(
            PLAN, dict(utc=now(), plan=plan, files={p: sha(BASE / p) for p in fixed})
        )
        (BASE / "plan.sha256").write_text(sha(PLAN))
    print("PLAN", sha(PLAN), flush=True)
    return top, index


def status(index, save=False):
    rows = []
    for r in index:
        file = OUT / r["run"] / "progress.json"
        v = (
            read(file)
            if file.exists()
            else dict(epoch=0, steps=0, status="PENDING", seconds=0)
        )
        rows.append(
            {
                **{k: x for k, x in r.items() if k != "model"},
                **{k: x for k, x in v.items() if k != "hashes"},
            }
        )
    df = pd.DataFrame(rows)
    if save:
        atomic(BASE / "run_index.csv", df)
    else:
        print(
            df[["name", "status", "epoch", "steps", "seconds"]].to_string(index=False)
        )
    print(
        now(),
        sum(df.status == "COMPLETE"),
        "/21",
        df.steps.sum(),
        "updates. ETA minutes",
        round(
            (6300 - df.epoch.sum()) * df.seconds.sum() / max(df.epoch.sum(), 1) / 60, 1
        ),
        flush=True,
    )


def load(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def ident(r):
    return dict(
        **r,
        plan=sha(PLAN),
        dataset=CFG["dataset_version"],
        trial=C["trial"],
        topology=C["topology"],
        lam=C["lambda"],
    )


def baseline(path, top):
    h = csv(path / "history.csv")
    old = top.historical
    cols = [k for k in old if k != "seconds"]
    for k in cols:
        require(np.array_equal(h[k], old[k]), "baseline history mismatch " + k)
    for key in ["best_freq", "best_param", "last"]:
        prev = load_state(HIST, read(HIST / "config.json"), key)
        cur = load(path / (key + ".pt"))
        for k in ["initial", "model", "optimizer", "scheduler", "rng", "best"]:
            require(same(prev[k], cur[k]), "baseline state " + k)
    atomic(
        BASE / "baseline.json",
        dict(
            exact=True,
            epochs=300,
            columns=cols,
            states=["model", "optimizer", "scheduler", "rng"],
            first_loss=h.total.iloc[0],
            last_loss=h.total.iloc[-1],
            best_param=h.z_mse.min(),
            best_freq=h.candidate_mean.min(),
            last_param=h.z_mse.iloc[-1],
            last_freq=h.candidate_mean.iloc[-1],
            **{"best_epochs": cur["best"]},
        ),
    )
    print("HISTORICAL MATCH", flush=True)


def train(top, r):
    d = OUT / r["run"]
    d.mkdir(parents=True, exist_ok=True)
    prev = read(d / "progress.json") if (d / "progress.json").exists() else {}
    if prev.get("status") == "COMPLETE":
        for f, h in prev["hashes"].items():
            require(sha(d / f) == h, f)
        return
    torch.cuda.reset_peak_memory_stats()
    tic = time.perf_counter()
    meta = ident(r)
    for f, v in [("config.json", meta), ("scaler.json", top.stats)]:
        if (d / f).exists():
            require(read(d / f) == v, "companions")
        else:
            atomic(d / f, v)
    last = d / "last.pt"
    state = load(last) if last.exists() else None
    e = Reg(top, meta, d, state)
    require(len(e.history) >= prev.get("epoch", 0), "checkpoint regression")
    for k, n in e.best.items():
        if n == len(e.history):
            ck.save(d / (k + ".pt"), state)
        else:
            require(load(d / (k + ".pt"))["epoch"] == n, "prior best")
    reference = None
    if r["variant"] != "R0":
        reference = csv(
            OUT / "R0" / C["topology"] / f"seed_{r['seed']}" / "history.csv"
        )
    elif r["seed"] == 44:
        reference = top.historical
    print(now(), "START", r["name"], len(e.history), flush=True)

    def info():
        return dict(
            epoch=len(e.history),
            steps=len(e.history) * 125,
            seconds=prev.get("seconds", 0) + time.perf_counter() - tic,
            utc=now(),
            peak_mib=max(
                prev.get("peak_mib", 0), torch.cuda.max_memory_allocated() / 2**20
            ),
            **e.best,
        )

    while len(e.history) < 300:
        changed = e.full_epoch()
        j = len(e.history) - 1
        if reference is not None:
            require(
                e.history[-1]["uid_sha"] == reference.uid_sha.iloc[j], "epoch order"
            )
        if r["name"] == "R0_s44":
            for col in ["total", "candidate_mean", "z_mse", "rng_sha"]:
                require(
                    e.history[-1][col] == reference[col].iloc[j],
                    f"baseline {j + 1} {col}",
                )
        s = e.state()
        ck.save(last, s)
        for k in changed:
            ck.save(d / (k + ".pt"), s)
        atomic(d / "history.csv", pd.DataFrame(e.history))
        atomic(d / "progress.json", dict(status="RUNNING", **info()))
        if (j + 1) % 50 == 0:
            print(r["name"], j + 1, round(info()["seconds"], 1), e.best, flush=True)
    top.proxy.check()
    if r["name"] == "R0_s44":
        baseline(d, top)
    files = [
        "config.json",
        "scaler.json",
        "history.csv",
        "last.pt",
        "best_freq.pt",
        "best_param.pt",
    ]
    atomic(
        d / "progress.json",
        dict(status="COMPLETE", **info(), hashes={f: sha(d / f) for f in files}),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["preflight", "status", "start", "resume", "recheck", "export"],
    )
    cmd = parser.parse_args().action
    BASE.mkdir(exist_ok=True, parents=True)
    if cmd == "status":
        return (
            status(read(PLAN)["plan"]["index"]) if PLAN.exists() else print("No plan")
        )
    with (BASE / "study.lock").open("a+b") as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        if cmd == "export":
            from reg_report import export

            return export()
        top, index = prepare()
        if cmd == "preflight":
            return status(index)
        if cmd == "recheck":
            from reg_check import verify

            return verify(top, index)
        status(index, True)
        for r in index:
            train(top, r)
            status(index, True)
        print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
