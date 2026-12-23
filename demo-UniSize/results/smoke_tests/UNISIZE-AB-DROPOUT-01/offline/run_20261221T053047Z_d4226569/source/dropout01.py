"""CTLE-RC only, Phase 1B. REG-01 is read-only."""

import argparse
import msvcrt
import shutil
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

import reg01 as old
from oxf import atomic, now
from oxf_core import gpu, host
from oxf_engine import BEST, evaluate
from reg_engine import BASE as PREV
from reg_engine import (
    CFG,
    ROOT,
    Reg,
    ck,
    csv,
    extra,
    make,
    read,
    require,
    sha,
    smoke,
    tensor_hash,
)
from reg_engine import OUT as PRIOR
from reg_stats import arrays, load_arrays
from utils.io_tools import new_run

C = read(ROOT / "configs/dropout01.json")
BASE = ROOT / "reports" / C["task"] / C["study"]
OUT = ROOT / "results/unisize" / C["task"] / C["study"]
PLAN = BASE / "plan.json"
KEYS = [*BEST, "last"]


def index_from(rows):
    out = []
    for v, p in C["rates"].items():
        src = C["historical"].get(v)
        for seed in C["seeds"]:
            parent = next(
                r for r in rows if r["seed"] == seed and r["variant"] == (src or "R2")
            )
            row = parent.copy()
            require(
                parent["optimizer"] == "Adam"
                and parent["weight_decay"] == 0
                and parent["model"] == dict(CFG["model"], dropout=p if src else 0.2),
                "source config",
            )
            row.update(
                name=f"{v}_s{seed}",
                variant=v,
                dropout=p,
                model=dict(parent["model"], dropout=p),
                origin="REG-01" if src else "NEW",
                source_variant=src or v,
                source_name=parent["name"] if src else f"{v}_s{seed}",
            )
            out.append(row)
            if not src:
                row.update(run=f"{v}/CTLE-RC/seed_{seed}")
            require(tensor_hash(make(row).state_dict()) == row["initial"], "initial")
    for seed in C["seeds"]:
        require(
            len({r["initial"] for r in out if r["seed"] == seed}) == 1, "paired seed"
        )
    return out


def identity(row):
    return dict(
        **row,
        plan=sha(PLAN),
        dataset=CFG["dataset_version"],
        topology=C["topology"],
        trial=C["trial"],
        lam=C["lambda"],
    )


def folder(r):
    return (PRIOR if r["origin"] == "REG-01" else OUT) / r["run"]


def geometry(top, y, audit):
    lo, hi = top.dom.lo, top.dom.hi
    cl = (y < lo) | (y > hi)
    return dict(
        raw_oob_uid=float(cl.any(1).mean()),
        clamp_element=float(cl.mean()),
        clamp_uid=float(cl.any(1).mean()),
        projection_distance=float(np.sqrt(audit["distance2"]).mean()),
        joint_oob_uid=float(audit["joint_out"].mean()),
    )


@contextmanager
def monitor_projection(top):
    # REG-01 evaluates validation then train. Record diagnostics at the existing projection.
    project = top.dom.project
    data = {}

    def measured(y):
        c, a = project(y)
        label = {500: "val", 4000: "train_eval"}[len(y)]
        data.update({label + "_" + k: v for k, v in geometry(top, y, a).items()})
        return c, a

    top.dom.project = measured
    try:
        yield data
    finally:
        top.dom.project = project


@torch.no_grad()
def replay(top, r, key, meta):
    d = folder(r)
    h = csv(d / "history.csv")
    k = int(h[BEST[key]].argmin()) + 1 if key in BEST else 300
    s = old.load(d / (key + ".pt"))
    require(
        s["identity"] == meta
        and s["epoch"] == len(s["history"]) == s["scheduler"]["last_epoch"] == k
        and s["scaler"] == top.stats
        and s["initial"] == r["initial"],
        "identity",
    )
    require(
        s["optimizer_steps"] == 125 * k
        and all(int(v["step"]) == 125 * k for v in s["optimizer"]["state"].values()),
        "updates",
    )
    m = make(r)
    m.load_state_dict(s["model"], strict=True)
    with monitor_projection(top) as geom:
        val, a = evaluate(top, m, 2, "val")
        train, _ = evaluate(top, m, 2, "train")
    for col, v in {
        **val,
        **extra(train, val),
        **(geom if r["origin"] == "NEW" else {}),
    }.items():
        require(v == h.iloc[k - 1][col] == s["history"][-1][col], r["name"] + key + col)
    a["raw_db"] = host(top.predict(gpu(a["raw"])))
    require(
        np.isfinite(a["raw_db"]).all()
        and len(set(a["uid"])) == 500
        and np.array_equal(top.dom.project(a["candidate"])[0], a["candidate"]),
        "candidate",
    )
    return a, dict(
        epoch=k,
        steps=k * 125,
        state_hash=tensor_hash(m.state_dict()),
        weight_sha=sha(d / (key + ".pt")),
        **extra(train, val),
        **geom,
    )


def validate_previous(top, index, rows, full):
    pre = read(PREV / "recheck.json")
    require(
        pre["exact"]
        and pre["plan"] == C["reg_plan"]
        and read(PREV / "training_config.json")["lambda"]
        == C["lambda"]
        == 0.026030223914314376,
        "REG-01 lock",
    )
    ix = csv(PREV / "run_index.csv").set_index("name")
    fixed = csv(PREV / "fixed.csv")
    shared = load_arrays(PREV / "shared.npz")
    seed_table = csv(PREV / "summary_by_seed.csv")
    summary = csv(PREV / "summary_by_variant.csv").set_index("variant")
    hashes = {}
    for file in [
        "fixed.csv",
        "run_index.csv",
        "summary_by_seed.csv",
        "summary_by_variant.csv",
        "dataset_audit.json",
        "groups.csv",
        "shared.npz",
        "training_config.json",
        "recheck.json",
    ]:
        hashes[file] = sha(PREV / file)
    for file in ["run_index.csv", "fixed.csv"]:
        require(pre["files"][file] == hashes[file], file)
    for r in index[:9]:
        name = r["source_name"]
        d = folder(r)
        pg = read(d / "progress.json")
        meta = old.ident(next(q for q in rows if q["name"] == name))
        require(
            read(d / "config.json") == meta
            and ix.loc[name, "status"] == pg["status"] == "COMPLETE"
            and pg["steps"] == 37500
            and read(d / "scaler.json") == top.stats,
            "historical " + name,
        )
        for f, digest in pg["hashes"].items():
            require(sha(d / f) == digest, name + f)
        hashes[name] = pg["hashes"]
        h = csv(d / "history.csv")
        require(
            sha(d / "history.csv") == pre["files"][f"histories/{name}.csv"]
            and len(h) == 300
            and h.uid_sha.equals(
                csv(
                    PRIOR / "R0" / "CTLE-RC" / f"seed_{r['seed']}" / "history.csv"
                ).uid_sha
            ),
            "paired history",
        )
        v = r["source_variant"]
        table = seed_table[seed_table.variant == v]
        require(
            h.candidate_mean.min() == table[table.seed == r["seed"]].freq_best.item()
            and np.isclose(summary.loc[v, "freq_best_mean"], table.freq_best.mean()),
            "summary",
        )
        for rec in fixed[fixed.name == name].itertuples():
            key = rec.checkpoint
            require(
                rec.weight_sha == pg["hashes"][key + ".pt"]
                and rec.prediction_sha
                == sha(PREV / "predictions" / f"{name}_{key}.npz"),
                "historical hash",
            )
            if full:
                a, info = replay(top, r, key, meta)
                saved = arrays(PREV, rec, shared)
                require(
                    all(np.array_equal(a[k], saved[k]) for k in a)
                    and info["state_hash"] == rec.state_hash,
                    "historical predictions",
                )
        if full:
            print("REUSED", r["name"], name, flush=True)
    return hashes


def masks(top, r):
    m = make(r).train()
    x = top.inputs["train"][0][:32]
    masks = []
    handles = []
    for block in m.blocks:
        layer = block.branch[-1]
        require(
            isinstance(layer, torch.nn.Dropout)
            and layer.p == r["dropout"]
            and isinstance(block.branch[-2], torch.nn.GroupNorm),
            "dropout",
        )
        handles.append(
            layer.register_forward_hook(
                lambda module, inputs, output: masks.append(
                    (output == 0) & (inputs[0] != 0)
                )
            )
        )
    require(
        m.blocks[0].attention.dropout == 0
        and sum(isinstance(u, torch.nn.Dropout) for u in m.modules()) == 5,
        "placement",
    )
    with torch.no_grad():
        for _ in range(32):
            m(x)
    for handle in handles:
        handle.remove()
    rates = host(torch.stack(masks).reshape(32, 5, -1).double().mean((0, 2)))
    require(
        max(abs(rates - r["dropout"])) < 0.005
        and all(not torch.equal(masks[k], masks[k + 5]) for k in range(5)),
        "mask rate",
    )
    return rates.tolist()


def prepare():
    require(
        (PREV / "plan.json").is_file() and sha(PREV / "plan.json") == C["reg_plan"],
        "REG-01 required",
    )
    top, prior = old.prepare()
    index = index_from(prior)
    hashes = validate_previous(top, index, prior, not PLAN.exists())
    code = ["dropout01.py", "configs/dropout01.json", "reg_stats.py", "oxf_stats.py"]
    plan = dict(
        config=C,
        index=index,
        baseline=CFG,
        history=hashes,
        code={f: sha(ROOT / f) for f in code},
    )
    if PLAN.exists():
        existing = read(PLAN)
        require(
            sha(PLAN) == (BASE / "plan.sha256").read_text()
            and plan == existing["plan"],
            "plan drift",
        )
        for f, h in existing["files"].items():
            require(sha(BASE / f) == h, f)
    else:
        path = new_run(ROOT / "results/smoke_tests" / C["task"])
        tests = {}
        for r in index[9::3]:
            test = smoke(top, r, path)
            test["block_rates"] = masks(top, r)
            tests[r["variant"]] = test
            print("PASS", r["variant"], test, flush=True)
        atomic(
            BASE / "smoke.json",
            dict(tests=tests, folder=str(path), replayed_historical=27),
        )
        files = ["groups.csv", "shared.npz", "dataset_audit.json"]
        for f in files:
            shutil.copyfile(PREV / f, BASE / f)
        atomic(
            PLAN,
            dict(
                utc=now(),
                plan=plan,
                files={f: sha(BASE / f) for f in files + ["smoke.json"]},
            ),
        )
        (BASE / "plan.sha256").write_text(sha(PLAN))
    return top, index


def status(index, save=False):
    items = []
    for r in index:
        f = folder(r) / "progress.json"
        v = (
            read(f)
            if f.exists()
            else dict(status="PENDING", epoch=0, steps=0, seconds=0)
        )
        items.append(
            {
                **{k: x for k, x in r.items() if k != "model"},
                **{k: x for k, x in v.items() if k != "hashes"},
            }
        )
    df = pd.DataFrame(items)
    if save:
        atomic(BASE / "run_index.csv", df)
    else:
        print(
            df[
                ["name", "origin", "source_name", "epoch", "steps", "status", "seconds"]
            ].to_string(index=False)
        )
    new = df[df.origin == "NEW"]
    print(
        now(),
        sum(new.status == "COMPLETE"),
        "/12 new runs",
        new.steps.sum(),
        "ETA min",
        round(
            (3600 - new.epoch.sum()) * new.seconds.sum() / max(new.epoch.sum(), 1) / 60,
            1,
        ),
        flush=True,
    )


def train(top, r):
    d = folder(r)
    require(r["origin"] == "NEW" and d.is_relative_to(OUT), "read-only previous study")
    d.mkdir(parents=True, exist_ok=True)
    (d / "front").mkdir(exist_ok=True)
    prev = read(d / "progress.json") if (d / "progress.json").exists() else {}
    if prev.get("status") == "COMPLETE":
        for f, h in prev["hashes"].items():
            require(sha(d / f) == h, f)
        return
    tic = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    meta = identity(r)
    for f, obj in [("config.json", meta), ("scaler.json", top.stats)]:
        if (d / f).exists():
            require(read(d / f) == obj, "identity")
        else:
            atomic(d / f, obj)
    last = d / "last.pt"
    state = old.load(last) if last.exists() else None
    e = Reg(top, meta, d, state)
    require(len(e.history) >= prev.get("epoch", 0), "resume regression")
    for k, n in e.best.items():
        if n == len(e.history):
            ck.save(d / (k + ".pt"), state)
        else:
            require(old.load(d / (k + ".pt"))["epoch"] == n, "resume best")
    ref = csv(PREV / "histories" / f"R2_s{r['seed']}.csv")

    def info():
        return dict(
            epoch=len(e.history),
            steps=len(e.history) * 125,
            utc=now(),
            seconds=prev.get("seconds", 0) + time.perf_counter() - tic,
            peak_mib=max(
                prev.get("peak_mib", 0), torch.cuda.max_memory_allocated() / 2**20
            ),
            **e.best,
        )

    print("START", r["name"], len(e.history), flush=True)
    while len(e.history) < 300:
        with monitor_projection(top) as diagnostics:
            changed = e.full_epoch()
        row = e.history[-1]
        row.update(diagnostics)
        n = row["epoch"]
        require(
            len(diagnostics) == 10
            and row["uid_sha"] == ref.uid_sha.iloc[n - 1]
            and row["rng_sha"] == ref.rng_sha.iloc[n - 1],
            "order or rng",
        )
        s = e.state()
        # An epoch dominated now cannot become nondominated later. Keep potential ties too.
        if not any(
            q["candidate_mean"] <= row["candidate_mean"]
            and q["z_mse"] <= row["z_mse"]
            and (
                q["candidate_mean"] < row["candidate_mean"] or q["z_mse"] < row["z_mse"]
            )
            for q in e.history[:-1]
        ):
            ck.save(
                d / "front" / f"{n:03d}.pt",
                dict(epoch=n, identity=meta, model=s["model"], metrics=row),
            )
        ck.save(last, s)
        for k in changed:
            ck.save(d / (k + ".pt"), s)
        atomic(d / "history.csv", pd.DataFrame(e.history))
        atomic(d / "progress.json", dict(status="RUNNING", **info()))
        if n % 50 == 0:
            print(r["name"], n, round(info()["seconds"], 1), e.best, flush=True)
    top.proxy.check()
    atomic(d / "history.csv", pd.DataFrame(e.history))
    files = [
        "config.json",
        "scaler.json",
        "history.csv",
        *[k + ".pt" for k in KEYS],
        *[f.relative_to(d).as_posix() for f in (d / "front").glob("*.pt")],
    ]
    atomic(
        d / "progress.json",
        dict(status="COMPLETE", **info(), hashes={k: sha(d / k) for k in files}),
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "command",
        choices=["preflight", "start", "resume", "status", "recheck", "export"],
    )
    cmd = cli.parse_args().command
    BASE.mkdir(exist_ok=True, parents=True)
    if cmd == "status":
        return (
            status(read(PLAN)["plan"]["index"])
            if PLAN.exists()
            else print("preflight pending")
        )
    with (BASE / "study.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if cmd == "export":
            from dropout_report import export

            return export()
        top, index = prepare()
        if cmd == "preflight":
            return status(index)
        if cmd == "recheck":
            from dropout_check import verify

            return verify(top, index)
        status(index, True)
        for row in index[9:]:
            train(top, row)
            status(index, True)
        print("DONE 450000 new updates", flush=True)


if __name__ == "__main__":
    main()
