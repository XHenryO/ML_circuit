"""UNISIZE-AB-OXF-01. No test evaluation and no registration."""

import argparse
import msvcrt
import shutil
import time
import traceback
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import torch

from oxf_core import (
    CFG,
    CLASSES,
    OUT,
    REP,
    ROOT,
    STUDY,
    TASK,
    TRIALS,
    Top,
    ck,
    read,
    require,
    setup,
    sha,
    tensor_hash,
)
from oxf_engine import BEST, Engine, evaluate, trace_proxy
from oxf_tests import projection, test
from utils.io_tools import dump, new_run

PLAN = REP / "plan.json"
SOURCES = [
    "oxf.py",
    "oxf_core.py",
    "oxf_tests.py",
    "oxf_engine.py",
    "train/checkpoints.py",
    "utils/io_tools.py",
    "train/baseline.py",
    "configs/releases.json",
    "configs/unisize_01.yaml",
    "models/fastkan.py",
    "models/residual_blocks.py",
    "models/unisize_net.py",
    "data_modules/unisize_dataset.py",
    "train/inputs.py",
    "utils/data_utils.py",
]
PENDING = "PENDING_SPECTRE"


def now():
    return datetime.now(UTC).isoformat()


def atomic(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(temp, index=False)
    else:
        dump(temp, obj)
    temp.replace(path)


def freeze(data, pr):
    smoke = new_run(ROOT / "results/smoke_tests" / TASK)
    fixture = projection()
    audit, groups, curves = test(data, pr, smoke)
    groups.to_csv(REP / "groups.csv", index=False)
    np.savez_compressed(REP / "reference.npz", **curves)
    dump(
        REP / "preflight.json",
        dict(
            source=data.identity,
            proxy=pr.info,
            topologies=audit,
            fixture=fixture,
            tolerance_db=1e-4,
            aggregate_tolerance=1e-5,
            fd_relative_limit=0.08,
            smoke=str(smoke),
            replay_rmse=float(np.sqrt((groups.reference_db**2).mean())),
            mean_rmse=float(groups.reference_db.mean()),
            peak_memory_mb=torch.cuda.max_memory_allocated() / 2**20,
            free_GB=shutil.disk_usage(ROOT).free / 2**30,
            estimated_storage_GB=4,
            estimated_hours=[1.3, 3],
        ),
    )
    index = []
    for t, label in CLASSES.items():
        for trial in TRIALS:
            i = len(index) + 1
            run = OUT / trial / t / f"run_{STUDY}_{i:02}"
            index.append(
                dict(
                    id=i,
                    trial=trial,
                    topology=t,
                    seed=42 + label,
                    run=run.relative_to(ROOT).as_posix(),
                    lam=audit[t]["calibration"]["lam"] if trial[-1] == "1" else 0.0,
                    initial=audit[t]["calibration"]["initial"],
                )
            )
    atomic(REP / "index.csv", pd.DataFrame(index))
    files = ["groups.csv", "preflight.json", "reference.npz", "index.csv"]
    plan = dict(
        task=TASK,
        study=STUDY,
        utc=now(),
        config=CFG,
        index=index,
        code={f: sha(ROOT / f) for f in SOURCES},
        files={f: sha(REP / f) for f in files},
        selection=BEST,
        tie="earliest",
        primary="best_freq candidate mean sample RMSE dB; equal topology",
        data="ctle-2.5.1 4A+4B, 4000/500/500 per topology; test identity only",
        train_steps=1500000,
        outputs=[
            "Z",
            "linear sigmoid",
            "mixed log",
            "mixed log sigmoid",
            "Z plus beta=1",
        ],
        loss="O0 first 256 Train eval P0/max(D0,1e-8); 200 equal dB points, continuous clamp only",
        projection="joint box minimum SI standardized squared displacement, lexical, ties to even",
        groups=[
            "Full",
            "Regular",
            "Difficult",
            "OP Pass",
            "OP Fail",
            "Core",
            "Core Pass",
            "Core Fail",
        ],
        difficulty="reference > Q3+1.5 IQR by topology",
        core_target="interior peak [10,40) GHz, boost [3,10) dB",
        band_GHz=[10, 40],
        thresholds=[0.1, 0.25, 0.5, 1, 2],
        metrics="candidate/continuous full and band mean median p90 p95 max pooled, threshold rates, raw Z RMSE, bounds, SI MAE median relative R2 contribution, RC/Path products",
        diagnostics="IQR 1.5 and upper MAD 3.5 scaled (MAD=0 use IQR), top 1 and 1%, synchronized LOO frequency and Z, squared error",
        comparisons=[
            "10 vs O0_F0",
            "Fi and mean",
            "Fi-F0 interaction",
            "within F O1..4 vs O0, O3-O1 O3-O2 O1-O4",
        ],
        bootstrap=dict(
            seed=420251,
            n=2000,
            scheme="paired UID within topology, shared indices, percentile 95%, strict wins",
        ),
        limitations=PENDING,
    )
    atomic(PLAN, plan)
    (REP / "plan.sha256").write_text(sha(PLAN), encoding="ascii")
    status(plan)
    print("FROZEN", sha(PLAN), flush=True)


def validate(data, pr):
    require(sha(PLAN) == (REP / "plan.sha256").read_text().strip(), "plan hash")
    p = read(PLAN)
    require(
        p["config"] == CFG and p["code"] == {f: sha(ROOT / f) for f in SOURCES},
        "code or config drift",
    )
    for f, h in p["files"].items():
        require(sha(REP / f) == h, f)
    a = read(REP / "preflight.json")
    require(
        data.identity == a["source"] and a["proxy"] == pr.info,
        "data/proxy/runtime changed",
    )
    for t in CLASSES:
        top = Top(data, pr, t)
        require(top.stats == a["topologies"][t]["scaler"], "transform drift")
        for r in p["index"]:
            if r["topology"] == t:
                require(
                    r["initial"] == tensor_hash(top.fresh().state_dict()),
                    "initial drift",
                )
    return p


def status(plan, save=True):
    rows = []
    for row in plan["index"]:
        path = ROOT / row["run"] / "progress.json"
        rec = (
            read(path) if path.exists() else dict(status="PENDING", epoch=0, seconds=0)
        )
        rows.append({**row, **rec})
    df = pd.DataFrame(rows)
    if save:
        atomic(REP / "run_index.csv", df)
    print(
        now(),
        int((df.status == "COMPLETE").sum()),
        "/40",
        int(df.epoch.sum()),
        "/12000",
        flush=True,
    )
    if not save:
        print(
            df[df.status != "PENDING"][
                ["id", "trial", "topology", "status", "epoch", "seconds"]
            ].to_string(index=False)
        )


def load_state(path, ident, key):
    s = torch.load(path / (key + ".pt"), weights_only=True, map_location="cpu")
    history = s["history"]
    require(
        s["identity"] == ident
        and s["initial"] == ident["initial"]
        and s["epoch"] == len(history) == s["scheduler"]["last_epoch"]
        and s["best"]
        == {k: min(history, key=lambda r: r[col])["epoch"] for k, col in BEST.items()}
        and (key == "last" or s["epoch"] == s["best"][key]),
        "state integrity",
    )
    require(
        all(
            int(v["step"]) == 125 * s["epoch"] for v in s["optimizer"]["state"].values()
        ),
        "Adam steps",
    )
    return s


def progress(path, state, start, elapsed, status, **extra):
    atomic(
        path / "progress.json",
        dict(
            status=status,
            epoch=state["epoch"] if state else 0,
            seconds=elapsed + time.perf_counter() - start,
            utc=now(),
            **(state["best"] if state else {}),
            **extra,
        ),
    )


def verify(top, path, ident, prior=None):
    o = int(ident["trial"][1])
    last = load_state(path, ident, "last")
    require(last["epoch"] == 300 and len(last["history"]) == 300, "short run")
    records = {}
    for k in [*BEST, "last"]:
        s = last if k == "last" else load_state(path, ident, k)
        require(s["history"] == last["history"][: s["epoch"]], "best prefix")
        model = top.fresh()
        model.load_state_dict(s["model"], strict=True)
        val, arrays = evaluate(top, model, o, "val")
        train, _ = evaluate(top, model, o, "train")
        for col in val:
            require(val[col] == s["history"][-1][col], f"{k} {col} reload")
        require(
            np.array_equal(
                top.dom.project(arrays["candidate"])[0], arrays["candidate"]
            ),
            "idempotence",
        )
        target = path / (k + ".npz")
        if target.exists():
            with np.load(target, allow_pickle=False) as prev:
                require(
                    set(prev.files) == set(arrays)
                    and all(np.array_equal(prev[u], v) for u, v in arrays.items()),
                    "archive drift",
                )
        else:
            temp = target.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **arrays)
            temp.replace(target)
        records[k] = dict(
            epoch=s["epoch"],
            sha=sha(path / (k + ".pt")),
            pred_sha=sha(target),
            val=val,
            train=train,
            gap={col: val[col] - train[col] for col in ("candidate_mean", "z_mse")},
        )
    top.proxy.check()
    if prior:
        require(prior == records, "strict metric or file mismatch")
    atomic(path / "metrics.json", records)
    return records


def run(top, row, plan, check=False):
    path = ROOT / row["run"]
    path.mkdir(parents=True, exist_ok=True)
    ident = dict(**row, plan_sha=sha(PLAN), task=TASK, config=CFG)
    start = time.perf_counter()
    prev = read(path / "progress.json") if (path / "progress.json").exists() else {}
    elapsed = prev.get("seconds", 0)
    for f, value in [("config.json", ident), ("scaler.json", top.stats)]:
        if (path / f).exists():
            require(read(path / f) == value, "companion mismatch")
        else:
            atomic(path / f, value)
    state = load_state(path, ident, "last") if (path / "last.pt").exists() else None
    require(
        (state["epoch"] if state else 0) >= prev.get("epoch", 0),
        "checkpoint regression",
    )
    if prev.get("status") == "COMPLETE":
        for f, h in prev["hashes"].items():
            require(sha(path / f) == h, f)
        if check:
            verify(top, path, ident, read(path / "metrics.json"))
        return
    require(not check, "incomplete")
    if state:
        for k in BEST:
            if state["best"][k] == state["epoch"]:
                ck.save(path / (k + ".pt"), state)
            else:
                s = load_state(path, ident, k)
                require(
                    s["epoch"] == state["best"][k]
                    and s["history"] == state["history"][: s["epoch"]],
                    "prior best",
                )
    progress(path, state, start, elapsed, "RUNNING")
    print(
        now(), row["id"], row["trial"], top.t, "start", prev.get("epoch", 0), flush=True
    )
    e = Engine(top, row["trial"], row["lam"], ident, path, state=state)
    require(row["initial"] == e.initial, "model seed")
    # Same sampler and dropout stream as first completed run on the topology.
    baseline = ROOT / next(q["run"] for q in plan["index"] if q["topology"] == top.t)
    compare = None
    if baseline != path and (baseline / "metrics.json").exists():
        compare = pd.read_csv(baseline / "history.csv")
    for j in range(len(e.history), 300):
        changed = e.epoch()
        if compare is not None:
            require(
                all(
                    compare.loc[j, k] == e.history[-1][k]
                    for k in ("uid_sha", "rng_sha")
                ),
                "paired stream",
            )
        state = e.state()
        ck.save(path / "last.pt", state)
        for k in changed:
            ck.save(path / (k + ".pt"), state)
        atomic(path / "history.csv", pd.DataFrame(e.history))
        progress(path, state, start, elapsed, "RUNNING")
        if (j + 1) % 50 == 0:
            print(now(), row["id"], j + 1, flush=True)
    atomic(path / "history.csv", pd.DataFrame(e.history))
    top.proxy.check()
    metrics = verify(top, path, ident)
    files = ["config.json", "scaler.json", "history.csv", "metrics.json"] + [
        k + ext for k in metrics for ext in (".pt", ".npz")
    ]
    progress(
        path,
        state,
        start,
        elapsed,
        "COMPLETE",
        hashes={f: sha(path / f) for f in files},
    )
    print(now(), row["id"], "COMPLETE", flush=True)


def execute(plan, data, pr, check):
    failed = []
    for t in CLASSES:
        top = Top(data, pr, t)
        if not check:
            top.fx = trace_proxy(top)
        for r in plan["index"]:
            if r["topology"] != t:
                continue
            path = ROOT / r["run"]
            try:
                run(top, r, plan, check)
                if check:
                    print("verified", r["id"], flush=True)
            except Exception:
                err = traceback.format_exc()
                failed.append(r["id"])
                print(err, flush=True)
                with (REP / "errors.log").open("a", encoding="utf8") as f:
                    f.write(f"{now()} {r['id']} {err}\n")
                if not check and (path / "progress.json").exists():
                    prev = read(path / "progress.json")
                    prev.update(status="FAILED", error=err[-500:])
                    atomic(path / "progress.json", prev)
                pr.check()
                if "CUDA error" in err:
                    raise
            status(plan)
    require(not failed, str(failed))
    for t in CLASSES:
        streams = [
            pd.read_csv(ROOT / r["run"] / "history.csv", usecols=["uid_sha", "rng_sha"])
            for r in plan["index"]
            if r["topology"] == t
        ]
        require(
            len(streams) == 10 and all(v.equals(streams[0]) for v in streams), "streams"
        )
    if check:
        atomic(
            REP / "recheck.json",
            dict(
                utc=now(),
                runs=40,
                checkpoints=120,
                plan=sha(PLAN),
                proxy=pr.initial,
                checks="strict model load, full train/val metrics, history, predicted arrays, candidate idempotence, paired streams",
            ),
        )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "action",
        choices=["preflight", "start", "resume", "status", "recheck", "export"],
    )
    cli.add_argument("--study", choices=[STUDY], required=True)
    args = cli.parse_args()
    REP.mkdir(exist_ok=True, parents=True)
    if args.action == "status":
        return status(read(PLAN), False)
    with (REP / "study.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        data, pr = setup()
        if args.action == "preflight" and not PLAN.exists():
            return freeze(data, pr)
        plan = validate(data, pr)
        if args.action == "preflight":
            return print("Existing preflight verified", sha(PLAN))
        if args.action == "export":
            from oxf_analysis import export

            return export(REP, ROOT)
        execute(plan, data, pr, args.action == "recheck")


if __name__ == "__main__":
    main()
