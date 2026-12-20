"""Fixed, validation-only UniSize regularization study. Run from demo-UniSize."""
import argparse
import json
from datetime import UTC, datetime
import math
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from evaluation.data_scale_analysis import csv, infer, relpath, saved_predictions
from evaluation.unisize_eval import evaluate
from models.unisize_net import UniSizeNet
from train import checkpoints as ck
from train.baseline import run_epoch
from train.inputs import CLASSES, Release
from utils.io_tools import (ABC, ROOT, RESULTS, device_for, dump, new_run, read, release,
                            require, runtime, seed_everything, settings, sha)

STUDY = "abc_reg_01"
REGISTRY = RESULTS / "unisize/UNISIZE-ABC-01/summary/run_20261220T034237Z_fd048dea/registry.json"
REG_SHA = "748108975940afaeb7a01e2b8c789357a0d675e97058027dd27629c0509e7ada"
DEST = ROOT / "reports/step3_regularization" / STUDY
RUNS = RESULTS / "unisize/STEP3_REG" / STUDY
MATRIX = {"B0": (.003, 0.), "D1": (.01, 0.), "D2": (.03, 0.), "D3": (.05, 0.),
          "D4": (.10, 0.), "W1": (.003, 1e-6), "W2": (.003, 1e-5), "W3": (.003, 1e-4)}
EPOCHS, STEPS, BOOT_SEED, REPEATS = 300, 238, 20261220, 2000
SOURCE = Path(__file__).resolve()


def now():
    return datetime.now(UTC).isoformat()


def config(trial):
    cfg = settings(ABC)
    drop, decay = MATRIX[trial]
    if trial.startswith("D"):
        cfg["model"]["dropout"] = drop
    if trial.startswith("W"):
        cfg["training"]["weight_decay"] = decay
    require((cfg["model"]["dropout"], cfg["training"]["weight_decay"]) == (drop, decay), "factor mismatch")
    release(cfg)
    return cfg


def initial(block, cfg, device, model=None):
    tr = cfg["training"]
    if model is None:
        model = UniSizeNet(block.topology, len(block.names), **cfg["model"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["epochs"], eta_min=tr["eta_min"])
    drop = {name: layer.p for name, layer in model.named_modules() if isinstance(layer, torch.nn.Dropout)}
    group, = opt.param_groups
    require(len(drop) == 5 and set(drop.values()) == {cfg["model"]["dropout"]}
            and model.blocks[0].attention.dropout == 0 and model.blocks[0].attention.num_heads == 4
            and model.blocks[0].tokens == 16 and group["weight_decay"] == tr["weight_decay"]
            and not group.get("decoupled_weight_decay", False)
            and len(group["params"]) == len(list(model.parameters())), "instantiation mismatch")
    audit = dict(dropout=drop, attention_dropout=model.blocks[0].attention.dropout,
                 optimizer=type(opt).__name__, parameter_count=len(group["params"]),
                 options={k: v for k, v in group.items() if k != "params"})
    return model, opt, schedule, audit


def verify_state(state, cfg):
    epoch = state["epoch"]
    sched = state["scheduler"]
    group, = state["optimizer"]["param_groups"]
    steps = {int(s["step"]) for s in state["optimizer"]["state"].values()}
    require(0 < epoch <= EPOCHS and steps == {STEPS * epoch}
            and len(state["optimizer"]["state"]) == len(group["params"])
            and group["weight_decay"] == cfg["training"]["weight_decay"]
            and not group.get("decoupled_weight_decay", False)
            and sched["T_max"] == EPOCHS and sched["last_epoch"] == epoch
            and sched["eta_min"] == 1e-6 and sched["_last_lr"] == [group["lr"]]
            and state["rng"]["cuda"] is not None, "Adam, cosine phase or RNG mismatch")
    history = pd.DataFrame(state["history"])
    require(np.isfinite(history.to_numpy()).all(), "nonfinite training history")
    np.testing.assert_array_equal(history.epoch, np.arange(1, epoch + 1))
    expected = 1e-6 + (1e-4 - 1e-6) * (1 + np.cos(np.arange(epoch + 1)*np.pi/EPOCHS)) / 2
    np.testing.assert_allclose([*history.lr, group["lr"]], expected, rtol=1e-10)
    return steps.pop()


def verify_run(run, trial, block, device):
    cfg = config(trial)
    env = read(run / "runtime.json")
    summary = read(run / "summary.json")
    require(summary["complete"] and not summary["smoke"] and summary["epoch"] == EPOCHS
            and summary["train_n"] == block.stats["n"] == 7600 and summary["val"]["n"] == 950
            and summary["topology"] == block.topology and env["device"] == "cuda"
            and env["seed"] == 42 + CLASSES[block.topology] and env["epochs"] == EPOCHS
            and env["training_source"] == sha(ROOT / "train/baseline.py"), "formal run metadata")
    if trial != "B0":
        require(env["trial"] == trial and env["study"] == STUDY and "test" not in summary
                and not (run / "development_test").exists() and run.parent == RUNS / trial / block.topology,
                "study isolation")
    hist = csv(run / "history.csv")
    pred = saved_predictions(run, block.sets["val"], block, "val", summary)
    info = {"best_sha": sha(run / "best.pt"), "last_sha": sha(run / "last.pt"),
            "history_sha": sha(run / "history.csv"), "best_epoch": summary["best_epoch"],
            "training_seconds": hist.epoch_seconds.sum(), "val_rmse": summary["val"]["rmse"]}
    for name in ("best", "last"):
        model, state = ck.load(run / f"{name}.pt", block, cfg, device, best=name == "best")
        updates = verify_state(state, cfg)
        epoch = state["epoch"]
        require(epoch == (summary["best_epoch"] if name == "best" else EPOCHS)
                and state["best_epoch"] == summary["best_epoch"] and state["best_loss"] == summary["best_val_mse"],
                "best or last epoch mismatch")
        pd.testing.assert_frame_equal(pd.DataFrame(state["history"]), hist.iloc[:epoch], check_exact=True)
        info[name + "_updates"] = updates
        for split in ("train", "val"):
            ds = block.sets[split]
            z = infer(model.eval(), ds.tensors[0], device)
            mse = float(np.mean((z - ds.z)**2))
            require(math.isfinite(mse), "nonfinite evaluation")
            info[name + "_" + split + "_mse"] = mse
            if split == "val":
                np.testing.assert_allclose(mse, hist.val_mse.iloc[epoch-1], rtol=1e-5)
                if name == "best":
                    np.testing.assert_allclose(z, block.scaler.transform(pred), rtol=1e-4, atol=3e-5)
        info[name + "_gap"] = info[name + "_val_mse"] - info[name + "_train_mse"]
    return info, hist, pred


def preflight(device):
    require(sha(REGISTRY) == REG_SHA and sha(ABC) ==
            "6148308bbcdf959a27ee42d4fa723b489cb0378feffe5ea3e7be22be6f17a5d5", "registry or YAML changed")
    registry = read(REGISTRY)
    data = Release(config("B0"))
    blocks = {t: data.topology(t) for t in CLASSES}
    step2 = ROOT / "reports/step2_data_scale_analysis/tables"
    refs = csv(step2 / "experiment_identity.csv").query("model == 'ABC'").set_index("topology")
    previous = csv(step2 / "training_summary.csv").query("model == 'ABC'").set_index("topology")
    baseline = {}
    for t, block in blocks.items():
        run = (ROOT / registry[t]).parent
        require(run.name == refs.loc[t, "run"] and run.parent == REGISTRY.parents[2] / t, "B0 registry")
        info, hist, _ = verify_run(run, "B0", block, device)
        require(all(refs.loc[t, key] == info[key] for key in ("best_sha", "last_sha", "history_sha")), "Step 2 digest")
        for key in ("best", "last"):
            np.testing.assert_allclose(info[key + "_gap"], previous.loc[t, key + "_eval_gap"], atol=1e-6)
        baseline[t] = dict(run=relpath(run), **info)
        print("B0 verified", t, info["best_epoch"], info["val_rmse"],
              "rebound %", 100*(hist.val_mse.iloc[-1]/hist.val_mse.min()-1), flush=True)
    checks = {}
    for trial in MATRIX:
        cfg = config(trial)
        for t, block in blocks.items():
            model, opt, schedule, audit = initial(block, cfg, device)
            checks[trial + "/" + t] = audit
            print(trial, t, audit, flush=True)
            del model, opt, schedule
    plan = dict(study=STUDY, registry=relpath(REGISTRY), registry_sha=REG_SHA,
                config_sha=sha(ABC), runner_sha=sha(SOURCE), release=data.identity,
                configs={k: config(k) for k in MATRIX}, instantiated=checks,
                baseline={t: {k: v for k, v in row.items() if k in ("run", "best_sha", "last_sha", "history_sha")}
                          for t, row in baseline.items()},
                selection="Earliest minimum val MSE per topology. Equal mean of 4 validation RMSE, ascending within B0+D and B0+W. B0 first on ties.",
                recommendation="Retain B0 if the macro paired 95% interval includes zero or improvement is confined to rebound. Check topology costs.",
                bootstrap=dict(seed=BOOT_SEED, draws=REPEATS, scope="paired UID within topology, shared across trials"),
                evaluation=["val"], fixed_gap=["train", "val"])
    DEST.mkdir(parents=True, exist_ok=True)
    freeze = DEST / "plan.json"
    if freeze.exists():
        require(read(freeze) == json.loads(json.dumps(plan)), "frozen study plan changed")
    else:
        dump(freeze, plan)
    return blocks, baseline


def save_progress(rows):
    tmp = DEST / "run_index.tmp"
    pd.DataFrame(rows.values()).to_csv(tmp, index=False)
    tmp.replace(DEST / "run_index.csv")


def finish_validation(run, block, cfg, device, state):
    best, prior = ck.load(run / "best.pt", block, cfg, device)
    require(prior["history"] == state["history"][:prior["epoch"]] and prior["epoch"] == state["best_epoch"],
            "best does not belong to current history")
    folder = run / "validation"
    if not folder.exists():
        staging = new_run(run / "evaluation_staging")
        evaluate(best, block, "val", staging, device, run / "best.pt")
        (staging / "validation").rename(folder)
        staging.rmdir()
        if not any(staging.parent.iterdir()):
            staging.parent.rmdir()
    metrics = read(folder / "metrics.json")
    summary = dict(topology=block.topology, smoke=False, epoch=EPOCHS, complete=True,
                   best_epoch=state["best_epoch"], best_val_mse=state["best_loss"], train_n=7600,
                   val={k: v for k, v in metrics["normalized"].items() if k != "per_parameter"} | {"n": metrics["n"]})
    dump(run / "summary.json", summary)


def execute(row, block, device, rows):
    t, trial = block.topology, row["trial"]
    cfg = config(trial)
    tr = cfg["training"]
    seed = tr["seed"] + CLASSES[t]
    seed_everything(seed)
    parent = RUNS / trial / t
    existing = list(parent.glob("run_*"))
    require(len(existing) <= 1, "ambiguous run identity")
    run = existing[0] if existing else new_run(parent)
    row.update(run=relpath(run), status="running", start_utc=row.get("start_utc") or now(), error="")
    save_progress(rows)
    history = []
    best, best_epoch = math.inf, 0
    model = None
    if (run / "last.pt").exists():
        env = read(run / "runtime.json")
        require(env["study"] == STUDY and env["trial"] == trial and env["seed"] == seed
                and env["runner_sha"] == sha(SOURCE) and env["training_source"] == sha(ROOT / "train/baseline.py")
                and env["device"] == "cuda", "resume identity mismatch")
        model, state = ck.load(run / "last.pt", block, cfg, device, best=False)
        verify_state(state, cfg)
        history = state["history"]
        best, best_epoch = state["best_loss"], state["best_epoch"]
        if best_epoch == len(history) and (not (run / "best.pt").exists()
                                          or ck.inspect_checkpoint(run / "best.pt", False)["epoch"] != best_epoch):
            ck.save(run / "best.pt", state)
        _, prior = ck.load(run / "best.pt", block, cfg, device)
        require(prior["epoch"] == best_epoch and prior["history"] == history[:best_epoch], "resume prior best")
        if len(history) == EPOCHS and (run / "summary.json").exists():
            return run
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
    else:
        require(not (run / "best.pt").exists() and not (run / "history.csv").exists(), "missing last.pt")
        ck.companions(run, block, cfg)
        dump(run / "runtime.json", dict(**runtime(device), seed=seed, epochs=EPOCHS, study=STUDY, trial=trial,
             runner_sha=sha(SOURCE), training_source=sha(ROOT / "train/baseline.py"), start_utc=row["start_utc"]))
    model, opt, schedule, audit = initial(block, cfg, device, model)
    print(trial, t, "actual", audit, flush=True)
    loaders = {k: DataLoader(block.sets[k], batch_size=tr["batch_size"], shuffle=k == "train")
               for k in ("train", "val")}
    require(len(loaders["train"]) == STEPS, "unexpected batch count")
    ident = ck.identity(block, cfg)
    if history:
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        ck.restore_rng(state["rng"], device)
    for epoch in range(len(history) + 1, EPOCHS + 1):
        tic = time.perf_counter()
        lr = opt.param_groups[0]["lr"]
        a = run_epoch(model, loaders["train"], device, opt)
        b = run_epoch(model, loaders["val"], device)
        schedule.step()
        history.append(dict(epoch=epoch, train_mse=a, val_mse=b, train_rmse=math.sqrt(a),
                            val_rmse=math.sqrt(b), lr=lr, epoch_seconds=time.perf_counter()-tic))
        improved = b < best
        if improved:
            best, best_epoch = b, epoch
        state = dict(epoch=epoch, best_epoch=best_epoch, best_loss=best, state_dict=model.state_dict(),
                     optimizer=opt.state_dict(), scheduler=schedule.state_dict(), history=history,
                     identity=ident, rng=ck.rng_state(device))
        require({int(v["step"]) for v in opt.state.values()} == {epoch * STEPS}, "Adam updates")
        ck.save(run / "last.pt", state)
        if improved:
            ck.save(run / "best.pt", state)
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        print(now(), trial, t, epoch, "train", a, "val", b, "best", best_epoch, "lr", lr, flush=True)
    finish_validation(run, block, cfg, device, state)
    return run


def main():
    import msvcrt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    device = device_for(args.device)
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "study.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        blocks, baseline = preflight(device)
        if args.check_only:
            return
        rows = {}
        for trial, (drop, decay) in MATRIX.items():
            for t in CLASSES:
                row = dict(trial=trial, topology=t, dropout=drop, weight_decay=decay, status="pending",
                           run="", start_utc="", end_utc="", error="")
                if trial == "B0":
                    row.update(baseline[t], status="reused")
                    run = ROOT / row["run"]
                    for field, file in [("start_utc", "config.yaml"), ("end_utc", "summary.json")]:
                        row[field] = datetime.fromtimestamp((run / file).stat().st_mtime, UTC).isoformat()
                rows[trial, t] = row
        for (trial, t), row in rows.items():
            if trial == "B0":
                continue
            try:
                run = execute(row, blocks[t], device, rows)
                info, _, _ = verify_run(run, trial, blocks[t], device)
                row.update(info, status="complete", start_utc=read(run / "runtime.json")["start_utc"],
                           end_utc=datetime.fromtimestamp((run / "summary.json").stat().st_mtime, UTC).isoformat())
                print("VERIFIED", trial, t, info, flush=True)
            except Exception as exc:
                row.update(status="failed", error=str(exc), end_utc=now())
                traceback.print_exc()
            save_progress(rows)
        require(all(r["status"] in ("reused", "complete") for r in rows.values()), "see failed rows")


if __name__ == "__main__":
    main()
