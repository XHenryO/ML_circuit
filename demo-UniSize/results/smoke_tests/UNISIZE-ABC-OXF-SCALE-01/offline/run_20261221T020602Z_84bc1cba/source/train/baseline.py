"""Epoch boundaries include optimizer, cosine phase, model and all RNG states."""

import math
import time

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.unisize_net import UniSizeNet
from train import checkpoints as ck
from utils.io_tools import (
    RESULTS,
    ROOT,
    dump,
    new_run,
    require,
    runtime,
    seed_everything,
    sha,
)


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total = torch.zeros((), device=device, dtype=torch.float64)
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x), y)
            if optimizer:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                optimizer.step()
            total += loss.detach().double() * len(x)
    mse = total.item() / len(loader.dataset)
    require(math.isfinite(mse), "nonfinite epoch loss")
    return mse


def train(data, t, device, smoke=False, resume=None, stop_after=None):
    cfg = data.cfg
    tr = cfg["training"]
    epochs = cfg["smoke"]["epochs"] if smoke else tr["epochs"]
    require(
        tr["optimizer"] == "Adam"
        and tr["scheduler"] == "CosineAnnealingLR"
        and tr["loss"] == "MSE"
        and 0 <= tr["eta_min"] <= tr["lr"]
        and tr["lr"] > 0
        and tr["batch_size"] > 0
        and epochs > 0,
        "invalid training settings",
    )
    seed = tr["seed"] + data.meta["classes"][t]
    seed_everything(seed)
    block = data.topology(t, smoke)
    if resume:
        model, state = ck.load(resume, block, cfg, device, best=False)
        require(resume.name == "last.pt", "resume requires last.pt")
        _, prior = ck.load(resume.with_name("best.pt"), block, cfg, device)
        require(
            prior["epoch"] == state["best_epoch"]
            and prior["history"] == state["history"][: prior["epoch"]],
            "inconsistent previous best",
        )
    else:
        model = UniSizeNet(t, len(block.names), **cfg["model"]).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=tr["eta_min"]
    )
    loaders = {
        k: DataLoader(block.sets[k], batch_size=tr["batch_size"], shuffle=k == "train")
        for k in ("train", "val")
    }
    history = []
    best, best_epoch = math.inf, 0
    if resume:
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        history = state["history"]
        best, best_epoch = state["best_loss"], state["best_epoch"]
        require(
            sched.last_epoch == len(history)
            and sched.T_max == epochs
            and opt.param_groups[0]["lr"] == sched.get_last_lr()[0],
            "scheduler phase mismatch",
        )
        ck.restore_rng(state["rng"], device)
    end = epochs if stop_after is None else stop_after
    require(
        len(history) < end <= epochs,
        "no remaining epochs, or stop-after outside schedule",
    )
    parent = RESULTS / ("smoke_tests" if smoke else "unisize") / cfg["experiment"] / t
    run = new_run(parent)
    ck.companions(run, block, cfg)
    dump(
        run / "runtime.json",
        dict(
            **runtime(device),
            seed=seed,
            epochs=epochs,
            training_source=sha(ROOT / "train/baseline.py"),
            resume_sha=sha(resume) if resume else None,
        ),
    )
    if resume:
        ck.save(run / "best.pt", prior)
    ident = ck.identity(block, cfg)
    for epoch in range(len(history) + 1, end + 1):
        tic = time.perf_counter()
        lr = opt.param_groups[0]["lr"]
        a = run_epoch(model, loaders["train"], device, opt)
        b = run_epoch(model, loaders["val"], device)
        sched.step()
        history.append(
            {
                "epoch": epoch,
                "train_mse": a,
                "val_mse": b,
                "train_rmse": math.sqrt(a),
                "val_rmse": math.sqrt(b),
                "lr": lr,
                "epoch_seconds": time.perf_counter() - tic,
            }
        )
        print(f"{t} {epoch}/{epochs} train={a:.6g} val={b:.6g} lr={lr:.5g}", flush=True)
        improved = b < best
        if improved:
            best, best_epoch = b, epoch
        state = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_loss": best,
            "state_dict": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "history": history,
            "identity": ident,
            "rng": ck.rng_state(device),
        }
        if improved:
            ck.save(run / "best.pt", state)
        ck.save(run / "last.pt", state)
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
    summary = {
        "topology": t,
        "smoke": smoke,
        "epoch": end,
        "complete": end == epochs,
        "best_epoch": best_epoch,
        "best_val_mse": best,
        "train_n": len(block.sets["train"]),
    }
    dump(run / "summary.json", summary)
    if end == epochs:
        from evaluation.plots import training
        from evaluation.unisize_eval import evaluate

        model, _ = ck.load(run / "best.pt", block, cfg, device)
        training(run, history, block)
        for split in ["val"] if smoke else ["val", "test"]:
            summary[split] = evaluate(model, block, split, run, device, run / "best.pt")
        dump(run / "summary.json", summary)
    return run
