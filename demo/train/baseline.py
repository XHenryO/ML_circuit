"""Shared FALCON script logic, with validation-only model selection and epoch resume."""

import argparse
import platform
import random
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from evaluation.metrics import evaluate_gnn, evaluate_mlp
from evaluation.plots import history_plots
from models.circuit_gnn import CircuitGNN
from models.mlp_classifier import MLPClassifier
from prepare_dataset import CLASSES, ROOT, dump, old, require, write_yaml
from preprocess import fingerprint
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader

from train.epochs import run_epoch
from train.inputs import curve_inputs, read_data


def seed_everything(seed=42):
    # falcon_code/utils/io_tools.py
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)


def init_weights(m):
    # falcon_code/utils/model_utils.py
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)
    elif hasattr(m, "lin") and isinstance(m.lin, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.lin.weight)
        if m.lin.bias is not None:
            torch.nn.init.zeros_(m.lin.bias)


def yaml_read(path):
    return yaml.safe_load(path.read_text(encoding="utf8"))


def settings(path, kind):
    cfg = yaml_read(path)
    tr = cfg["training"]
    require(cfg["experiment"].startswith(kind.upper() + "-") and kind in cfg, "wrong experiment")
    require(Path(cfg["experiment"]).name == cfg["experiment"], "invalid experiment name")
    require(
        tr["optimizer"] == "Adam" and tr["batch_size"] > 0 and tr["epochs"] > 0,
        "invalid training config",
    )
    return cfg


def new_run(parent):
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = parent / f"run_{stamp}_{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def make_model(kind, root, cfg, device):
    if kind == "mlp":
        return MLPClassifier(
            input_dim=cfg["dimension"], output_dim=len(CLASSES), **cfg["model"]
        ).to(device)
    model = CircuitGNN(
        out_dim=cfg["dimension"],
        param_templates=yaml_read(root / "param_templates.yaml"),
        str_params_templates=yaml_read(root / "str_params_templates.yaml"),
        **cfg["model"],
    ).to(device)
    model.apply(init_weights)
    return model


def runtime(device):
    return dict(
        python=platform.python_version(),
        device=str(device),
        hardware=torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.machine(),
        packages={
            pkg: version(pkg)
            for pkg in (
                "torch",
                "torch-geometric",
                "numpy",
                "pandas",
                "scikit-learn",
                "matplotlib",
                "joblib",
                "PyYAML",
                "networkx",
            )
        },
    )


def provenance(kind, cfg, meta, root, rows, scalers, curve):
    sources = [
        "prepare_dataset.py",
        "ctle_dataset_loader.py",
        "preprocess.py",
        "data_modules/circuit_dataset.py",
        "data_modules/netlist2graph.py",
        "data_modules/graph_convertor.py",
        "utils/data_utils.py",
        "utils/encoders.py",
        "models/mlp_classifier.py",
        "models/circuit_gnn.py",
        "train/inputs.py",
        "train/baseline.py",
        "train/epochs.py",
        "evaluation/metrics.py",
        "evaluation/plots.py",
    ]
    # Statistics identify the actual fitted transform even for in-memory curve scalers.
    fit = [
        [float(s.mean_[0]), float(s.var_[0]), float(s.scale_[0]), int(s.n_samples_seen_)]
        for s in scalers
    ]
    return dict(
        kind=kind,
        experiment=cfg["experiment"],
        model=cfg["model"],
        version=old.jread(root / "manifest.json")["version"],
        data=meta,
        splits_csv=old.sha(root / "splits.csv"),
        curve=curve,
        scaler_stats_sha=fingerprint(fit),
        uid_sha={k: fingerprint(v.uid.tolist()) for k, v in rows.items()},
        sources={s: old.sha(ROOT / s) for s in sources},
    )


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def fit(kind, model, loaders, device, cfg, run, identity, env, previous):
    tr = cfg["training"]
    optimizer = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, **tr["scheduler"]) if tr["scheduler"] else None
    best, best_epoch, stale, start = float("inf"), 0, 0, 1
    history = []
    if previous:
        for key, value in tr.items():
            if key not in ("epochs", "device"):
                require(previous["config"]["training"][key] == value, f"resume mismatch: {key}")
        start = previous["epoch"] + 1
        require(start <= tr["epochs"], "increase the total epochs for resume")
        optimizer.load_state_dict(previous["optimizer"])
        if scheduler:
            scheduler.load_state_dict(previous["scheduler"])
        history = previous["history"].copy()
        best, best_epoch, stale = previous["best_loss"], previous["best_epoch"], previous["stale"]
        restore_rng(previous["rng"], device)
    scaler_sha = old.sha(run / "scaler.pkl")
    samples_sha = old.sha(run / "samples.csv")
    for epoch in range(start, tr["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        train = run_epoch(kind, model, loaders["train"], device, optimizer)
        val = run_epoch(kind, model, loaders["val"], device)
        if scheduler:
            scheduler.step(val["loss"])
        improved = val["loss"] < best
        if improved:
            best, best_epoch, stale = val["loss"], epoch, 0
        else:
            stale += 1
        row = dict(epoch=epoch, lr=lr, best_epoch=best_epoch)
        for split, metrics in [("train", train), ("val", val)]:
            row.update({f"{split}_{key}": v for key, v in metrics.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(run / "training_history.csv", index=False)
        print(row, flush=True)
        rng = dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        )
        state = dict(
            epoch=epoch,
            best_epoch=best_epoch,
            best_loss=best,
            stale=stale,
            state_dict=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict() if scheduler else None,
            history=history,
            rng=rng,
            config=cfg,
            identity=identity,
            runtime=env,
            scaler_file_sha=scaler_sha,
            samples_file_sha=samples_sha,
        )
        if improved:
            save_checkpoint(run / "best.pt", state)
        save_checkpoint(run / "last.pt", state)
        if tr["early_stopping"] and stale >= tr["early_stopping"]:
            break
    best_state = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    require(
        best_state["epoch"] == best_epoch and best_state["identity"] == identity,
        "invalid best checkpoint",
    )
    model.load_state_dict(best_state["state_dict"])
    history_plots(run, pd.DataFrame(history), kind)
    return best_epoch


def execute(
    kind, cfg, config_path, *, resume=None, evaluate=None, split="test", curve=None, parent=None
):
    tr = cfg["training"]
    device_name = tr["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    require(device_name in ("cpu", "cuda"), "device must be cpu, cuda or auto")
    device = torch.device(device_name)
    seed_everything(tr["seed"])
    root, sets, scalers, meta, rows = read_data(kind, cfg, config_path)
    previous = None
    checkpoint = resume or evaluate
    if checkpoint:
        # Trusted research checkpoints include Python and NumPy random state.
        previous = torch.load(checkpoint, map_location="cpu", weights_only=False)
        curve = previous["identity"]["curve"]
        require(
            old.sha(checkpoint.with_name("scaler.pkl")) == previous["scaler_file_sha"]
            and old.sha(checkpoint.with_name("samples.csv")) == previous["samples_file_sha"],
            "checkpoint companion mismatch",
        )
        if evaluate:
            require(
                previous["epoch"] == previous["best_epoch"],
                "evaluate the validation-best checkpoint",
            )
    if curve:
        fitted = joblib.load(checkpoint.with_name("scaler.pkl")) if checkpoint else None
        sets, scalers, rows = curve_inputs(kind, cfg, root, sets, rows, **curve, scalers=fitted)
    identity = provenance(kind, cfg, meta, root, rows, scalers, curve)
    if previous:
        require(previous["identity"] == identity, "checkpoint/data/architecture/source mismatch")
    if parent is None:
        parent = ROOT / cfg["results_root"] / kind / cfg["experiment"]
        if curve:
            parent = parent / "curve_replay"
        if evaluate:
            parent = parent / "evaluation"
    require(not parent.resolve().is_relative_to(root), "results must be outside dataset")
    run = new_run(parent)
    print("Run directory", run, flush=True)
    env = runtime(device)
    dump(run / "runtime.json", env)
    dump(run / "identity.json", identity)
    write_yaml(run / "config.yaml", cfg)
    if checkpoint:
        dump(
            run / "parent.json",
            dict(
                run=checkpoint.parent.name, checkpoint=checkpoint.name, sha256=old.sha(checkpoint)
            ),
        )
    joblib.dump(scalers, run / "scaler.pkl")
    pd.concat([v.assign(run_position=np.arange(len(v))) for v in rows.values()]).to_csv(
        run / "samples.csv", index=False, lineterminator="\n"
    )
    batch_size = tr["batch_size"]
    if kind == "gnn" and not evaluate:
        require(
            batch_size > 1 and len(sets["train"]) % batch_size != 1,
            "Choose a batch size without a singleton training batch for BatchNorm",
        )
    loaders = {
        k: DataLoader(ds, batch_size=batch_size, shuffle=k == "train") for k, ds in sets.items()
    }
    model = make_model(kind, root, cfg, device)
    if previous:
        model.load_state_dict(previous["state_dict"], strict=True)
    if resume:
        # A resumed run can finish without improving. Carry over the complete best epoch.
        prior_best = torch.load(resume.with_name("best.pt"), map_location="cpu", weights_only=False)
        require(
            prior_best["identity"] == identity
            and prior_best["epoch"] == previous["best_epoch"]
            and prior_best["best_loss"] == previous["best_loss"],
            "inconsistent previous best",
        )
        prior_best.update(
            scaler_file_sha=old.sha(run / "scaler.pkl"),
            samples_file_sha=old.sha(run / "samples.csv"),
        )
        save_checkpoint(run / "best.pt", prior_best)
    if evaluate:
        best_epoch = previous["epoch"]
        splits = [split]
    else:
        best_epoch = fit(kind, model, loaders, device, cfg, run, identity, env, previous)
        splits = ["val"] if curve else ["val", "test"]
    result = {"best_epoch": best_epoch, "training_count": len(sets["train"])}
    for k in splits:
        out = run / ("development_test" if k == "test" else "validation")
        out.mkdir()
        scores, pred, true, uids = run_epoch(kind, model, loaders[k], device, collect=True)
        if kind == "mlp":
            metrics = evaluate_mlp(out, rows[k], pred, true, cfg)
        else:
            require(uids == rows[k].uid.tolist(), "graph evaluation UID order changed")
            metrics = evaluate_gnn(out, rows[k], pred, true, scalers, meta, root, cfg)
        result[k] = {**scores, **metrics}
        dump(out / "metrics.json", result[k])
    dump(run / "summary.json", result)
    return run, result


def main(kind):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    if args.config is None:
        checkpoint = args.resume or args.evaluate
        args.config = (
            checkpoint.with_name("config.yaml")
            if checkpoint
            else ROOT / "configs" / f"{kind}_01.yaml"
        )
    cfg = settings(args.config, kind)
    for key in ("device", "epochs", "batch_size"):
        if getattr(args, key) is not None:
            cfg["training"][key] = getattr(args, key)
    require(cfg["training"]["batch_size"] > 0 and cfg["training"]["epochs"] > 0, "invalid CLI size")
    execute(kind, cfg, args.config, resume=args.resume, evaluate=args.evaluate, split=args.split)
