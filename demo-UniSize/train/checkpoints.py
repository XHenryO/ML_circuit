"""Identity includes the fitted transform, frozen split, schema and model sources."""

import random

import numpy as np
import pandas as pd
import torch
import yaml

from models.unisize_net import UniSizeNet
from utils.io_tools import ROOT, dump, read, require, settings, sha


def identity(block, cfg):
    files = [
        "models/fastkan.py",
        "models/residual_blocks.py",
        "models/unisize_net.py",
        "data_modules/unisize_dataset.py",
        "train/inputs.py",
        "utils/data_utils.py",
    ]
    return dict(**block.identity, config=cfg, sources={p: sha(ROOT / p) for p in files})


def samples(block):
    return (
        pd.concat([v.rows.drop(columns=block.names) for v in block.sets.values()])
        .to_csv(index=False, lineterminator="\n")
        .encode("utf8")
    )


def companions(run, block, cfg):
    (run / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf8"
    )
    (run / "samples.csv").write_bytes(samples(block))
    dump(run / "parameter_scaler.json", block.stats)
    dump(run / "parameter_schema.json", block.schema)
    dump(run / "identity.json", identity(block, cfg))


def rng_state(device):
    name, keys, *tail = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [name, keys.tolist(), *tail],
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, *tail = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *tail))
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def inspect_checkpoint(path, smoke):
    require(path.name in ("best.pt", "last.pt"), "expected best.pt or last.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["identity"]["smoke"] is smoke,
        "smoke/formal mismatch: explicitly use --smoke-test for smoke runs",
    )
    return state


def load(path, block, cfg, device, best=True):
    state = inspect_checkpoint(path, block.identity["smoke"])
    run = path.parent
    expected = identity(block, cfg)
    require(
        state["identity"] == expected and read(run / "identity.json") == expected,
        "checkpoint topology, dataset, scaler, schema, configuration or model source mismatch",
    )
    stats = read(run / "parameter_scaler.json")
    require(
        settings(run / "config.yaml") == cfg
        and read(run / "parameter_schema.json") == block.schema
        and stats == block.stats
        and (run / "samples.csv").read_bytes() == samples(block),
        "run configuration, parameter schema, scaler or samples mismatch",
    )
    record = min(state["history"], key=lambda r: r["val_mse"])
    require(
        state["epoch"] == len(state["history"])
        and record["epoch"] == state["best_epoch"]
        and record["val_mse"] == state["best_loss"],
        "inconsistent checkpoint history",
    )
    if best:
        require(
            path.name == "best.pt" and state["epoch"] == state["best_epoch"],
            "expected validation best.pt",
        )
    # Recomputed train-only moments are the audit reference. Use the saved moments at runtime.
    block.scaler.mean_ = np.asarray(stats["mean"], dtype=np.float64)
    block.scaler.scale_ = np.asarray(stats["scale"], dtype=np.float64)
    model = UniSizeNet(block.topology, len(block.names), **cfg["model"])
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device).eval(), state
