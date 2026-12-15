"""Read the audited Step 2.5 artifacts without creating or altering a split."""

import numpy as np
import pandas as pd
import torch
from prepare_dataset import CLASSES, ROOT, old, require
from preprocess import MODES, SPLITS, features, index_for, load_bundle
from torch.utils.data import Subset
from utils.data_utils import CircuitGraphWithNormalizedY, fit_performance_scaler, scale

# Identifies the already reviewed row order, split membership, and raw manifest.
SPLIT_SHA = "f1b39a16f07ff55f02c9db3244da25eb3e57f2f479f8c20e46d5a051669ed0df"


def read_data(kind, cfg, config_path):
    root = (ROOT / cfg["dataset_root"]).resolve()
    try:
        sets, scalers, meta = load_bundle(kind, root, cfg)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        suggested = (
            cfg["dataset_root"]
            if root != (ROOT / "dataset").resolve()
            else "bundles/" + cfg["experiment"]
        )
        raise ValueError(
            f"{kind} data unavailable or incompatible: {exc}. Check the bundle. "
            f"For a new mode copy the audited dataset to a NEW root first, then from demo run "
            f'python preprocess.py {kind} --config "{config_path}" --dataset-root "{suggested}" --replace. '
            "Keep dataset_root in the config pointed at that copy."
        ) from exc
    manifest = old.jread(root / "manifest.json")
    index = index_for(root)
    aux = pd.read_csv(root / "splits.csv")
    require(index.equals(aux[index.columns]), "splits.csv does not match sample_index.csv")
    require(
        meta["classes"] == CLASSES and index.label.equals(index.topology.map(CLASSES)),
        "class mapping changed",
    )
    require(meta["signature"]["split_sha"] == SPLIT_SHA, "Expected the reviewed Stage 4A+B split")
    with np.load(root / "data_splits.npz") as data:
        require(
            data["manifest_sha"].item() == meta["signature"]["manifest_sha"]
            and data["seed"].item() == cfg["seed"] == 42,
            "unexpected split version",
        )
        parts = {k: data[k] for k in SPLITS}
    require(
        np.array_equal(np.sort(np.concatenate(list(parts.values()))), index.index),
        "overlapping or missing rows",
    )
    require(aux.groupby("duplicate_group").split.nunique().max() == 1, "duplicate across splits")
    width = meta["dimension"]
    n = meta["points"]
    mode = cfg[kind]["mode"]
    require(
        meta["order"] == MODES[mode]
        and width == cfg["dimension"] == len(meta["order"]) * n
        and len(scalers) == width
        and all(s.n_samples_seen_ == len(parts["train"]) for s in scalers),
        "unexpected feature/scaler shape or fit count",
    )
    ii, hz = np.asarray(meta["indices"]), np.asarray(meta["frequency_hz"])
    require(
        len(ii) == len(hz) == n
        and n >= 2
        and np.all(np.diff(ii) > 0)
        and ii[0] >= 0
        and ii[-1] < manifest["points"]
        and np.all(np.diff(hz) > 0),
        "invalid selected frequency axis",
    )
    for t in CLASSES:
        with np.load(root / t / "ac_response.npz") as z:
            require(np.array_equal(z["frequency"][ii], hz), f"{t} frequency axis mismatch")
    rows = {}
    for k, ids in parts.items():
        rows[k] = aux.iloc[ids].reset_index(drop=True)
        r = rows[k]
        require(
            r.split.eq(k).all()
            and np.array_equal(r.position, np.arange(len(ids)))
            and len(sets[k]) == len(ids),
            f"{k} position or length mismatch",
        )
        if kind == "mlp":
            require(
                all(
                    x.shape == (width,) and x.dtype == torch.float32 and y == label
                    for (x, y), label in zip(sets[k], r.label, strict=True)
                ),
                f"{k} MLP alignment",
            )
        else:
            graphs = sets[k]
            require(
                np.array_equal(graphs.indices, ids)
                and graphs.normalized.shape == (len(ids), width)
                and [rec[0] for rec in graphs.base_dataset.records] == r.uid.tolist(),
                f"{k} graph alignment",
            )
    return root, sets, scalers, meta, rows


def check_raw(root, relative):
    digest = old.jread(root / "manifest.json")["files"][relative]
    require(old.sha(root / relative) == digest, f"modified raw data: {relative}")


def subset_positions(train, size, seed):
    """Interleave seeded group permutations at proportional ranks, nested across sizes."""
    rng = np.random.default_rng(seed)
    selected = []
    for t in CLASSES:
        block = train[train.topology == t]
        require(0 < size <= len(block), f"invalid subset size for {t}")
        ranks = []
        for _, g in block.groupby("sampling_group", sort=True):
            order = rng.permutation(g.index)
            ranks.extend(zip((np.arange(len(g)) + rng.random()) / len(g), order, strict=True))
        selected.extend(i for _, i in sorted(ranks)[:size])
    return np.sort(selected)


def curve_inputs(kind, cfg, root, sets, rows, size, seed, scalers=None):
    """Use raw physical values. Only the nested training selection contributes to fit."""
    pos = subset_positions(rows["train"], size, seed)
    frames = dict(rows, train=rows["train"].iloc[pos].reset_index(drop=True))
    for t in CLASSES:
        check_raw(root, f"{t}/ac_response.npz")
    physical, _ = features(root, index_for(root), cfg[kind])
    if scalers is None:
        scalers = fit_performance_scaler(physical, frames["train"].global_row.to_numpy())
    require(all(s.n_samples_seen_ == len(pos) for s in scalers), "curve fit size mismatch")
    adapted = {}
    for k, frame in frames.items():
        ids = frame.global_row.to_numpy()
        normalized = torch.tensor(scale(physical[ids], scalers), dtype=torch.float32)
        require(torch.isfinite(normalized).all(), "nonfinite curve values")
        if kind == "mlp":
            adapted[k] = list(zip(normalized, frame.label.tolist(), strict=True))
        else:
            base = sets[k].base_dataset
            if k == "train":
                base = Subset(base, pos.tolist())
            adapted[k] = CircuitGraphWithNormalizedY(base, ids, scalers, normalized)
    return adapted, scalers, frames
