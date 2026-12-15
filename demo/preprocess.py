"""FALCON generate_splits, save_mlp_data and save_gnn_data for CTLE."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from prepare_dataset import CLASSES, DATA, ROOT, dump, old, require
from utils.data_utils import (
    CircuitGraphWithNormalizedY,
    PerformanceToClassWithPerMetricScaler,
    fit_performance_scaler,
    scale,
)

SPLITS = ("train", "val", "test")
MODES = {
    "magnitude": ["magnitude_db"],
    "raw": ["magnitude_db", "phase_deg"],
    "unwrapped": ["magnitude_db", "unwrapped_deg"],
    "relative": ["magnitude_db", "relative_deg"],
    "complex": ["H_real", "H_imag"],
}


def index_for(root):
    info = old.jread(root / "manifest.json")
    require(
        info["classes"] == CLASSES
        and old.sha(root / "sample_index.csv") == info["files"]["sample_index.csv"],
        "manifest/index mismatch",
    )
    index = pd.read_csv(root / "sample_index.csv")
    require(
        index.uid.is_unique and index.ac_valid.all() and index.global_row.eq(index.index).all(),
        "invalid row identity",
    )
    return index


def split_rows(index, seed, reserve_4c=False):
    """Round cumulative quotas for small strata. Keep equal design vectors together."""
    rng = np.random.default_rng(seed)
    result = np.full(len(index), "", dtype="<U8")
    if reserve_4c:
        held = index.stage.eq("4C")
        require(
            held.any()
            and not index.loc[held, "duplicate_group"]
            .isin(index.loc[~held, "duplicate_group"])
            .any(),
            "missing 4C or cross-stage duplicates",
        )
        result[held] = "reserved"
    pool = index[result == ""]
    # Assign non-singletons atomically using the stratum of their first row.
    groups = pool.groupby("duplicate_group", sort=False).indices
    heads = pool.drop_duplicates("duplicate_group")
    for _, block in heads.groupby(["topology", "stage"], sort=True):
        total = val = test = 0
        for _, strata in block.groupby(["sampling_group", "numeric_op_pass"], sort=True):
            keys = rng.permutation(strata.duplicate_group)
            total += sum(len(groups[key]) for key in keys)
            for key in keys:
                rows = pool.index.to_numpy()[groups[key]]
                if val < round(total * 0.1):
                    result[rows] = "val"
                    val += len(rows)
                elif val + test < round(total * 0.2):
                    result[rows] = "test"
                    test += len(rows)
                else:
                    result[rows] = "train"
    require((result != "").all(), "unassigned samples")
    return {
        k: rng.permutation(np.flatnonzero(result == k))
        for k in (*SPLITS, "reserved")
        if (result == k).any()
    }


def generate_splits(root, seed=42, reserve_4c=False):
    index = index_for(root)
    parts = split_rows(index, seed, reserve_4c)
    require(set(SPLITS) <= parts.keys(), "empty split")
    arrays = dict(**parts, seed=seed, manifest_sha=old.sha(root / "manifest.json"))
    target = root / "data_splits.npz"
    if target.exists():
        with np.load(target) as z:
            require(
                set(z.files) == arrays.keys()
                and all(np.array_equal(z[k], v) for k, v in arrays.items()),
                "split differs. Use a fresh dataset root for a different split.",
            )
    else:
        np.savez(target, **arrays)
    for k, ids in parts.items():
        index.loc[ids, "split"] = k
        index.loc[ids, "position"] = np.arange(len(ids))
    index["position"] = index.position.astype(int)
    index.to_csv(root / "splits.csv", index=False, lineterminator="\n")
    print(pd.crosstab(index.topology, index.split))


def response_matrix(z, cfg):
    f = z["frequency"]
    keep = np.flatnonzero((f >= cfg["min_hz"]) & (f <= cfg["max_hz"]))
    n = len(keep) if cfg["points"] is None else cfg["points"]
    require(isinstance(n, int) and 1 <= n <= len(keep), "invalid number of frequency points")
    ii = keep[np.rint(np.linspace(0, len(keep) - 1, n)).astype(int)]
    mode = cfg["mode"]
    cols = MODES[mode]
    if mode == "complex":
        data = [z[k][:, ii] for k in cols]
    else:
        data = [z["magnitude_db"][:, ii]]
        if mode != "magnitude":
            phase = z["phase_deg"]
            if mode != "raw":
                phase = np.unwrap(phase, period=360, axis=1)
            if mode == "relative":
                phase -= phase[:, :1].copy()
            data.append(phase[:, ii])
    return np.concatenate(data, axis=1), dict(
        indices=ii.tolist(),
        frequency_hz=f[ii].tolist(),
        order=cols,
        reference_hz=float(f[0]) if mode == "relative" else None,
        points=n,
        dimension=n * len(cols),
    )


def features(root, index, cfg):
    matrices, axis = [], None
    for t in CLASSES:
        with np.load(root / t / "ac_response.npz") as z:
            block = index[index.topology == t]
            require(np.array_equal(block.uid, z["sample_ids"]), f"{t} sample alignment")
            require(block.global_row.iloc[0] == sum(len(m) for m in matrices), "topology order")
            values, meta = response_matrix(z, cfg)
            require(axis is None or axis == meta, "frequency mismatch")
            require(np.isfinite(values).all(), "nonfinite AC")
            matrices.append(values)
            axis = meta
    return np.concatenate(matrices), axis


def save_mlp_data(out, index, parts, normalized):
    samples = {
        k: PerformanceToClassWithPerMetricScaler(
            normalized, index.label.to_numpy(), parts[k]
        ).samples
        for k in SPLITS
    }
    torch.save(samples, out / "performance_class_data.pt")


def save_gnn_data(root, out, index, parts, raw, normalized, scalers):
    from data_modules.circuit_dataset import CircuitGraphDataset
    from data_modules.netlist2graph import process_all_netlists

    graphs, templates = process_all_netlists(root, out)
    params = {}
    for t in CLASSES:
        frame = old.read_csv(root / t / "dataset.csv")
        names = old.jread(root / t / "design.json")["order"]
        require(np.array_equal(frame.uid, index[index.topology == t].uid), t)
        params[t] = (names, torch.tensor(frame[names].to_numpy(float), dtype=torch.float32))
    sets = {}
    for k in SPLITS:
        ids = parts[k]
        base = CircuitGraphDataset(
            graphs,
            templates,
            params,
            index.iloc[ids],
            torch.tensor(raw[ids], dtype=torch.float32),
            test=k == "test",
        )
        sets[k] = CircuitGraphWithNormalizedY(base, ids, scalers, normalized[ids])
    torch.save({"test": sets.pop("test")}, out / "gnn_test_data.pt")
    torch.save(sets, out / "gnn_data.pt")


def fingerprint(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def build(root, kind, config, replace=False):
    index = index_for(root)
    raw = old.jread(root / "manifest.json")
    cfg = config[kind]
    require(cfg["mode"] in MODES and not (kind == "mlp" and cfg["mode"] == "complex"), cfg)
    for filename, digest in raw["files"].items():
        if kind == "gnn" or filename.endswith(".npz"):
            require(old.sha(root / filename) == digest, f"raw file changed: {filename}")
    with np.load(root / "data_splits.npz") as z:
        require(
            z["manifest_sha"].item() == old.sha(root / "manifest.json")
            and z["seed"] == config["seed"],
            "split version or seed mismatch",
        )
        parts = {k: z[k] for k in SPLITS}
        expected = split_rows(index, config["seed"], "reserved" in z)
        require(all(np.array_equal(z[k], v) for k, v in expected.items()), "invalid saved split")
    signature = dict(
        config=cfg,
        seed=config["seed"],
        split_sha=old.sha(root / "data_splits.npz"),
        manifest_sha=old.sha(root / "manifest.json"),
        kind=kind,
        schema=1,
    )
    sidecar = root / f"{kind}_config.json"
    previous = old.jread(sidecar) if sidecar.exists() else {}
    if previous:
        require(
            replace or previous["signature"] == signature,
            f"{kind} configuration changed. Pass --replace to regenerate this model bundle.",
        )
        require(
            all(old.sha(root / k) == v for k, v in previous["files"].items()),
            "modified outputs, refusing to overwrite",
        )
    values, axis = features(root, index, cfg)
    scalers = fit_performance_scaler(values, parts["train"])
    normalized = torch.tensor(scale(values, scalers), dtype=torch.float32)
    require(torch.isfinite(normalized).all(), "nonfinite normalized values")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp)
        joblib.dump(scalers, out / f"performance_scaler_{kind}.pkl")
        if kind == "mlp":
            save_mlp_data(out, index, parts, normalized)
        else:
            save_gnn_data(root, out, index, parts, values, normalized, scalers)
        files = {p.relative_to(out).as_posix(): old.sha(p) for p in out.rglob("*") if p.is_file()}
        for name in files:
            require(
                not (root / name).exists() or name in previous.get("files", {}),
                f"untracked output already exists: {name}",
            )
        metadata = dict(
            signature=signature,
            files=files,
            classes=CLASSES,
            scaler="StandardScaler per column, train only, including zeros",
            **axis,
        )
        dump(out / sidecar.name, dict(**metadata, checksum=fingerprint(metadata)))
        for name in files:
            (out / name).replace(root / name)
        (out / sidecar.name).replace(sidecar)
    print(kind, tuple(normalized.shape), "fit rows", len(parts["train"]))


def load_bundle(kind, root=DATA, config=None):
    """Load trusted local artifacts only. Refuse stale or mixed model files."""
    meta = old.jread(root / f"{kind}_config.json")
    checksum = meta.pop("checksum")
    require(fingerprint(meta) == checksum, "metadata checksum mismatch")
    sig = meta["signature"]
    if config is None:
        config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf8"))
    require(
        config[kind] == sig["config"] and config["seed"] == sig["seed"], "rebuild for this config"
    )
    index_for(root)
    require(
        sig["kind"] == kind
        and sig["split_sha"] == old.sha(root / "data_splits.npz")
        and sig["manifest_sha"] == old.sha(root / "manifest.json")
        and all(old.sha(root / name) == v for name, v in meta["files"].items()),
        "bundle mismatch",
    )
    if kind == "mlp":
        sets = torch.load(root / "performance_class_data.pt", weights_only=True)
    else:
        sets = torch.load(root / "gnn_data.pt", weights_only=False)
        sets.update(torch.load(root / "gnn_test_data.pt", weights_only=False))
    return sets, joblib.load(root / f"performance_scaler_{kind}.pkl"), meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["splits", "mlp", "gnn", "all"])
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--reserve-4c", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    if args.step in ("splits", "all"):
        generate_splits(args.dataset_root, cfg["seed"], args.reserve_4c)
    for kind in ("mlp", "gnn"):
        if args.step in (kind, "all"):
            build(args.dataset_root, kind, cfg, args.replace)
