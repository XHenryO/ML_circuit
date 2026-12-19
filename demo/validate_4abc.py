"""Full Stage 4ABC acceptance and in-memory model interface checks."""

import argparse
import os
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data_modules.circuit_dataset import regenerate_edge_features
from evaluation.metrics import circuit_metrics
from prepare_4abc import (
    OP_COUNTS,
    TARGET,
    VERSION,
    configs,
    inherited_parts,
    release_metadata,
)
from prepare_dataset import AC_KEYS, CLASSES, DATA, ROOT, SOURCE, dump, old, require
from preprocess import SPLITS, features, index_for, load_bundle
from tests.validate import check_model, check_modes, check_raw
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from train.baseline import make_model, provenance
from train.inputs import read_data
from utils.data_utils import masked_mse_loss

REPORT = ROOT / "reports" / "stage4abc_dataset_preparation"


def expect_rejection(action, message):
    try:
        action()
    except ValueError as error:
        require(message in str(error), str(error))
        return str(error)
    raise AssertionError(f"Expected rejection: {message}")


def check_mixed_scaler(root, kind, cfg, meta):
    scaler = f"performance_scaler_{kind}.pkl"
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        probe = Path(tmp)
        for name in (
            "manifest.json",
            "sample_index.csv",
            "data_splits.npz",
            f"{kind}_config.json",
            *meta["files"],
        ):
            dst = probe / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            # A hard link shares the existing contents without copying large tensors.
            os.link((DATA if name == scaler else root) / name, dst)
        return expect_rejection(lambda: load_bundle(kind, probe, cfg), "bundle mismatch")


def check_legacy_checkpoint(kind, root, cfg, meta, scalers, rows):
    runs = ROOT / cfg["results_root"] / kind / cfg["experiment"]
    checkpoint = min(runs.glob("run_*/best.pt"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["identity"] == provenance(kind, cfg, meta, root, rows, scalers, None)
    assert old.sha(checkpoint.with_name("samples.csv")) == state["samples_file_sha"]
    assert old.sha(checkpoint.with_name("scaler.pkl")) == state["scaler_file_sha"]
    return checkpoint.relative_to(ROOT).as_posix()


def validate_raw(root, source, index, summary):
    require(
        summary["version"] == VERSION
        and len(index) == 38000
        and index.topology.value_counts().to_dict() == dict.fromkeys(CLASSES, 9500)
        and index.groupby("topology").numeric_op_pass.sum().to_dict() == OP_COUNTS,
        "Unexpected integrated data counts",
    )
    metadata = release_metadata(source)
    for entry in summary["blocks"]:
        if "/stage4c/" in entry["path"]:
            data = source / entry["path"]
            require(
                data.name == "data" and data.parent.name == "stage4c",
                f"Unexpected Stage 4C source: {data}",
            )
            release = old.jread(data.parent / "summary.json")
            require(
                old.sha(data.parent / "summary.json") == entry["publication_sha256"]
                and release["split"] == "development"
                and release["ac_valid_count"] == 4500
                and {k: v for k, v in entry["data_sha256"].items() if k != "mos_op.csv"}
                == metadata[1][entry["path"]]["sha256"]
                and all(old.sha(data / name) == sha for name, sha in entry["data_sha256"].items())
                and all(
                    old.sha(data.parent / name) == sha
                    for name, sha in entry["metadata_sha256"].items()
                ),
                f"Stage 4C publication changed: {data}",
            )
    check_raw(root, source, index, summary)
    history = index_for(DATA).set_index("uid")
    retained = index.loc[index.stage.ne("4C")].set_index("uid")
    require(set(history.index) == set(retained.index), "Historical UID set changed")
    columns = history.columns.difference(["global_row", "merged_row"])
    pd.testing.assert_frame_equal(history[columns], retained.loc[history.index, columns])
    coverage = []
    for t in CLASSES:
        orig = old.read_csv(DATA / t / "dataset.csv").set_index("uid")
        now = old.read_csv(root / t / "dataset.csv").set_index("uid")
        keep = orig.columns.difference(["global_row", "merged_row"])
        pd.testing.assert_frame_equal(orig[keep], now.loc[orig.index, keep], check_names=False)
        with np.load(DATA / t / "ac_response.npz") as a, np.load(root / t / "ac_response.npz") as b:
            assert np.array_equal(a["sample_ids"], b["sample_ids"][: len(orig)])
            assert np.array_equal(a["frequency"], b["frequency"])
            assert all(np.array_equal(a[k], b[k][: len(orig)]) for k in AC_KEYS)
            metrics = circuit_metrics(b["frequency"], b["magnitude_db"])
        f, p = metrics.peak_frequency_ghz, metrics.peaking_db
        interior = metrics.peak_location.eq("interior")
        coverage.append(
            pd.DataFrame(
                {
                    "uid": now.index,
                    "core_3_10": interior & f.ge(10) & f.lt(40) & p.ge(3) & p.lt(10),
                    "high_40_60_ge3": interior & f.ge(40) & f.lt(60) & p.ge(3),
                    "main_ge3": interior & f.ge(5) & f.lt(60) & p.ge(3),
                }
            )
        )
    return pd.concat(coverage, ignore_index=True)


def validate_splits(root, index, coverage, out):
    parts = inherited_parts(index)
    readable = pd.read_csv(root / "splits.csv")
    pd.testing.assert_frame_equal(index, readable[index.columns])
    require(
        readable.groupby("duplicate_group").split.nunique().max() == 1,
        "A duplicate design crossed splits",
    )
    require(
        sorted(np.concatenate(list(parts.values())).tolist()) == index.index.tolist(),
        "Split partition",
    )
    with np.load(root / "data_splits.npz") as z:
        require(
            set(z.files) == {*SPLITS, "manifest_sha", "seed"}
            and z["seed"].item() == 42
            and z["manifest_sha"].item() == old.sha(root / "manifest.json"),
            "Split metadata",
        )
        for k, rows in parts.items():
            assert np.array_equal(z[k], rows)
            assert readable.iloc[rows].split.eq(k).all()
            assert np.array_equal(readable.iloc[rows].position, np.arange(len(rows)))
            assert readable.iloc[rows].topology.value_counts().to_dict() == dict.fromkeys(
                CLASSES, {"train": 7600, "val": 950, "test": 950}[k]
            )
    historical = pd.read_csv(DATA / "splits.csv").set_index("uid")
    assert readable.set_index("uid").loc[historical.index, "split"].equals(historical.split)
    readable.groupby(["topology", "stage", "split"]).size().rename("n").to_csv(
        out / "split_validation.csv"
    )
    dist = readable.merge(coverage, on="uid", validate="1:1")
    keys = ["topology", "stage", "sampling_group", "split"]
    strata = dist.groupby(keys)
    aggregate = strata[["numeric_op_pass", "core_3_10", "main_ge3", "high_40_60_ge3"]].sum()
    aggregate.insert(0, "n", strata.size())
    for key in ("core_3_10", "main_ge3", "high_40_60_ge3"):
        aggregate[f"op_{key}"] = (
            dist.assign(hit=dist[key] & dist.numeric_op_pass).groupby(keys).hit.sum()
        )
    aggregate.to_csv(out / "split_distribution.csv")
    targets = ["numeric_op_pass", "core_3_10", "main_ge3", "high_40_60_ge3"]
    rates = dist.loc[dist.stage.eq("4C")].groupby(["topology", "split"])[targets].mean()
    rates.to_csv(out / "stage4c_target_rates.csv")
    return parts


def interfaces(kind, root, cfg, sets):
    model = make_model(kind, root, cfg, torch.device("cpu")).eval()
    if kind == "mlp":
        batches = {"mixed": list(sets["train"][:32])}
    else:
        by_top = {t: [] for t in CLASSES}
        dataset = sets["test"]
        for n, rec in enumerate(dataset.base_dataset.records):
            if len(by_top[rec[1]]) < 2:
                by_top[rec[1]].append(dataset[n])
            if all(len(v) == 2 for v in by_top.values()):
                break
        batches = {**by_top, "mixed": [x for entries in by_top.values() for x in entries]}
    output = {}
    for name, items in batches.items():
        model.zero_grad(set_to_none=True)
        batch = next(iter(DataLoader(items, batch_size=len(items))))
        if kind == "mlp":
            x, label = batch
            pred = model(x)
            loss = F.cross_entropy(pred, label)
            assert tuple(pred.shape) == (len(items), 4)
        else:
            pred = model(batch)
            loss = masked_mse_loss(pred, batch.y_normalized, batch.performance_mask)
            assert tuple(pred.shape) == (len(items), 200)
        assert torch.isfinite(pred).all() and torch.isfinite(loss)
        loss.backward()
        unused = [name for name, p in model.named_parameters() if p.grad is None]
        expected = []
        # The first Linear in each GNN pair is declared but not used in forward.
        if kind == "gnn":
            expected = [
                f"gnn_layers.{i}.0.{p}"
                for i in range(cfg["model"]["num_layers"])
                for p in ("weight", "bias")
            ]
            used_types = {
                edge["type"].split("_")[0] for item in items for edge in item.edge_features
            }
            expected.extend(
                name
                for name, _ in model.named_parameters()
                if name.startswith("edge_encoder.param_mlps.")
                and name.split(".")[2] not in used_types
            )
        assert set(unused) == set(expected), (kind, name, unused, expected)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        output[name] = {
            "shape": list(pred.shape),
            "loss": float(loss.detach()),
            "unused_parameters": unused,
        }
    if kind == "gnn":
        templates = sets["test"].base_dataset.param_templates
        for t, items in by_top.items():
            x = items[0].x_params.clone().requires_grad_()
            regenerate_edge_features(items[0], x, param_templates=templates)
            batch = next(iter(DataLoader(items, batch_size=len(items))))
            pred = model(batch)
            (grad,) = torch.autograd.grad(pred.square().sum(), x)
            assert (
                grad.shape == x.shape
                and torch.isfinite(grad).all()
                and torch.count_nonzero(grad) == len(x)
            ), (t, grad)
            output[t]["independent_design_gradients"] = len(x)
    return output


def validate(root, source, out):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    summary = old.jread(root / "manifest.json")
    summary.pop("files")
    index = index_for(root)
    coverage = validate_raw(root, source, index, summary)
    parts = validate_splits(root, index, coverage, out)
    check_modes(root)
    interface, compat, scaler_rows = {}, {}, []
    for kind in ("mlp", "gnn"):
        cfg = configs(kind)
        original = configs(kind, abc=False)
        old_root, old_sets, old_scalers, old_meta, old_rows = read_data(
            kind, original, ROOT / "configs" / f"{kind}_01.yaml"
        )
        assert old_root == DATA and sum(map(len, old_sets.values())) == 20000
        del old_sets
        check_model(root, kind, index, cfg, parts, summary)
        sets, scalers, meta = load_bundle(kind, root, cfg)
        assert (
            meta["frequency_hz"] == old_meta["frequency_hz"]
            and meta["indices"] == old_meta["indices"]
        )
        compat[kind] = {
            "old_total": 20000,
            "abc_total": sum(map(len, sets.values())),
            "old_manifest_sha": old_meta["signature"]["manifest_sha"],
            "abc_manifest_sha": meta["signature"]["manifest_sha"],
            "legacy_checkpoint": check_legacy_checkpoint(
                kind, old_root, original, old_meta, old_scalers, old_rows
            ),
            "old_scaler_on_abc": check_mixed_scaler(root, kind, cfg, meta),
            "wrong_config_on_abc": expect_rejection(
                partial(load_bundle, kind, root, original), "rebuild"
            ),
            "abc_config_on_old": expect_rejection(partial(load_bundle, kind, DATA, cfg), "rebuild"),
        }
        values, _ = features(root, index, cfg[kind])
        train = values[parts["train"]]
        expected = train.std(axis=0)
        expected[expected == 0] = 1
        np.testing.assert_allclose([s.scale_[0] for s in scalers], expected, rtol=1e-10, atol=1e-12)
        new_scaler = f"performance_scaler_{kind}.pkl"
        require(old.sha(DATA / new_scaler) != meta["files"][new_scaler], "Old scaler reused")
        for i, s in enumerate(scalers):
            scaler_rows.append(
                {
                    "kind": kind,
                    "column": i,
                    "n": int(s.n_samples_seen_),
                    "mean": s.mean_[0],
                    "var": s.var_[0],
                    "scale": s.scale_[0],
                    "frequency_hz": meta["frequency_hz"][i],
                }
            )
        interface[kind] = interfaces(kind, root, cfg, sets)
    pd.DataFrame(scaler_rows).to_csv(out / "scaler_validation.csv", index=False)
    pd.DataFrame([dict(topology=t, **stats) for t, stats in summary["topologies"].items()]).to_csv(
        out / "data_integrity.csv", index=False
    )
    dump(out / "model_interface_validation.json", interface)
    dump(out / "compatibility_validation.json", compat)
    summary.update(
        status="PASS_WITH_WARNINGS",
        split_sizes={k: len(v) for k, v in parts.items()},
        historical_split_retained=20000,
        numeric_op_pass=int(index.numeric_op_pass.sum()),
        numeric_op_fail_retained=int((~index.numeric_op_pass).sum()),
        split_sha256=old.sha(root / "data_splits.npz"),
        manifest_sha256=old.sha(root / "manifest.json"),
        warnings=[
            "Inherited historical peak tie",
            "Optional or censored circuit metrics remain blank",
        ],
    )
    dump(out / "summary.json", summary)
    print("PASS_WITH_WARNINGS", summary["split_sizes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=TARGET)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    args = parser.parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    validate(args.dataset_root, args.source_root, args.report_dir)
