"""Full acceptance checks. Includes no optimizer steps. Run without Python -O."""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.loader import DataLoader

from data_modules.circuit_dataset import regenerate_edge_features
from models.circuit_gnn import CircuitGNN
from models.mlp_classifier import MLPClassifier
from prepare_dataset import CLASSES, DATA, ROOT, SOURCE, dump, old
from preprocess import (
    SPLITS,
    features,
    index_for,
    load_bundle,
    response_matrix,
    split_rows,
)
from utils.data_utils import fit_performance_scaler, masked_mse_loss, scale
from utils.encoders import element_to_idx

if not __debug__:
    raise RuntimeError("Assertions required")


def check_raw(root, source, index, summary):
    info = old.jread(root / "manifest.json")
    assert all(old.sha(root / p) == h for p, h in info["files"].items())
    assert not index.duplicated(["topology", "stage", "sample_id"]).any()
    assert index.numeric_op_pass.notna().all()
    assert index.response_exact_key.notna().all()
    summary["exact_response_excess"] = int(index.response_exact_key.duplicated().sum())
    for t, label in CLASSES.items():
        folder = root / t
        spec = old.jread(folder / "design.json")
        names = spec["order"]
        frame = old.read_csv(folder / "dataset.csv")
        circ = old.read_csv(folder / "op_data.csv")
        mos = old.read_csv(folder / "mos_op.csv")
        ix = index[index.topology == t]
        assert (
            ix.label.eq(label).all() and ix.uid.tolist() == frame.uid.tolist() == circ.uid.tolist()
        )
        assert ix.merged_row.tolist() == list(range(len(frame)))
        assert set(mos.uid) == set(frame.uid)
        for df in [circ, mos]:
            for k in df:
                if k in (
                    "region_label",
                    "uid",
                    "sample_id",
                    "device_name",
                    "mos_type",
                    "role",
                    "op_path",
                ):
                    continue
                if k == "i_ibiass2_a" and t == "CTLE-Path":
                    assert df[k].eq("").all()
                    continue
                assert np.isfinite(df[k].to_numpy(float)).all(), (t, k)
        assert np.isfinite(frame[names].to_numpy(float)).all()
        assert frame.op_data_pass.eq("pass").all()
        blank = frame.post_peak_3db_frequency_hz.eq("")
        assert blank.equals(frame.post_peak_3db_status.eq("not_reached_by_100ghz"))
        assert list(frame.columns[: len(names)]) == names
        with np.load(folder / "ac_response.npz") as z:
            f = z["frequency"]
            assert np.allclose(f, np.logspace(5, 11, 1201), rtol=1e-8, atol=0)
            assert np.array_equal(z["sample_ids"], ix.uid)
            real, imag, mag, phase = [
                z[k] for k in ("H_real", "H_imag", "magnitude_db", "phase_deg")
            ]
        for a in (real, imag, mag, phase):
            assert a.shape == (len(frame), 1201) and np.isfinite(a).all()
        np.testing.assert_allclose(mag, 20 * np.log10(np.abs(real + 1j * imag)), atol=1e-12, rtol=0)
        np.testing.assert_allclose(phase, np.angle(real + 1j * imag, deg=True), atol=1e-12, rtol=0)
        for path, part in ix.groupby("source"):
            p = source / path
            rows, src = part.merged_row.to_numpy(), part.npz_row.to_numpy()
            with np.load(p) as z:
                assert np.array_equal(z["sample_ids"][src].astype(str), part.sample_id)
                for k, a in [("H_real", real), ("H_imag", imag)]:
                    assert np.array_equal(z[k][src], a[rows])
            grid = next(
                q / "frequency.npy"
                for q in (p.parent, p.parent.parent)
                if (q / "frequency.npy").exists()
            )
            assert np.array_equal(f, np.load(grid))
            assert (
                old.sha(
                    p.parent.parent / "template.scs"
                    if "_checkpoints" not in path
                    else p.parents[3] / "template.scs"
                )
                == spec["source_template_sha256"]
            )
            for tab, target in [
                ("parameters", frame),
                ("validation", frame),
                ("response_metrics", frame),
                ("circuit_op", circ),
                ("sampling_manifest", frame),
            ]:
                original = (
                    old.read_csv(p.parent / (tab + ".csv"))
                    .set_index("sample_id")
                    .loc[part.sample_id]
                )
                if tab == "sampling_manifest":
                    original = original[["sampling_group", "batch_id"]]
                for k in original.columns:
                    a, b = original[k], target[k].iloc[rows]
                    if k == "numeric_op_pass":
                        a, b = a.map(old.truth), b.map(old.truth)
                    assert np.array_equal(a, b), (t, path, k)
            raw_mos = old.read_csv(p.parent / "mos_op.csv")
            merged = mos[mos.uid.isin(part.uid)][raw_mos.columns]
            assert raw_mos.equals(merged.reset_index(drop=True))
        entry = summary["topologies"][t]
        entry.update(
            mos_rows=len(mos),
            censored_3db=int(blank.sum()),
            median_abs_phase_100k_deg=float(np.median(abs(phase[:, 0]))),
        )
        print("source verified", t, flush=True)


def check_modes(root):
    with np.load(root / "SD-CTLE/ac_response.npz") as z:
        sample = {k: z[k][:3] for k in ("magnitude_db", "phase_deg", "H_real", "H_imag")}
        sample["frequency"] = z["frequency"]
    for mode in ("magnitude", "raw", "relative", "unwrapped", "complex"):
        for n in (200, 400, 1201):
            values, meta = response_matrix(
                sample, dict(mode=mode, points=n, min_hz=1e5, max_hz=1e11)
            )
            assert values.shape == (3, n * (1 if mode == "magnitude" else 2))
            assert len(set(meta["indices"])) == n
            if mode == "relative":
                assert (values[:, n] == 0).all()
            if mode == "complex":
                assert np.array_equal(values[:, n:], sample["H_imag"][:, meta["indices"]])
        _, meta = response_matrix(sample, dict(mode=mode, points=None, min_hz=5e9, max_hz=60e9))
        assert min(meta["frequency_hz"]) >= 5e9 and max(meta["frequency_hz"]) <= 60e9
    probe = np.array([[0.0, 4.0], [2.0, 0.0], [999.0, 999.0]])
    scalers = fit_performance_scaler(probe, [0, 1])
    assert np.array_equal(scale(probe, scalers)[0], [-1.0, 1.0])
    assert masked_mse_loss(torch.ones(1), torch.zeros(1), torch.ones(1)) == 1


def check_splits(root, index, config, summary):
    readable = pd.read_csv(root / "splits.csv")
    assert index.uid.equals(readable.uid)
    assert readable.groupby("duplicate_group").split.nunique().max() == 1
    with np.load(root / "data_splits.npz") as z:
        parts = split_rows(index, config["seed"], "reserved" in z)
        for k, ids in parts.items():
            assert np.array_equal(ids, z[k])
            assert np.array_equal(readable.iloc[ids].position, np.arange(len(ids)))
            assert readable.iloc[ids].split.eq(k).all()
    assert np.array_equal(np.sort(np.concatenate(list(parts.values()))), index.index)
    dup = pd.concat([index, index.iloc[:3]], ignore_index=True)
    dup.loc[len(index) :, "stage"] = "4B"
    for ids in split_rows(dup, 42).values():
        assert np.array_equal(np.isin(np.arange(3), ids), np.isin(len(index) + np.arange(3), ids))
    strata = index.groupby(["topology", "stage", "sampling_group", "numeric_op_pass"]).size()
    summary.update(
        strata=len(strata),
        small_strata=int((strata < 10).sum()),
        split_sizes={k: len(v) for k, v in parts.items()},
    )
    for t in CLASSES:
        summary["topologies"][t]["split"] = (
            readable[readable.topology == t].split.value_counts().to_dict()
        )
    return parts


def check_model(root, kind, index, config, parts, summary):
    sets, scalers, meta = load_bundle(kind, root, config)
    values, axis = features(root, index, config[kind])
    assert all(meta[k] == v for k, v in axis.items())
    train = values[parts["train"]]
    assert all(s.n_samples_seen_ == len(train) for s in scalers)
    np.testing.assert_allclose([s.mean_[0] for s in scalers], train.mean(0), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose([s.var_[0] for s in scalers], train.var(0), rtol=1e-10, atol=1e-12)
    norm = scale(values, scalers).astype(np.float32)
    width = meta["dimension"]
    if kind == "gnn":
        templates, vocab = [
            yaml.safe_load((root / f).read_text())
            for f in ("param_templates.yaml", "str_params_templates.yaml")
        ]
        params, graphs = {}, {}
        for t in CLASSES:
            names = summary["topologies"][t]["order"]
            params[t] = old.read_csv(root / t / "dataset.csv")[names].to_numpy(dtype=np.float32)
            g = graphs[t] = old.jread(root / t / "graph.json")
            attrs = list(g["edge_attr_dict"].values())
            summary["topologies"][t].update(
                nodes=len(g["x"]),
                edges=len(attrs),
                types=dict(Counter(a["component"] for a in attrs)),
            )
        model = CircuitGNN(256, width, templates, vocab).eval()
    else:
        model = MLPClassifier(width, 256, len(CLASSES)).eval()
    max_error = 0.0
    records = list(index.itertuples(index=False))
    for split in SPLITS:
        dataset, ids = sets[split], parts[split]
        assert len(dataset) == len(ids)
        if kind == "mlp":
            batch, labels = next(iter(DataLoader(dataset, batch_size=32)))
            assert labels.dtype == torch.long and labels.shape == (32,)
            vectors = torch.stack([x for x, y in dataset]).numpy()
            assert np.array_equal([y for x, y in dataset], index.label.to_numpy()[ids])
            shape = (32, 4)
        else:
            assert np.array_equal(dataset.indices, ids)
            vectors = np.empty((len(ids), width), dtype=np.float32)
            examples = {}
            for i, j in enumerate(ids):
                row, d = records[j], dataset[i]
                t = row.topology
                g = graphs[t]
                assert (
                    d.sample_id == row.uid
                    and d.global_row == j
                    and d.circuit_type_code == row.label
                )
                assert (
                    d.circuit_type == t and d.numeric_op_pass == row.numeric_op_pass and d.ac_valid
                )
                assert d.x.shape == (len(g["x"]), 1) and d.edge_index.tolist() == g["edge_index"]
                assert np.array_equal(d.x_params.numpy(), params[t][row.merged_row])
                assert d.param_names == summary["topologies"][t]["order"]
                assert (
                    d.y_performance.shape
                    == d.performance_mask.shape
                    == d.y_normalized.shape
                    == (1, width)
                )
                assert d.performance_mask.eq(1).all() and np.array_equal(
                    d.y_performance.numpy()[0], values[j].astype(np.float32)
                )
                vectors[i] = d.y_normalized.numpy()[0]
                symbols = dict(zip(d.param_names, params[t][row.merged_row], strict=True))
                for e, a in zip(d.edge_features, g["edge_attr_dict"].values(), strict=True):
                    assert e["type"] == a["component"] and e["type"] in element_to_idx
                    keys = templates[e["type"].split("_")[0]]
                    expected = [
                        symbols[a["parametric_attrs"][k]]
                        if k in a["parametric_attrs"]
                        else a["numeric_attrs"][k]
                        for k in keys
                    ]
                    assert np.array_equal(e["params"].numpy(), np.array(expected, dtype=np.float32))
                examples.setdefault(t, d)
            assert len(examples) == 4
            batch = next(iter(DataLoader(list(examples.values()), batch_size=4)))
            shape = (4, width)
            if split == "test":
                for t, d in examples.items():
                    x = d.x_params.clone().requires_grad_()
                    regenerate_edge_features(d, x, param_templates=templates)
                    (grad,) = torch.autograd.grad(
                        sum(e["params"].sum() for e in d.edge_features), x
                    )
                    counts = [
                        sum(3 if b.startswith("M") else 1 for b in graphs[t]["bindings"][k])
                        for k in d.param_names
                    ]
                    assert grad.tolist() == counts and min(counts) > 0
        with torch.no_grad():
            pred = model(batch)
            assert tuple(pred.shape) == shape and torch.isfinite(pred).all()
        assert np.array_equal(norm[ids], vectors) and np.isfinite(vectors).all()
        recovered = scale(vectors, scalers, inverse=True)
        np.testing.assert_allclose(recovered, values[ids], atol=2e-5, rtol=2e-6)
        max_error = max(max_error, float(abs(recovered - values[ids]).max()))
        print(kind, split, len(ids), shape, flush=True)
    summary[kind] = dict(
        mode=config[kind]["mode"],
        dimension=width,
        points=meta["points"],
        forward=list(shape),
        fit_rows=len(train),
        max_abs_inverse_error=max_error,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--models-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    root = args.dataset_root
    config = yaml.safe_load(args.config.read_text())
    summary = old.jread(root / "manifest.json")
    summary.pop("files")
    index = index_for(root)
    if not args.models_only:
        check_raw(root, args.source_root, index, summary)
    check_modes(root)
    parts = check_splits(root, index, config, summary)
    for kind in ("mlp", "gnn"):
        check_model(root, kind, index, config, parts, summary)
    summary["validation"] = dict(
        source_rows_verified=0 if args.models_only else len(index),
        seed=config["seed"],
        split_definition="80/10/10, test = development",
        numeric_op_pass=int(index.numeric_op_pass.sum()),
        numeric_op_fail_retained=int((~index.numeric_op_pass).sum()),
        mlp_sample_label="int, batched as int64 [B]",
        scaler="StandardScaler per column on train only, including zeros",
        tested=[
            "split replay and duplicate guard",
            "all representation modes",
            "zero values",
            "all MLP and PyG items",
            "scaler statistics and inverse",
            "mixed PyG batches",
            "shared parameter gradients",
            "CPU forwards",
        ],
        not_tested=["training", "inverse optimization", "PDK sign-off", "Stage 4C", "Linux"],
        warnings=[
            "Step 1 IND 4A peak tie, see peak_review",
            "Path absolute phase offset",
            "RC group-specific bounds",
            "censored 3 dB and optional OP fields",
        ],
        reports=["dataset_preparation_report.md", "falcon_adaptation.md", "missing_inputs.md"],
    )
    summary["artifacts"] = sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    )
    summary["status"] = dict(
        raw="NOT_TESTED" if args.models_only else "PASS_WITH_WARNINGS",
        splits="PASS",
        mlp_data="PASS",
        mlp_interface="PASS",
        gnn_graph="PASS",
        gnn_data="PASS",
        gnn_interface="PASS",
        inverse_dependencies="PASS_WITH_WARNINGS",
    )
    if not args.models_only and root.resolve() == DATA:
        dump(ROOT / "reports/dataset_preparation_summary.json", summary)
    print("PASS", summary["mlp"], summary["gnn"])
