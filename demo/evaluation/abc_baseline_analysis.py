"""Compare the frozen Stage 4ABC runs using their saved evaluation artifacts."""

import argparse
import json
import math
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import joblib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from evaluation.metrics import BANDS, NAMES, circuit_metrics, summary_stats
from prepare_dataset import ROOT, old, require
from preprocess import fingerprint
from train.baseline import yaml_read


HISTORY = {
    "mlp": ROOT / "results/mlp/MLP-01/run_20261215T032552Z_9258b344",
    "gnn": ROOT / "results/gnn/GNN-01/run_20261215T032617Z_ab72488b",
}
OUT = ROOT / "reports/stage4abc_baseline_analysis"
INVERSE = ROOT.parent / "Inverse-main/reports"
PATH_FLAGS = INVERSE / "stage4c_analysis/CTLE-Path/tables/historical_validation_errors.csv"
SPLITS = {"val": "validation", "test": "development_test"}
EXTRA_BANDS = {
    "0.0001-0.1": (0.0001, 0.1), "0.1-5": (0.1, 5), "5-10": (5, 10),
    "40-60": (40, 60), "60-100": (60, 100),
}
BAND_LIMITS = {**BANDS, **EXTRA_BANDS}
GROUPS = ["topology", "stage", "sampling_group", "numeric_op_pass", "core_target", "extended_target"]
GAIN_POINTS = [10, 25, 40, 50]


def relative(path):
    return Path(os.path.relpath(path.resolve(), ROOT)).as_posix()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read_run(kind, path, abc):
    suffix = "abc_01" if abc else "01"
    expected = yaml_read(ROOT / f"configs/{kind}_{suffix}.yaml")
    config = yaml_read(path / "config.yaml")
    expected["training"]["device"] = "cuda" if abc else "auto"
    require(config == expected, f"Unexpected config for {path}")
    ident = old.jread(path / "identity.json")
    summary = old.jread(path / "summary.json")
    runtime = old.jread(path / "runtime.json")
    root = ROOT / config["dataset_root"]
    frozen = pd.read_csv(root / "splits.csv").set_index("uid", verify_integrity=True)
    samples = pd.read_csv(path / "samples.csv").set_index("uid", verify_integrity=True)
    pd.testing.assert_frame_equal(frozen.loc[samples.index], samples[frozen.columns])
    counts = {"train": 30400, "val": 3800, "test": 3800} if abc else {"train": 16000, "val": 2000, "test": 2000}
    require(samples.split.value_counts().to_dict() == counts, f"Unexpected split counts for {path}")
    for split, size in counts.items():
        uids = samples[samples.split.eq(split)].sort_values("run_position").index.tolist()
        require(len(uids) == size and fingerprint(uids) == ident["uid_sha"][split], "UID fingerprint mismatch")
    bundle = old.jread(root / f"{kind}_config.json")
    del bundle["checksum"]
    signature = bundle["signature"]
    require(ident["kind"] == kind and ident["curve"] is None and ident["data"] == bundle
            and ident["splits_csv"] == old.sha(root / "splits.csv")
            and signature["manifest_sha"] == old.sha(root / "manifest.json")
            and signature["split_sha"] == old.sha(root / "data_splits.npz"),
            f"Formal dataset or scaler identity mismatch for {path}")
    frozen_scaler = root / f"performance_scaler_{kind}.pkl"
    require(old.sha(frozen_scaler) == bundle["files"][frozen_scaler.name], "Frozen scaler file mismatch")
    for scaler_file in (frozen_scaler, path / "scaler.pkl"):
        scalers = joblib.load(scaler_file)
        stats = [[float(s.mean_[0]), float(s.var_[0]), float(s.scale_[0]), int(s.n_samples_seen_)] for s in scalers]
        require(fingerprint(stats) == ident["scaler_stats_sha"] and len(stats) == 200
                and all(s[-1] == counts["train"] for s in stats), "Frozen scaler statistics mismatch")
    checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=False)
    history = pd.read_csv(path / "training_history.csv")
    require(checkpoint["identity"] == ident and checkpoint["config"] == config
            and checkpoint["epoch"] == checkpoint["best_epoch"] == summary["best_epoch"]
            == int(history.loc[history.val_loss.idxmin(), "epoch"])
            and checkpoint["scaler_file_sha"] == old.sha(path / "scaler.pkl")
            and checkpoint["samples_file_sha"] == old.sha(path / "samples.csv"),
            f"Checkpoint provenance mismatch for {path}")
    require(summary["training_count"] == counts["train"] and (not abc or runtime["device"] == "cuda"),
            f"Unexpected runtime or summary for {path}")
    epochs = len(history)
    best = int(summary["best_epoch"])
    steps = math.ceil(counts["train"] / config["training"]["batch_size"])
    birth = (path / "identity.json").stat().st_mtime
    metadata = dict(
        model=config["experiment"], run=relative(path), device=runtime["device"], hardware=runtime["hardware"],
        kind=kind, seed=config["training"]["seed"], train_n=counts["train"], epochs=epochs, best_epoch=best,
        steps_per_epoch=steps, optimizer_updates=epochs * steps, updates_at_best=best * steps,
        estimated_training_seconds=round((path / "last.pt").stat().st_mtime - birth, 2),
        estimated_run_seconds=round((path / "summary.json").stat().st_mtime - birth, 2),
        run_created_utc=datetime.fromtimestamp(birth, UTC).isoformat(),
        best_val_loss=float(history.val_loss.min()), last_val_loss=float(history.val_loss.iloc[-1]),
        best_epoch_train_loss=float(history.train_loss.iloc[best - 1]), last_train_loss=float(history.train_loss.iloc[-1]),
        lr_start=float(history.lr.iloc[0]), lr_final=float(history.lr.iloc[-1]),
        lr_schedule=history.loc[history.lr.ne(history.lr.shift()), ["epoch", "lr"]].to_dict("records"),
        uid_sha=ident["uid_sha"], checkpoint_sha256=old.sha(path / "best.pt"),
        scaler_sha256=checkpoint["scaler_file_sha"], frozen_scaler_sha256=old.sha(frozen_scaler),
        manifest_sha256=signature["manifest_sha"],
        split_sha256=signature["split_sha"], splits_csv_sha256=ident["splits_csv"],
        source_sha256=ident["sources"], runtime=runtime, native_evaluation=summary,
    )
    return metadata, history, samples


def load_predictions(path, split, samples):
    frame = pd.read_csv(path / SPLITS[split] / "predictions.csv").set_index("uid", verify_integrity=True)
    expected = samples[samples.split.eq(split)].sort_values("run_position")
    fields = ["label", "topology", "stage", "sampling_group", "numeric_op_pass"]
    pd.testing.assert_frame_equal(frame[fields], expected[fields])
    return frame


def load_responses(path, split, uids):
    with np.load(path / SPLITS[split] / "responses.npz") as payload:
        require(np.array_equal(payload["uid"], uids), "Response UID order mismatch")
        hz, true, pred, full_hz, full_true = (
            payload[key] for key in ("frequency_hz", "true_db", "predicted_db", "full_hz", "full_true_db")
        )
        require(len(hz) == 200 and np.array_equal(hz, full_hz[payload["indices"]])
                and np.array_equal(true, full_true[:, payload["indices"]])
                and np.isfinite(pred).all(), "Response grid or truth mismatch")
    return hz, true, pred, full_hz, full_true


def mlp_scores(frame):
    true = frame.true_topology.to_numpy()
    top = frame[["rank_1", "rank_2", "rank_3"]].to_numpy() == true[:, None]
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, frame.rank_1, labels=NAMES, average=None, zero_division=0,
    )
    label = frame.label.to_numpy()
    present = np.bincount(label, minlength=len(NAMES)) > 0
    probabilities = frame[[f"p_{name}" for name in NAMES]].to_numpy()
    true_p = probabilities[np.arange(len(frame)), label]
    return dict(
        accuracy=top[:, 0].mean(), top_2=top[:, :2].any(1).mean(), top_3=top.any(1).mean(),
        macro_precision=precision[present].mean(), macro_recall=recall[present].mean(),
        macro_f1=f1[present].mean(), cross_entropy=-np.log(true_p).mean() if (true_p > 0).all() else np.nan,
        confidence_correct=probabilities.max(1)[top[:, 0]].mean() if top[:, 0].any() else np.nan,
        confidence_wrong=probabilities.max(1)[~top[:, 0]].mean() if (~top[:, 0]).any() else np.nan,
    )


def gnn_scores(delta):
    stats = summary_stats(delta)
    return {**stats, "median_abs_db": np.median(np.abs(delta)), **{
        f"sample_max_abs_p{q}_db": np.percentile(np.abs(delta).max(1), q) for q in (50, 90, 95, 99)
    }}


def circuit_columns(hz, values):
    metrics = circuit_metrics(hz, values)
    metrics["interior_peak_frequency_ghz"] = metrics.peak_frequency_ghz.where(metrics.peak_location.eq("interior"))
    for ghz in GAIN_POINTS:
        metrics[f"gain_{ghz}ghz_db"] = [
            np.interp(np.log10(ghz * 1e9), np.log10(hz), row, left=np.nan, right=np.nan) for row in values
        ]
    return metrics


CIRCUIT_FIELDS = ["lf_gain_db", "peak_gain_db", "peaking_db", "peak_frequency_ghz",
                  "interior_peak_frequency_ghz", "post_3db_ghz", *[f"gain_{ghz}ghz_db" for ghz in GAIN_POINTS]]


def physical_metrics(a, b):
    for key in CIRCUIT_FIELDS:
        err = b[key] - a[key]
        yield dict(metric=key, true_valid=a[key].count(), pred_valid=b[key].count(), both_valid=err.count(),
                   bias=err.mean(), mae=err.abs().mean(), rmse=np.sqrt(err.pow(2).mean()),
                   p95_absolute=err.abs().quantile(.95))


def paired_circuit_metrics(split, frame, hz, true, old_pred, new_pred):
    actual, first, last = [circuit_columns(hz, values) for values in (true, old_pred, new_pred)]
    for topology in ["all", *NAMES]:
        scope = np.ones(len(frame), bool) if topology == "all" else frame.topology.eq(topology).to_numpy()
        for metric in CIRCUIT_FIELDS:
            a, b, c = (values.loc[scope, metric] for values in (actual, first, last))
            common = a.notna() & b.notna() & c.notna()
            e0, e1 = (b[common] - a[common]).abs(), (c[common] - a[common]).abs()
            yield dict(split=split, topology=topology, metric=metric, n=int(scope.sum()),
                true_valid=a.count(), old_valid=b.count(), new_valid=c.count(), shared_valid=common.sum(),
                mae_old=e0.mean(), mae_new=e1.mean(), delta_mae=e1.mean() - e0.mean())


def paired_table(table, keys, metrics):
    historical = table.query("cohort == 'historical'").copy()
    old_rows = historical[historical.model.str.endswith("-01") & ~historical.model.str.contains("-ABC-")]
    new_rows = historical[historical.model.str.contains("-ABC-")]
    pairs = old_rows[keys + metrics].merge(new_rows[keys + metrics], on=keys, suffixes=("_old", "_new"), validate="1:1")
    require(len(pairs) == len(old_rows) == len(new_rows), "Incomplete paired metric groups")
    for metric in metrics:
        pairs[f"{metric}_delta"] = pairs[f"{metric}_new"] - pairs[f"{metric}_old"]
        if metric.endswith("_db"):
            pairs[f"{metric}_improvement_pct"] = -100 * pairs[f"{metric}_delta"] / pairs[f"{metric}_old"].replace(0, np.nan)
    return pairs


def bootstrap(a, b, old_err=None, new_err=None):
    """Resample paired validation UIDs. Each GNN sample keeps all 200 frequencies."""
    rng = np.random.default_rng(42)
    n = len(a)
    ix = rng.integers(0, n, (2000, n), dtype=np.int32)
    true = a.label.to_numpy()
    def classification(frame):
        match = frame.true_topology.to_numpy()[:, None] == frame[["rank_1", "rank_2", "rank_3"]].to_numpy()
        pred = pd.Categorical(frame.rank_1, categories=NAMES).codes
        f1 = []
        for label in range(len(NAMES)):
            tp = ((true == label) & (pred == label))[ix].sum(1)
            denom = (true == label)[ix].sum(1) + (pred == label)[ix].sum(1)
            f1.append(np.divide(2 * tp, denom, out=np.zeros(len(ix)), where=denom != 0))
        return [match[:, :k].any(1)[ix].mean(1) for k in (1, 2, 3)] + [np.mean(f1, axis=0)]
    def regression(error):
        return [np.sqrt((error**2).mean(1)[ix].mean(1)), np.abs(error).mean(1)[ix].mean(1)]
    names = ["accuracy", "top_2", "top_3", "macro_f1"]
    orig_scores, expanded_scores = classification(a), classification(b)
    if old_err is not None and new_err is not None:
        names.extend(["rmse_db", "mae_db"])
        orig_scores.extend(regression(old_err))
        expanded_scores.extend(regression(new_err))
    records = []
    for name, orig, expanded in zip(names, orig_scores, expanded_scores, strict=True):
        lo, hi = np.quantile(expanded - orig, [.025, .975])
        records.append(dict(metric=name, n=n, repetitions=len(ix), lower=lo, upper=hi))
    return pd.DataFrame(records)


def band_mask(hz, limits):
    lo, hi = limits
    return (hz >= lo * 1e9) & (hz <= hi * 1e9)


def target_flags(hz, full_true):
    truth = circuit_metrics(hz, full_true)
    freq, peaking = truth.peak_frequency_ghz, truth.peaking_db
    interior = truth.peak_location.eq("interior")
    return pd.DataFrame({
        "core_target": interior & freq.ge(10) & freq.lt(40) & peaking.ge(3) & peaking.lt(10),
        "extended_target": interior & freq.ge(40) & freq.lt(60) & peaking.ge(3),
    })


def collect_cohort(tables, context, mlp, gnn, hz, true, pred, full_hz, full_true):
    mlp = mlp.reset_index()
    gnn = gnn.reset_index()
    flags = target_flags(full_hz, full_true)
    for field in flags:
        mlp[field] = flags[field]
        gnn[field] = flags[field]
    delta = pred - true
    tags = dict(split=context["split"], cohort=context["cohort"], n=len(mlp))
    mlp_ctx = {**tags, "model": context["mlp"]}
    gnn_ctx = {**tags, "model": context["gnn"]}
    tables["mlp_overall"].append({**mlp_ctx, **mlp_scores(mlp)})
    tables["gnn_overall"].append({**gnn_ctx, **gnn_scores(delta)})
    precision, recall, f1, counts = precision_recall_fscore_support(
        mlp.true_topology, mlp.rank_1, labels=NAMES, average=None, zero_division=0,
    )
    for j, name in enumerate(NAMES):
        block = mlp[mlp.topology.eq(name)]
        tables["mlp_topology"].append({**mlp_ctx, "topology": name, "n": counts[j],
            "precision": precision[j], "recall": recall[j], "f1": f1[j],
            "top_2": (block.rank_1.eq(name) | block.rank_2.eq(name)).mean(),
            "top_3": (block.rank_1.eq(name) | block.rank_2.eq(name) | block.rank_3.eq(name)).mean()})
    for field in GROUPS + ["topology_sampling_group"]:
        key = field
        if field == "topology_sampling_group":
            key = ["topology", "sampling_group"]
        for value, part in mlp.groupby(key, sort=True, observed=True):
            group = dict(group=field, value=" / ".join(value) if isinstance(value, tuple) else str(value),
                         n=len(part), small_group=len(part) < 30)
            tables["mlp_groups"].append({**mlp_ctx, **group, **mlp_scores(part)})
            part_error = delta[part.index]
            tables["gnn_groups"].append({**gnn_ctx, **group, **gnn_scores(part_error),
                "band_10_40_rmse_db": np.sqrt(np.mean(part_error[:, band_mask(hz, BANDS["10-40"])]**2))})
    cm = confusion_matrix(mlp.true_topology, mlp.rank_1, labels=NAMES)
    for i, source in enumerate(NAMES):
        for j, predicted in enumerate(NAMES):
            tables["mlp_confusion"].append({**mlp_ctx, "true_topology": source, "predicted_topology": predicted,
                "source_n": cm[i].sum(), "count": cm[i, j], "rate": cm[i, j] / cm[i].sum()})
    for source, target in [("SD-CTLE", "CTLE-RC"), ("CTLE-RC", "SD-CTLE")]:
        block = mlp[mlp.true_topology.eq(source) & mlp.rank_1.eq(target)]
        n = mlp.true_topology.eq(source).sum()
        tables["mlp_sd_rc"].append({**mlp_ctx, "source": source, "predicted": target, "source_n": n,
            "confused_n": len(block), "confused_rate": len(block) / n,
            "top2_true_n": block.rank_2.eq(source).sum(), "top2_true_rate": block.rank_2.eq(source).mean(),
            "confidence_mean": block[f"p_{target}"].mean(), "confidence_p50": block[f"p_{target}"].median(),
            "confidence_p95": block[f"p_{target}"].quantile(.95)})
    for name, limits in BAND_LIMITS.items():
        mask = band_mask(hz, limits)
        for topology in ["all", *NAMES]:
            ix = np.ones(len(gnn), bool) if topology == "all" else gnn.topology.eq(topology)
            tables["gnn_bands"].append({**gnn_ctx, "band": name, "topology": topology, "n": int(ix.sum()),
                "points": int(mask.sum()), "first_hz": hz[mask][0], "last_hz": hz[mask][-1],
                **gnn_scores(delta[ix][:, mask])})
    for i, f in enumerate(hz):
        vec = delta[:, i]
        tables["gnn_frequency"].append({**gnn_ctx, "frequency_hz": f, "rmse_db": np.sqrt(np.mean(vec**2)),
                                         "mae_db": np.abs(vec).mean(), "bias_db": vec.mean()})
    a, b = circuit_columns(hz, true), circuit_columns(hz, pred)
    for topology in ["all", *NAMES]:
        ix = np.ones(len(gnn), bool) if topology == "all" else gnn.topology.eq(topology)
        for record in physical_metrics(a.loc[ix], b.loc[ix]):
            tables["gnn_circuit"].append({**gnn_ctx, "topology": topology, "n": int(ix.sum()), **record})
        for field in ("peak_location", "crossing_status"):
            for (actual, guess), count in pd.crosstab(a.loc[ix, field], b.loc[ix, field]).stack().items():
                tables["gnn_metric_status"].append({**gnn_ctx, "topology": topology, "n": int(ix.sum()),
                    "field": field, "true_status": actual, "pred_status": guess, "count": count})
    full = circuit_columns(full_hz, full_true)
    for record in physical_metrics(full, a):
        tables["truth_grid_resolution"].append({**tags, **record})
    max_at = np.abs(delta).argmax(1)
    view = gnn[["uid", "sample_id", "topology", "stage", "sampling_group", "numeric_op_pass"]].assign(
        sample_rmse_db=np.sqrt(np.mean(delta**2, axis=1)), max_abs_db=np.abs(delta).max(1), max_abs_hz=hz[max_at],
    )
    tables["gnn_max_error_cases"].extend(view.nlargest(10, "max_abs_db").assign(**gnn_ctx).to_dict("records"))


def joined_split(split, paths, samples):
    frames = {key: load_predictions(path, split, samples[key]) for key, path in paths.items()}
    responses = {version: load_responses(paths["gnn", version], split, frames["gnn", version].index)
                 for version in ("old", "abc")}
    for version in ("old", "abc"):
        fields = ["label", "topology", "stage", "sampling_group", "numeric_op_pass"]
        pd.testing.assert_frame_equal(frames["mlp", version][fields], frames["gnn", version][fields])
        require(frames["mlp", version].true_topology.eq(frames["mlp", version].topology).all(), "MLP truth labels differ")
    old_rows = frames["gnn", "old"]
    new_rows = frames["gnn", "abc"]
    ix = new_rows.index.get_indexer(old_rows.index)
    require((ix >= 0).all() and len(old_rows) == 2000 and len(new_rows) == 3800
            and len(new_rows.index.difference(old_rows.index)) == 1800
            and np.array_equal(new_rows.index.difference(old_rows.index).sort_values(),
                               new_rows[new_rows.stage.eq("4C")].index.sort_values()), "Historical evaluation UID scope changed")
    fields.extend(["sample_id", "peak_tie_review"])
    pd.testing.assert_frame_equal(old_rows[fields], new_rows.iloc[ix][fields])
    for k in (0, 3):
        require(np.array_equal(responses["old"][k], responses["abc"][k]), "Historical frequency axes differ")
    for k in (1, 4):
        require(np.array_equal(responses["old"][k], responses["abc"][k][ix]), "Historical physical truth differs")
    return frames, responses, ix


def path_comparison(frame, hz, true, old_pred, new_pred):
    path = frame[frame.topology.eq("CTLE-Path")].reset_index()
    flags = pd.read_csv(PATH_FLAGS).rename(columns={"group": "sampling_group"})
    path = path.merge(flags, on=["stage", "sample_id", "sampling_group"], validate="1:1")
    require(len(path) == len(flags) == 500 and path.high_error.sum() == 50, "Step 3D CTLE-Path cohort changed")
    indices = frame.index.get_indexer(path.uid)
    old_delta, new_delta = old_pred[indices] - true[indices], new_pred[indices] - true[indices]
    rows = []
    for group, selection in (("all", path.high_error.notna()), ("step3d_top_decile", path.high_error),
                             ("other", ~path.high_error)):
        for band in ("all", "0.0001-0.1", "5-60", "10-40"):
            mask = band_mask(hz, BAND_LIMITS[band])
            a, b = old_delta[:, mask], new_delta[:, mask]
            n = int(selection.sum())
            first, last = gnn_scores(a[selection]), gnn_scores(b[selection])
            rows.append(dict(group=group, band=band, n=n, points=int(mask.sum()),
                improved_n=int((np.mean(b[selection]**2, 1) < np.mean(a[selection]**2, 1)).sum()),
                **{f"{k}_old": first[k] for k in ("rmse_db", "mae_db", "sample_rmse_p95_db")},
                **{f"{k}_new": last[k] for k in ("rmse_db", "mae_db", "sample_rmse_p95_db")},
                rmse_db_delta=last["rmse_db"] - first["rmse_db"]))
            if group == "all":
                path[f"rmse_{band}_old_db"] = np.sqrt(np.mean(a**2, 1))
                path[f"rmse_{band}_new_db"] = np.sqrt(np.mean(b**2, 1))
    return pd.DataFrame(rows), path


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_training(out, metadata, histories):
    for kind, fields in (("mlp", ["loss", "accuracy"]), ("gnn", ["loss"])):
        fig, axes = plt.subplots(1, len(fields), figsize=(7 * len(fields), 4), squeeze=False)
        for metric, ax in zip(fields, axes[0], strict=True):
            for version in ("old", "abc"):
                info, history = metadata[kind, version], histories[kind, version]
                for fold, style in (("train", "-"), ("val", "--")):
                    n = info["train_n"] if fold == "train" else info["native_evaluation"]["val"]["n"]
                    ax.plot(history.epoch, history[f"{fold}_{metric}"], style,
                            label=f"{info['model']} {fold} (n={n:,})")
                ax.axvline(info["best_epoch"], lw=.8, color="0.5", alpha=.65)
            ylabel = {("mlp", "loss"): "Cross entropy", ("mlp", "accuracy"): "Accuracy (fraction)",
                      ("gnn", "loss"): "MSE (normalized response)"}[kind, metric]
            ax.set(xlabel="Epoch", ylabel=ylabel)
            if kind == "gnn":
                ax.set_yscale("log")
            ax.legend(fontsize=8)
        fig.suptitle("4A+B vs 4ABC Development training and validation · full splits")
        save_figure(fig, out, f"{kind}_training_curves")


def plot_classification(out, old_mlp, new_mlp, full_hz, full_true, mlp_topology):
    n = len(old_mlp)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, name, frame in zip(axes, ("MLP-01", "MLP-ABC-01"), (old_mlp, new_mlp), strict=True):
        counts = confusion_matrix(frame.true_topology, frame.rank_1, labels=NAMES)
        rates = counts / counts.sum(1, keepdims=True)
        ax.imshow(rates, vmin=0, vmax=1, cmap="Blues")
        for (i, j), rate in np.ndenumerate(rates):
            ax.text(j, i, f"{rate:.1%}\n({counts[i, j]})", ha="center", va="center",
                    color="white" if rate > .55 else "black", fontsize=9)
        ax.set(title=name, xlabel="Predicted topology", xticks=np.arange(4), yticks=np.arange(4), yticklabels=NAMES)
        ax.set_xticklabels(NAMES, rotation=24, ha="right")
    axes[0].set_ylabel("True topology · 500 per row")
    fig.suptitle(f"4A+B validation · paired historical UIDs (n={n:,})")
    save_figure(fig, out, "mlp_confusion")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    subset = mlp_topology.query("split == 'validation' and cohort == 'historical'")
    for i, (name, frame) in enumerate((("MLP-01", old_mlp), ("MLP-ABC-01", new_mlp))):
        scores = mlp_scores(frame)
        shift = .32 * (i - .5)
        axes[0].bar(np.arange(3) + shift, [scores[k] * 100 for k in ("accuracy", "top_2", "top_3")], .32, label=name)
        values = subset[subset.model.eq(name)].set_index("topology").loc[NAMES, "f1"]
        axes[1].bar(np.arange(4) + shift, values * 100, .32, label=name)
    axes[0].set(ylabel="Accuracy (%)", xticks=np.arange(3), xticklabels=["Top-1", "Top-2", "Top-3"])
    axes[1].set(ylabel="F1 (%)", xticks=np.arange(4), xticklabels=NAMES)
    for ax in axes:
        ax.set_ylim(0, 105)
        ax.legend()
    fig.suptitle(f"4A+B validation · paired historical UIDs (n={n:,}, 500 per topology)")
    save_figure(fig, out, "mlp_top_k_and_topology")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    cases = []
    for ax, (src, dst) in zip(axes, (("SD-CTLE", "CTLE-RC"), ("CTLE-RC", "SD-CTLE")), strict=True):
        for model, frame, style in (("MLP-01", old_mlp, "-"), ("MLP-ABC-01", new_mlp, "--")):
            block = frame[frame.true_topology.eq(src) & frame.rank_1.eq(dst)].sort_values(f"p_{dst}")
            if len(block):
                uid = block.index[len(block) // 2]
                row = block.loc[uid]
                cases.append(dict(model=model, uid=uid, true_topology=src, predicted_topology=dst,
                                  confidence=row[f"p_{dst}"], rank_2=row.rank_2, direction_n=len(block)))
                ax.semilogx(full_hz / 1e9, full_true[frame.index.get_loc(uid)], style,
                            label=f"{model}, {row.sample_id}, p={row[f'p_{dst}']:.2f}")
        ax.set(title=f"{src} → {dst}", xlabel="Frequency (GHz)", ylabel="True magnitude (dB)")
        ax.legend(fontsize=8)
    fig.suptitle(f"Median-confidence confusions · 4A+B validation · paired UID pool (n={n:,})")
    save_figure(fig, out, "mlp_sd_rc_confusion_responses")
    return pd.DataFrame(cases)


def plot_regression(out, frame, hz, true, old_pred, new_pred, tables, path):
    n = len(frame)
    scope = f"4A+B validation · paired historical UIDs (n={n:,})"
    curves = (("GNN-01", old_pred), ("GNN-ABC-01", new_pred))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for name, pred in curves:
        delta = pred - true
        axes[0].semilogx(hz / 1e9, np.sqrt(np.mean(delta**2, 0)), label=f"{name} RMSE")
        axes[0].semilogx(hz / 1e9, np.abs(delta).mean(0), "--", label=f"{name} MAE")
        rmse = np.sort(np.sqrt(np.mean(delta**2, 1)))
        axes[1].semilogx(rmse, np.arange(1, n + 1) / n, label=name)
    axes[0].set(xlabel="Frequency (GHz) · 200 predicted points", ylabel="Error (dB)")
    axes[1].set(xlabel="Sample RMSE (dB)", ylabel="Cumulative fraction")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.22)
    fig.suptitle(scope)
    save_figure(fig, out, "gnn_frequency_and_ecdf")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    bands = tables["gnn_bands"].query("split == 'validation' and cohort == 'historical'")
    topology = bands[bands.band.eq("all") & bands.topology.ne("all")]
    bands = bands[bands.topology.eq("all")].set_index(["model", "band"])
    band_names = list(EXTRA_BANDS)[:3] + ["10-40", "40-60", "60-100"]
    for i, (name, _) in enumerate(curves):
        shift = .32 * (i - .5)
        topo = topology[topology.model.eq(name)].set_index("topology").loc[NAMES]
        axes[0].bar(np.arange(4) + shift, topo.rmse_db, .32, label=name)
        axes[1].bar(np.arange(len(band_names)) + shift, bands.loc[name].loc[band_names, "rmse_db"], .32, label=name)
    axes[0].set(xticks=np.arange(4), xticklabels=NAMES, ylabel="RMSE (dB)", xlabel="500 samples per topology")
    labels = [f"{k}\n({bands.loc[('GNN-01', k), 'points']} pts)" for k in band_names]
    axes[1].set(xticks=np.arange(len(labels)), xticklabels=labels, ylabel="RMSE (dB)", xlabel="Band (GHz)")
    for ax in axes:
        ax.legend()
    fig.suptitle(scope)
    save_figure(fig, out, "gnn_topology_and_bands")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    worst = np.abs(new_pred - true).max(1)
    for ax, name in zip(axes.flat, NAMES, strict=True):
        indices = np.flatnonzero(frame.topology.eq(name))
        error = np.sqrt(np.mean((new_pred[indices] - true[indices])**2, 1))
        i = indices[np.argsort(error)[len(indices) // 2]]
        plot_response(ax, hz, frame, i, true, curves, name)
    fig.suptitle(f"Per-topology median sample RMSE cases · {scope}")
    save_figure(fig, out, "gnn_topology_representative_responses")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    flagged = path[path.high_error].sort_values("error", ascending=False)
    worst_index = int(worst.argmax())
    flagged = flagged[flagged.uid.ne(frame.index[worst_index])]
    indices = frame.index.get_indexer(flagged.uid.iloc[:3]).tolist() + [worst_index]
    for j, (ax, i) in enumerate(zip(axes.flat, indices, strict=True)):
        label = "Step 3D Path tail" if j < 3 else "ABC maximum absolute error"
        plot_response(ax, hz, frame, i, true, curves, label)
    fig.suptitle(f"Historical CTLE-Path top decile (n=50) and worst point error · {scope}")
    save_figure(fig, out, "gnn_path_and_max_error_cases")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    circuit = tables["gnn_circuit_paired_comparison"].query("split == 'validation' and topology == 'all'").set_index("metric")
    db_keys = ["lf_gain_db", "peak_gain_db", "peaking_db", *[f"gain_{ghz}ghz_db" for ghz in GAIN_POINTS]]
    freq_keys = ["interior_peak_frequency_ghz", "post_3db_ghz"]
    for i, ((name, _), field) in enumerate(zip(curves, ("mae_old", "mae_new"), strict=True)):
        for ax, keys in zip(axes, (db_keys, freq_keys), strict=True):
            selected = circuit.loc[keys]
            bars = ax.bar(np.arange(len(keys)) + .32 * (i - .5), selected[field], .32, label=name)
            ax.bar_label(bars, labels=[str(k) for k in selected.shared_valid], fontsize=7, padding=2)
            ax.margins(y=.18)
    axes[0].set(ylabel="MAE (dB)", xticks=np.arange(len(db_keys)),
                xticklabels=["LF", "Peak", "Peaking", "10 GHz", "25 GHz", "40 GHz", "50 GHz"])
    axes[1].set(ylabel="MAE (GHz)", xticks=np.arange(2), xticklabels=["Interior peak", "Post-peak −3 dB"])
    for ax in axes:
        ax.legend()
    fig.suptitle(f"Circuit metrics · {scope} · labels show n valid for truth and both models")
    save_figure(fig, out, "gnn_circuit_errors")


def plot_response(ax, hz, frame, index, true, curves, label):
    ax.semilogx(hz / 1e9, true[index], color="black", lw=1.5, label="True")
    for name, pred in curves:
        ax.semilogx(hz / 1e9, pred[index], "--", label=name)
    ax.set(title=f"{label} · {frame.sample_id.iloc[index]}", xlabel="Frequency (GHz)", ylabel="Magnitude (dB)")
    ax.axvspan(10, 40, alpha=.09, color="0.4")
    ax.legend(fontsize=8)


def markdown_table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (headers, ["---"] * len(headers), *rows))


def report(out, tables, metadata):
    mlp = tables["mlp_overall"].set_index(["split", "cohort", "model"])
    gnn = tables["gnn_overall"].set_index(["split", "cohort", "model"])
    mv = mlp.loc[("validation", "full_abc", "MLP-ABC-01")]
    gv = gnn.loc[("validation", "full_abc", "GNN-ABC-01")]
    paired = tables["baseline_comparison"].set_index(["split", "metric"])
    split_names = {"validation": "Validation", "development_test": "Development Test"}
    cohort_names = {"historical": "历史固定 UID", "stage4c": "新增 Stage 4C", "full_abc": "完整 4ABC"}
    val_gnn = paired.loc[("validation", "rmse_db")]
    val_mlp = paired.loc[("validation", "accuracy")]
    boot = tables["historical_validation_bootstrap"].set_index("metric")
    topo = tables["gnn_topology_comparison"].query("split == 'validation'").set_index("topology")
    mlp_topo = tables["mlp_topology_comparison"].query("split == 'validation'").set_index("topology")
    new_topo = tables["gnn_groups"].query("split == 'validation' and cohort == 'full_abc' and group == 'topology'").set_index("value")
    mt = tables["mlp_topology"].query("split == 'validation' and cohort == 'full_abc'").set_index("topology")
    mlp_best_change = mlp_topo.f1_delta.idxmax()
    mlp_weakest = mt.recall.idxmin()
    path = tables["path_high_error_comparison"]
    tail = path.query("group == 'step3d_top_decile' and band == '0.0001-0.1'").iloc[0]
    gbands = tables["gnn_bands"].query("split == 'validation' and topology == 'all'").set_index(["cohort", "model", "band"])
    core = gbands.loc[("full_abc", "GNN-ABC-01", "10-40")]
    new_circuit = tables["gnn_circuit"].query("split == 'validation' and cohort == 'full_abc' and topology == 'all'").set_index("metric")
    hist_circuit = tables["gnn_circuit_paired_comparison"].query("split == 'validation' and topology == 'all'").set_index("metric")
    munit = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "top_2": "Top-2", "top_3": "Top-3"}
    gunit = {"rmse_db": "RMSE", "mae_db": "MAE", "sample_rmse_p95_db": "样本 RMSE P95"}
    comparison_rows = []
    for split in SPLITS.values():
        for k, v in (munit | gunit).items():
            row = paired.loc[(split, k)]
            if k in munit:
                value = [f"{row.old:.2%}", f"{row.abc:.2%}", f"{100*row.delta:+.2f} pp"]
            else:
                value = [f"{row.old:.4f} dB", f"{row.abc:.4f} dB", f"{row.delta:+.4f} dB（改善 {row.improvement_pct:+.1f}%）"]
            comparison_rows.append([split_names[split], v, *value])
    ci_rows = []
    for metric, row in boot.iterrows():
        scale = 100 if metric in munit else 1
        unit = "pp" if metric in munit else "dB"
        ci_rows.append([(munit | gunit)[metric], f"[{scale*row.lower:+.4f}, {scale*row.upper:+.4f}] {unit}"])
    err = tables["gnn_error_change"].query("split == 'validation' and group == 'old_top_decile'").iloc[0]
    stage_rows = []
    distribution_rows = []
    for split in SPLITS.values():
        for cohort in cohort_names:
            a = mlp.loc[(split, cohort, "MLP-ABC-01")]
            b = gnn.loc[(split, cohort, "GNN-ABC-01")]
            stage_rows.append([split_names[split], cohort_names[cohort], int(a.n), f"{a.accuracy:.2%}",
                f"{a.macro_f1:.2%}", f"{a.macro_precision:.2%} / {a.macro_recall:.2%}",
                f"{a.top_2:.2%} / {a.top_3:.2%}", f"{a.cross_entropy:.4f}",
                f"{b.rmse_db:.4f} / {b.mae_db:.4f}", f"{b.median_abs_db:.4f}", f"{b.sample_rmse_p95_db:.4f}"])
        b = gnn.loc[(split, "full_abc", "GNN-ABC-01")]
        distribution_rows.append([split_names[split], int(b.n),
            " / ".join(f"{b[f'sample_rmse_p{q}_db']:.3f}" for q in (50, 90, 95, 99)),
            " / ".join(f"{b[f'sample_max_abs_p{q}_db']:.3f}" for q in (50, 90, 95, 99)), f"{b.max_abs_db:.3f}"])
    topo_rows = [[k, int(mt.loc[k, "n"]), f"{mt.loc[k, 'precision']:.2%} / {mt.loc[k, 'recall']:.2%} / {mt.loc[k, 'f1']:.2%}",
        f"{100*mlp_topo.loc[k, 'f1_delta']:+.2f}", f"{new_topo.loc[k, 'rmse_db']:.4f} / {new_topo.loc[k, 'mae_db']:.4f}",
        f"{new_topo.loc[k, 'sample_rmse_p95_db']:.4f}", f"{topo.loc[k, 'rmse_db_delta']:+.4f}"] for k in NAMES]
    conf = tables["mlp_sd_rc"].query("cohort == 'historical'")
    conf_rows = [[split_names[r.split], f"{r.source} → {r.predicted}", r.model, f"{r.confused_n}/{r.source_n} ({r.confused_rate:.1%})",
        f"{r.top2_true_n}/{r.confused_n} ({r.top2_true_rate:.1%})", f"{r.confidence_mean:.2%} / {r.confidence_p50:.2%} / {r.confidence_p95:.2%}"]
        for r in conf.itertuples()]
    band_rows = []
    for name in dict.fromkeys(["all", *list(EXTRA_BANDS)[:3], "10-40", "40-60", "60-100", *BANDS]):
        old_a = gbands.loc[("historical", "GNN-01", name)]
        new_a = gbands.loc[("historical", "GNN-ABC-01", name)]
        abc_a = gbands.loc[("full_abc", "GNN-ABC-01", name)]
        band_rows.append([name, int(abc_a.points), f"{old_a.rmse_db:.4f}", f"{new_a.rmse_db:.4f}",
                          f"{new_a.rmse_db-old_a.rmse_db:+.4f}", f"{abc_a.rmse_db:.4f}"])
    grid = tables["truth_grid_resolution"].query("split == 'validation' and cohort == 'full_abc'").set_index("metric")
    circuit_rows = [[key, "GHz" if key.endswith("_ghz") else "dB", int(v.true_valid), int(v.pred_valid), int(v.both_valid),
        f"{v.mae:.4f}", f"{v.bias:+.4f}", f"{v.p95_absolute:.4f}", f"{grid.loc[key, 'mae']:.4f}",
        f"{hist_circuit.loc[key, 'mae_old']:.4f} → {hist_circuit.loc[key, 'mae_new']:.4f} (n={int(hist_circuit.loc[key, 'shared_valid'])})"]
        for key, v in new_circuit.iterrows()]
    statuses = tables["gnn_metric_status"].query("split == 'validation' and cohort == 'full_abc' and topology == 'all'")
    status_rows = []
    for field, group in statuses.groupby("field"):
        actual = group.groupby("true_status")["count"].sum()
        predicted = group.groupby("pred_status")["count"].sum()
        for key in actual.index.union(predicted.index):
            status_rows.append([field, key, int(actual.get(key, 0)), int(predicted.get(key, 0))])
    budgets = tables["training_budget_comparison"]
    budget_rows = [[r.model, r.device, r.train_n, r.steps_per_epoch, r.epochs, r.optimizer_updates, r.best_epoch,
                   f"{r.estimated_training_seconds/60:.2f}", f"{r.estimated_run_seconds/60:.2f}"] for r in budgets.itertuples()]
    subset_rows = []
    for split in SPLITS.values():
        for group in ("numeric_op_pass", "core_target", "extended_target"):
            for value in ("True", "False") if group == "numeric_op_pass" else ("True",):
                keys = tables[f"mlp_{group}_comparison"]
                a = keys[keys.split.eq(split) & keys.value.eq(value)].iloc[0]
                keys = tables[f"gnn_{group}_comparison"]
                b = keys[keys.split.eq(split) & keys.value.eq(value)].iloc[0]
                subset_rows.append([split_names[split], f"{group}={value}", int(a.n),
                    f"{a.accuracy_old:.2%} → {a.accuracy_new:.2%}", f"{b.rmse_db_old:.4f} → {b.rmse_db_new:.4f}",
                    f"{b.band_10_40_rmse_db_old:.4f} → {b.band_10_40_rmse_db_new:.4f}"])
    budget = metadata["gnn", "abc"]
    mlp_budget = metadata["mlp", "abc"]
    mlp_op = tables["mlp_numeric_op_pass_comparison"].query("split == 'validation'").set_index("value")
    mlp_core = tables["mlp_core_target_comparison"].query("split == 'validation' and value == 'True'").iloc[0]
    val_rmse_ci = boot.loc["rmse_db"]
    rmse_direction = "下降" if val_gnn.delta < 0 else "上升" if val_gnn.delta > 0 else "持平"
    ci_description = "区间跨零" if val_rmse_ci.lower <= 0 <= val_rmse_ci.upper else "区间与零分离"
    mlp_accuracy_ci = boot.loc["accuracy"]
    mlp_ci_description = "区间跨零" if mlp_accuracy_ci.lower <= 0 <= mlp_accuracy_ci.upper else "区间与零分离"
    worst = new_topo.rmse_db.idxmax()
    best_change = topo.rmse_db_delta.idxmin()
    max_cases = tables["gnn_max_error_cases"].query("cohort == 'full_abc'").sort_values("max_abs_db", ascending=False)
    max_case = max_cases.iloc[0]
    path_rows = [[r.group, r.band, r.n, r.points, f"{r.rmse_db_old:.4f}", f"{r.rmse_db_new:.4f}",
                  f"{r.rmse_db_delta:+.4f}", r.improved_n] for r in path.itertuples()]
    lr = "，".join(f"第 {r['epoch']} 轮 {r['lr']:.8g}" for r in budget["lr_schedule"])
    stop = "触发 patience=7 提前停止" if budget["epochs"] < 1000 else "达到 1,000 轮上限"
    def run_link(kind):
        item = metadata[kind, "abc"]
        return f"[{item['model']} {Path(item['run']).name}](../../{item['run']}/summary.json)"
    lines = [
        "# Stage 4ABC 正式 MLP / Forward GNN 基线研究报告", "",
        f"**验收 PASS_WITH_WARNINGS。** 两个 CUDA 正式训练和自动评估均完成。完整 3,800 条 Validation 的 MLP Accuracy 为 {mv.accuracy:.2%}，GNN 全带 RMSE 为 {gv.rmse_db:.4f} dB，10–40 GHz RMSE 为 {core.rmse_db:.4f} dB。", "",
        f"在固定的 2,000 条历史 Validation 上，MLP Accuracy 变化 {100*val_mlp.delta:+.2f} 个百分点（{mlp_ci_description}），GNN RMSE {rmse_direction} {abs(val_gnn.delta):.4f} dB（{ci_description}）。训练仅使用 seed 42。新旧设备与更新预算不同，结论对应这两次正式运行。", "",
        f"- {run_link('mlp')}，Best Epoch **{mlp_budget['best_epoch']}**。",
        f"- {run_link('gnn')}，Best Epoch **{budget['best_epoch']}**。",
        "- [Checkpoint、Scaler、数据与 UID 指纹](run_metadata.json) · [机器可读汇总](analysis_summary.json)", "",
        "## 数据与评价口径", "",
        "使用冻结的 30,400 / 3,800 / 3,800 样本划分。旧数据 20,000 个 UID 的三集归属与来源标签逐条一致。两个固定历史比较集分别包含 2,000 条，逐 UID 对齐后两模型看到同一个真实标签和同一条真实频响，200 与 1,201 点真值均逐值一致。旧模型使用各自旧 Scaler，新模型使用各自新 Scaler。历史评估直接复用核对通过的正式归档。", "",
        "GNN 全带和分频段用保存的实测预测频率轴及逆标准化 dB 输出。RMSE 对样本与频点统一求均方再开根，P95 等先按样本求整条曲线 RMSE。分频段按频率上下界选点，并列报告可重叠的研究频段。MLP 表中 Cross Entropy 逐样本等权，使用保存的真实类概率。运行原有 Loss 是逐批等权的 Cross Entropy，末批大小使两数略有差别。", "",
        "## 完整 4ABC 与新增 Stage 4C", "",
        markdown_table(["集合", "范围", "n", "Accuracy", "Macro-F1", "Macro P / R", "Top-2 / Top-3", "CE", "GNN RMSE / MAE (dB)", "中位绝对误差 (dB)", "样本 P95 (dB)"], stage_rows), "",
        "Stage 4C 行只评价新模型在 1,800 条新增样本上的表现。完整 4ABC 与历史固定 UID 的点估计采用各自样本分布，性能改善以配对结果衡量。", "",
        "## 历史 UID 配对对比", "",
        markdown_table(["集合", "指标", "Stage 4A+B", "Stage 4ABC", "变化 (ABC−AB)"], comparison_rows), "",
        "固定 Validation 的 95% 区间使用 2,000 次配对 bootstrap。每次以 UID 重采样，GNN 保留样本的全部 200 点。区间衡量查询样本层面的不确定性。", "",
        markdown_table(["指标", "95% 区间 (ABC−AB)"], ci_rows), "",
        "## 四拓扑与 SD-CTLE / CTLE-RC", "",
        markdown_table(["拓扑", "4ABC Validation n", "P / R / F1", "历史 ΔF1 (pp)", "4ABC GNN RMSE / MAE (dB)", "4ABC 样本 P95 (dB)", "历史 ΔRMSE (dB)"], topo_rows), "",
        f"MLP 在历史 Validation 上 F1 改善最大的是 {mlp_best_change}（{100*mlp_topo.loc[mlp_best_change, 'f1_delta']:+.2f} 个百分点）。完整 Validation 的 Recall 最低的是 {mlp_weakest}（{mt.loc[mlp_weakest, 'recall']:.2%}）。", "",
        f"完整 Validation 中 GNN 全带 RMSE 最高的是 {worst}，数值为 {new_topo.loc[worst, 'rmse_db']:.4f} dB。固定历史 Validation 中 GNN RMSE 变化最有利的是 {best_change}（{topo.loc[best_change, 'rmse_db_delta']:+.4f} dB）。", "",
        markdown_table(["集合", "方向", "模型", "混淆数 / 来源 n", "混淆中 Top-2 含真值", "预测置信度均值 / P50 / P95"], conf_rows), "",
        "联合 Step 2 在固定历史 OP 查询上记录 SD→RC 全带幅度 RMSE ≤1 dB 的匹配率 99.5%，RC→SD 为 100.0%。单用幅度会使来源拓扑标签的辨识含有固有歧义。Top-2 和 Top-3 衡量真来源进入候选列表的比例，支持筛选候选。候选达成规格和可行拓扑召回仍需逆向试验核实。 [联合 Step 2](../../../Inverse-main/reports/stage4abc_joint_analysis/report.md)", "",
        "[混淆矩阵](figures/mlp_confusion.png) · [Top-K 与拓扑 F1](figures/mlp_top_k_and_topology.png) · [混淆样本的原始幅频](figures/mlp_sd_rc_confusion_responses.png)", "",
        "## 分频段、数值 OP 与目标窗", "",
        markdown_table(["频段 (GHz)", "预测点数", "旧历史 n=2,000", "新历史 n=2,000", "历史 ΔRMSE (dB)", "新完整 n=3,800"], band_rows), "",
        "表内误差均为 RMSE (dB)。核心目标分组用原始真值内点峰、10≤峰频<40 GHz、3≤Peaking<10 dB。扩展高频目标用内点峰、40≤峰频<60 GHz、Peaking≥3 dB。Numeric OP 采用冻结标记。组内 n<30 标为描述性结果。", "",
        markdown_table(["历史集合", "分组", "n", "Accuracy", "全带 RMSE (dB)", "10–40 GHz RMSE (dB)"], subset_rows), "",
        f"历史 Validation 的 MLP Accuracy 在 Numeric OP Pass 中变化 {100*mlp_op.loc['True', 'accuracy_delta']:+.2f} 个百分点，在 OP Fail 中变化 {100*mlp_op.loc['False', 'accuracy_delta']:+.2f} 个百分点。核心目标窗变化 {100*mlp_core.accuracy_delta:+.2f} 个百分点。", "",
        "[分带逐拓扑](tables/gnn_bands.csv) · [MLP 阶段、采样组及 OP](tables/mlp_groups.csv) · [GNN 阶段、采样组及 OP](tables/gnn_groups.csv) · [200 点误差与样本 CDF](figures/gnn_frequency_and_ecdf.png) · [拓扑与分带对照](figures/gnn_topology_and_bands.png)", "",
        "## 尾部与 CTLE-Path 历史专项", "",
        markdown_table(["完整 4ABC", "n", "样本 RMSE P50/90/95/99 (dB)",
                        "样本最大绝对误差 P50/90/95/99 (dB)", "全组最大绝对误差 (dB)"], distribution_rows), "",
        f"全部拓扑合并的旧模型全带 RMSE 前 10%（{err.n} 条历史 Validation UID）中，{err.improved_n} 条样本 RMSE 下降，{err.worsened_n} 条上升。完整 4ABC 中最差单点案例为 {max_case.sample_id}（{max_case.topology}，{max_case.split}），误差 {max_case.max_abs_db:.3f} dB，频率 {max_case.max_abs_hz/1e9:.6g} GHz。", "",
        f"复用 Stage 4C Step 1 对齐的 Step 3D 历史标记。Path 前 10% 来自三个 extended seed 的 100 kHz–100 MHz 样本 RMSE 均值，按既存标记固定 50 条。该组正式模型低频 RMSE 为 {tail.rmse_db_old:.4f} → {tail.rmse_db_new:.4f} dB。该实测对照涵盖新增数据、训练更新数和设备差异，单独的高频覆盖或参数覆盖贡献仍待验证。", "",
        markdown_table(["Path 历史范围", "频段 (GHz)", "n", "点数", "旧 RMSE (dB)", "新 RMSE (dB)", "Δ (dB)", "样本改善数"], path_rows), "",
        "[Path 逐 UID](tables/path_paired_uid_errors.csv) · [历史高误差案例](figures/gnn_path_and_max_error_cases.png) · [四拓扑中位误差频响](figures/gnn_topology_representative_responses.png) · [全部历史 UID 误差变化](tables/gnn_paired_uid_errors.csv) · [完整 Validation 最差点](figures/gnn_max_error_validation.png) · [完整 Development Test 最差点](figures/gnn_max_error_development_test.png)", "",
        "## 电路派生指标", "",
        "真值与预测均用 200 点计算，可用性按各自曲线判定。低频增益取 100 kHz，峰值取离散最大值，Peaking 取其与低频增益之差，内部峰频同时要求峰值位于频带内部。10/25/40/50 GHz 增益及首个峰后 −3 dB 交点使用 dB 对 log₁₀(频率) 线性插值。缺失交点计入可用性统计。网格 MAE 比较 200 点真值与 1,201 点真值的派生指标，用于估计离散表示误差。", "",
        markdown_table(["完整 Validation 指标", "单位", "真值有效", "预测有效", "共同有效", "MAE", "Bias", "绝对误差 P95", "网格 MAE", "固定历史 MAE 旧 → 新"], circuit_rows), "",
        markdown_table(["条件", "状态", "真实 n", "预测 n"], status_rows), "",
        f"完整 Validation 的峰值增益 MAE 为 {new_circuit.loc['peak_gain_db', 'mae']:.3f} dB，Peaking MAE 为 {new_circuit.loc['peaking_db', 'mae']:.3f} dB。内部峰频 MAE 为 {new_circuit.loc['interior_peak_frequency_ghz', 'mae']:.2f} GHz，模型给出内部峰的次数多于真值。对峰频或峰后交点约束较紧的目标，应按误差尾部保留候选裕量。历史 MAE 对比仅使用真值和两模型均有该指标的相同 UID。", "",
        "[指标图](figures/gnn_circuit_errors.png) · [全部集合和拓扑的有效数及误差](tables/gnn_circuit.csv) · [旧新共有效 UID 对照](tables/gnn_circuit_paired_comparison.csv) · [边界及交点状态联合分布](tables/gnn_metric_status.csv)", "",
        "## 训练预算与收敛", "",
        markdown_table(["模型", "设备", "Train n", "步 / Epoch", "实际 Epoch", "Optimizer 更新", "Best", "训练约分钟", "训练 + 评估约分钟"], budget_rows), "",
        f"时间用运行目录 identity 写入至 last.pt / summary.json 的时间戳估算，包含相应写盘开销，启动和加载阶段另计。每 Epoch 从 63 增至 119 步（+88.9%）。GNN {stop}，实际使用的学习率为 {lr}。Best Epoch 的标准化训练 / 验证 MSE 为 {budget['best_epoch_train_loss']:.6f} / {budget['best_val_loss']:.6f}，最后一轮为 {budget['last_train_loss']:.6f} / {budget['last_val_loss']:.6f}。MLP 第 {mlp_budget['epochs']} 轮的训练 / 验证 Cross Entropy 为 {mlp_budget['last_train_loss']:.6f} / {mlp_budget['last_val_loss']:.6f}，最低验证值 {mlp_budget['best_val_loss']:.6f} 出现在第 {mlp_budget['best_epoch']} 轮。", "",
        "这些曲线支持按计划选取验证最优权重。MLP 训练 Loss 含 Dropout，GNN 新旧 Loss 各在其标准化空间内。优先用固定 UID 的物理残差和误差尾部判断当前适用范围。要独立判定训练预算不足或区分容量、覆盖和优化，需要后续受控证据。 [MLP 曲线](figures/mlp_training_curves.png) · [GNN 曲线](figures/gnn_training_curves.png)", "",
        "## 逆向研究边界与后续优先级", "",
        "两个模型提供了初步逆向实验的可用工具。MLP 可为来源相似频响保留多个拓扑候选。Forward GNN 可在训练覆盖内、以真实核心窗和 Numeric OP Pass 为优先做候选初筛。进入小规模逆向实验前按用途设定增益、Peaking、峰频和峰后交点的误差容限，重点覆盖上表中残差尾部和规格边界。实际逆向搜索、Spectre 验证与盲测通过率仍待独立实验。", "",
        "补仿真数据应以残差尾部在拓扑、采样组、参数边界以及 OP 状态上的可重复集中为依据。先检查 Path 低频和核心窗的对照结果及样本量，再决定是否局部补采。SD/RC 的幅度近匹配为后续输入表示消融提供了具体假设。结构消融可优先检验高维 Path 的物理误差和尾部改善，并控制训练预算。", "",
        "本轮只执行既有正式入口和离线分析。冻结数据及 Scaler 复核通过，历史结果保留原样。独立盲测组未读取，逆向优化、Spectre、消融和新增学习曲线均未运行。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def analyze(paths, out):
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    metadata, histories, samples = {}, {}, {}
    for key, path in paths.items():
        kind, version = key
        metadata[key], histories[key], samples[key] = read_run(kind, path, version == "abc")
        if version == "abc":
            require(all(old.sha(ROOT / source) == sha for source, sha in metadata[key]["source_sha256"].items()),
                    f"Baseline source files changed after {kind} training")
    for kind in ("mlp", "gnn"):
        a, b = samples[kind, "old"], samples[kind, "abc"]
        fields = ["split", "label", "topology", "stage", "sampling_group", "numeric_op_pass", "response_exact_key"]
        pd.testing.assert_frame_equal(a[fields], b.loc[a.index, fields])
        a, b = metadata[kind, "old"], metadata[kind, "abc"]
        require(a["native_evaluation"]["val"]["n"] == a["native_evaluation"]["test"]["n"] == 2000
                and b["native_evaluation"]["val"]["n"] == b["native_evaluation"]["test"]["n"] == 3800,
                "Unexpected native evaluation counts")
    for version in ("old", "abc"):
        pd.testing.assert_frame_equal(samples["mlp", version], samples["gnn", version])

    tables = defaultdict(list)
    paired_samples = []
    cases = {}
    for split in SPLITS:
        frames, responses, historical = joined_split(split, paths, samples)
        hz, old_true, old_pred, full_hz, old_full = responses["old"]
        _, new_true, new_pred, _, new_full = responses["abc"]
        additional = np.flatnonzero(frames["gnn", "abc"].stage.eq("4C"))
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        full_frame = frames["gnn", "abc"]
        i = int(np.abs(new_pred - new_true).max(1).argmax())
        plot_response(ax, hz, full_frame, i, new_true, [("GNN-ABC-01", new_pred)], "Maximum absolute error")
        fig.suptitle(f"4ABC {SPLITS[split].replace('_', ' ')} · full split (n={len(full_frame):,})")
        save_figure(fig, out / "figures", f"gnn_max_error_{SPLITS[split]}")
        for version, cohort, ix in (("old", "historical", slice(None)), ("abc", "historical", historical),
                                   ("abc", "stage4c", additional), ("abc", "full_abc", slice(None))):
            _, true, pred, _, full_true = responses[version]
            context = {kind: metadata[kind, version]["model"] for kind in ("mlp", "gnn")}
            context.update(split=SPLITS[split], cohort=cohort)
            collect_cohort(tables, context, frames["mlp", version].iloc[ix], frames["gnn", version].iloc[ix],
                           hz, true[ix], pred[ix], full_hz, full_true[ix])
        a, b = old_pred - old_true, new_pred[historical] - old_true
        frame = frames["gnn", "old"]
        tables["gnn_circuit_paired_comparison"].extend(paired_circuit_metrics(
            SPLITS[split], frame, hz, old_true, old_pred, new_pred[historical]))
        pair = frame[["sample_id", "topology", "stage", "sampling_group", "numeric_op_pass"]].reset_index()
        pair["split"] = SPLITS[split]
        pair["sample_rmse_old_db"] = np.sqrt(np.mean(a**2, axis=1))
        pair["sample_rmse_new_db"] = np.sqrt(np.mean(b**2, axis=1))
        pair["sample_rmse_delta_db"] = pair.sample_rmse_new_db - pair.sample_rmse_old_db
        pair["old_top_decile"] = pair.sample_rmse_old_db.rank(method="first", ascending=False).le(len(pair) // 10)
        paired_samples.append(pair)
        for name, ix in (("all", np.ones(len(pair), bool)), ("old_top_decile", pair.old_top_decile.to_numpy()),
                         ("others", ~pair.old_top_decile.to_numpy())):
            change = pair.loc[ix, "sample_rmse_delta_db"]
            tables["gnn_error_change"].append(dict(split=SPLITS[split], group=name, n=len(change),
                improved_n=int(change.lt(0).sum()), worsened_n=int(change.gt(0).sum()), ties_n=int(change.eq(0).sum()),
                avg_sample_rmse_delta_db=change.mean(), rmse_old_db=np.sqrt(np.mean(a[ix]**2)),
                rmse_new_db=np.sqrt(np.mean(b[ix]**2))))
        if split == "val":
            old_mlp = frames["mlp", "old"]
            new_mlp = frames["mlp", "abc"].iloc[historical]
            boot = bootstrap(old_mlp, new_mlp, a, b)
            path_scores, path = path_comparison(frame, hz, old_true, old_pred, new_pred[historical])
            cases.update(frame=frame, hz=hz, true=old_true, old_pred=old_pred, new_pred=new_pred[historical],
                         full_hz=full_hz, full_true=old_full, old_mlp=old_mlp, new_mlp=new_mlp)

    tables = {key: pd.DataFrame(rows) for key, rows in tables.items()}
    tables["historical_validation_bootstrap"] = boot
    tables["path_high_error_comparison"] = path_scores
    tables["path_paired_uid_errors"] = path
    tables["gnn_paired_uid_errors"] = pd.concat(paired_samples, ignore_index=True)
    tables["training_budget_comparison"] = pd.DataFrame([
        {k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in metadata.values()
    ])
    mlp_keys = ["accuracy", "macro_f1", "top_2", "top_3", "macro_precision", "macro_recall", "cross_entropy"]
    gnn_keys = ["rmse_db", "mae_db", "median_abs_db", "sample_rmse_p95_db", "max_abs_db"]
    hist = []
    for kind, metrics in (("mlp", mlp_keys), ("gnn", gnn_keys)):
        comparison = paired_table(tables[f"{kind}_overall"], ["split", "n"], metrics)
        rows = []
        for row in comparison.to_dict("records"):
            for metric in metrics:
                rows.append(dict(kind=kind, split=row["split"], n=row["n"], metric=metric,
                    old=row[f"{metric}_old"], abc=row[f"{metric}_new"], delta=row[f"{metric}_delta"],
                    improvement_pct=row.get(f"{metric}_improvement_pct")))
        hist.extend(rows)
        scoped = tables[f"{kind}_groups"]
        for group in ("numeric_op_pass", "core_target", "extended_target"):
            selection = scoped[scoped.group.eq(group)]
            group_metrics = metrics + (["band_10_40_rmse_db"] if kind == "gnn" else [])
            tables[f"{kind}_{group}_comparison"] = paired_table(selection, ["split", "value", "n"], group_metrics)
    paired = pd.DataFrame(hist)
    tables["baseline_comparison"] = paired
    for split in SPLITS.values():
        tables[f"historical_{split}_comparison"] = paired[paired.split.eq(split)]
    tables["mlp_topology_comparison"] = paired_table(tables["mlp_topology"], ["split", "topology", "n"],
                                                    ["precision", "recall", "f1", "top_2", "top_3"])
    gnn_top = tables["gnn_groups"].query("group == 'topology'").rename(columns={"value": "topology"})
    tables["gnn_topology_comparison"] = paired_table(gnn_top, ["split", "topology", "n"], gnn_keys)
    tables["gnn_frequency_band_comparison"] = paired_table(tables["gnn_bands"],
        ["split", "band", "topology", "n", "points", "first_hz", "last_hz"], gnn_keys)
    tables["mlp_sd_rc_comparison"] = paired_table(tables["mlp_sd_rc"], ["split", "source", "predicted", "source_n"],
                                                  ["confused_n", "confused_rate", "top2_true_rate", "confidence_mean"])
    figures = out / "figures"
    plot_training(figures, metadata, histories)
    tables["mlp_sd_rc_representative_cases"] = plot_classification(figures, cases["old_mlp"], cases["new_mlp"],
        cases["full_hz"], cases["full_true"], tables["mlp_topology"])
    plot_regression(figures, cases["frame"], cases["hz"], cases["true"], cases["old_pred"], cases["new_pred"], tables, path)
    for key, table in tables.items():
        table.to_csv(out / "tables" / f"{key}.csv", index=False)
    lock = old.jread(ROOT / "configs/dataset_4abc.lock.json")
    for field, filename in [("manifest_sha256", "manifest.json"), ("split_sha256", "data_splits.npz"),
                            ("splits_csv_sha256", "splits.csv")]:
        require(lock[field] == old.sha(ROOT / "dataset_4abc" / filename), f"Frozen release changed: {filename}")
    write_json(out / "run_metadata.json", dict(
        runs=list(metadata.values()), dataset_lock=lock, path_flags_source=relative(PATH_FLAGS),
        path_flags_sha256=old.sha(PATH_FLAGS), analysis_script=relative(Path(__file__)),
        historical_uid_alignment={"train": 16000, "validation": 2000, "development_test": 2000,
                                  "equal_evaluation_labels": True, "equal_truth_200_and_1201": True},
        bootstrap=dict(seed=42, n=2000, interval="paired percentile 95% on fixed validation UIDs"),
        gnn_execution=old.jread(out / "gnn_execution.json") if (out / "gnn_execution.json").exists() else None,
    ))
    write_json(out / "analysis_summary.json", dict(
        acceptance="PASS_WITH_WARNINGS", completed={"step_3a": True, "step_3b": True},
        mlp=json.loads(tables["mlp_overall"].to_json(orient="records", double_precision=15)),
        gnn=json.loads(tables["gnn_overall"].to_json(orient="records", double_precision=15)),
        paired=json.loads(paired.to_json(orient="records", double_precision=15)),
        bootstrap=boot.to_dict("records"), path=path_scores.to_dict("records"),
    ))
    report(out, tables, metadata)
    return tables, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlp-run", type=Path, required=True)
    parser.add_argument("--gnn-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    paths = {("mlp", "abc"): args.mlp_run, ("gnn", "abc"): args.gnn_run,
             **{(kind, "old"): path for kind, path in HISTORY.items()}}
    analyze(paths, args.output)


if __name__ == "__main__":
    main()
