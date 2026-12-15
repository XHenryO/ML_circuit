"""Physical CTLE evaluation on frozen, unshuffled splits. No training or fitting."""

import numpy as np
import pandas as pd
from prepare_dataset import CLASSES, old, require
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, r2_score
from train.inputs import check_raw
from utils.data_utils import scale

from evaluation.plots import classification_plots, regression_plots

GROUPS = ["topology", "stage", "sampling_group", "numeric_op_pass"]
FIELDS = [
    "uid",
    "sample_id",
    "global_row",
    "merged_row",
    "position",
    "label",
    *GROUPS,
    "peak_tie_review",
]
NAMES = np.array(sorted(CLASSES, key=CLASSES.get))
BANDS = {
    "all": (0, np.inf),
    "1-60": (1, 60),
    "5-60": (5, 60),
    "10-40": (10, 40),
    "20-35": (20, 35),
    "35-60": (35, 60),
}
LIMITS = (0.1, 0.25, 0.5, 1, 2)


def group_table(samples, fields, score, small):
    records = []
    for key in fields:
        for value, block in samples.groupby(key, observed=True, sort=True):
            records.append(
                dict(
                    group=key,
                    value=value,
                    n=len(block),
                    small_group=len(block) < small,
                    **score(block.index.to_numpy()),
                )
            )
    return pd.DataFrame(records)


def evaluate_mlp(out, rows, logits, labels, cfg):
    y = labels.numpy()
    require(np.array_equal(y, rows.label), "MLP row order mismatch")
    p = logits.softmax(dim=1).numpy()
    rank = np.argsort(-logits.numpy(), axis=1, kind="stable")
    pred = rank[:, 0]
    ids = np.arange(len(NAMES))
    samples = rows[FIELDS].copy()
    samples["true_topology"] = NAMES[y]
    samples["predicted_topology"] = NAMES[pred]
    samples["correct"] = y == pred
    for i, name in enumerate(NAMES):
        samples[f"p_{name}"] = p[:, i]
        samples[f"rank_{i + 1}"] = NAMES[rank[:, i]]
    samples.to_csv(out / "predictions.csv", index=False)

    def score(ix):
        true, guess = y[ix], pred[ix]
        precision, recall, f1, _ = precision_recall_fscore_support(
            true, guess, labels=ids, average="macro", zero_division=0
        )
        weighted = precision_recall_fscore_support(
            true, guess, labels=ids, average="weighted", zero_division=0
        )[2]
        top = {f"top_{k}": float((rank[ix, :k] == true[:, None]).any(1).mean()) for k in (1, 2, 3)}
        return dict(
            **top,
            macro_precision=float(precision),
            macro_recall=float(recall),
            macro_f1=float(f1),
            weighted_f1=float(weighted),
        )

    overall = score(np.arange(len(y)))
    per_class = pd.DataFrame(
        dict(
            zip(
                ["precision", "recall", "f1", "n"],
                precision_recall_fscore_support(y, pred, labels=ids, zero_division=0),
                strict=True,
            )
        ),
        index=NAMES,
    )
    per_class.to_csv(out / "per_topology.csv", index_label="topology")
    groups = group_table(samples, GROUPS, score, cfg["small_group_n"])
    groups.to_csv(out / "groups.csv", index=False)
    matrices = {}
    for file, norm in [("confusion", None), ("confusion_normalized", "true")]:
        cm = confusion_matrix(y, pred, labels=ids, normalize=norm)
        matrices[file] = pd.DataFrame(cm, index=NAMES, columns=NAMES)
        matrices[file].to_csv(out / f"{file}.csv", index_label="true_topology")
    classification_plots(out, overall, per_class, groups, matrices)
    pd.Series(overall, name="value").to_csv(out / "classification_scores.csv", index_label="metric")
    return dict(n=len(y), **overall)


def circuit_metrics(hz, mag):
    """Step 2 stage4a_joint_analysis.metrics: argmax then first post-peak -3 dB crossing."""
    ix = mag.argmax(1)
    peak = mag[np.arange(len(ix)), ix]
    location = np.where(
        ix == 0, "lower_boundary", np.where(ix == len(hz) - 1, "upper_boundary", "interior")
    )
    crossing = np.full(len(ix), np.nan)
    lower = np.full(len(ix), np.nan)
    logf = np.log10(hz)
    for i, (row, j, target) in enumerate(zip(mag, ix, peak - 3, strict=True)):
        left = np.flatnonzero(row[:j] <= target)
        if len(left):
            k = left[-1]
            frac = (target - row[k]) / (row[k + 1] - row[k])
            lower[i] = 10 ** (logf[k] + frac * (logf[k + 1] - logf[k]))
        below = np.flatnonzero(row[j + 1 :] <= target)
        if len(below):
            k = j + 1 + below[0]
            frac = (target - row[k - 1]) / (row[k] - row[k - 1])
            crossing[i] = 10 ** (logf[k - 1] + frac * (logf[k] - logf[k - 1]))
    status = np.where(
        np.isfinite(crossing),
        "crossed",
        np.where(ix == len(hz) - 1, "peak_at_upper_boundary", "not_reached"),
    )
    return pd.DataFrame(
        dict(
            lf_gain_db=mag[:, 0],
            peak_gain_db=peak,
            peaking_db=peak - mag[:, 0],
            peak_frequency_ghz=hz[ix] / 1e9,
            peak_location=location,
            post_3db_ghz=crossing / 1e9,
            lower_3db_ghz=lower / 1e9,
            bandwidth_3db_ghz=(crossing - lower) / 1e9,
            post_3db_width_ghz=(crossing - hz[ix]) / 1e9,
            crossing_status=status,
        )
    )


def compare_circuit(hz, true, pred):
    a, b = circuit_metrics(hz, true), circuit_metrics(hz, pred)
    values = pd.concat([a.add_prefix("true_"), b.add_prefix("pred_")], axis=1)
    for key in a.select_dtypes("number"):
        values[key + "_error"] = b[key] - a[key]
    inside = (a.peak_location == "interior") & (b.peak_location == "interior")
    values["interior_peak_frequency_ghz_error"] = values.peak_frequency_ghz_error.where(inside)
    values["both_crossed"] = a.post_3db_ghz.notna() & b.post_3db_ghz.notna()
    return values


def summary_stats(delta):
    abs_error = np.abs(delta)
    rmse = np.sqrt(np.mean(delta**2, axis=1))
    return dict(
        rmse_db=float(np.sqrt(np.mean(delta**2))),
        mae_db=float(abs_error.mean()),
        max_abs_db=float(abs_error.max()),
        mean_sample_rmse_db=float(rmse.mean()),
        **{f"sample_rmse_p{q}_db": float(np.percentile(rmse, q)) for q in [50, 90, 95, 99]},
        **{f"fraction_rmse_le_{v}_db": float(np.mean(rmse <= v)) for v in LIMITS},
    )


def sample_stats(delta):
    return pd.DataFrame(
        dict(
            rmse_db=np.sqrt(np.mean(delta**2, axis=1)),
            mae_db=np.abs(delta).mean(1),
            max_abs_db=np.abs(delta).max(1),
        )
    )


def physical_rows(root, rows):
    """Gather raw full-grid ground truth and SI design strings by UID and topology-local row."""
    full = None
    params = []
    for t, group in rows.groupby("topology"):
        for file in ("ac_response.npz", "dataset.csv", "design.json"):
            check_raw(root, f"{t}/{file}")
        local = group.merged_row.to_numpy()
        with np.load(root / t / "ac_response.npz") as z:
            if full is None:
                f = z["frequency"]
                full = np.empty((len(rows), len(f)))
            require(
                np.array_equal(z["frequency"], f)
                and np.array_equal(z["sample_ids"][local], group.uid),
                f"{t} raw UID mismatch",
            )
            full[group.index] = z["magnitude_db"][local]
        names = old.jread(root / t / "design.json")["order"]
        table = old.read_csv(root / t / "dataset.csv").iloc[local]
        require(np.array_equal(table.uid, group.uid), "parameter UID mismatch")
        block = table[names].copy()
        block.index = group.index
        params.append(block)
    return f, full, pd.concat(params).sort_index()


def magnitude(values, mode, n):
    if mode == "complex":
        amplitude = np.hypot(values[:, :n], values[:, n:])
        require(np.all(amplitude > 0), "undefined dB for a zero complex amplitude")
        return 20 * np.log10(amplitude)
    return values[:, :n]


def evaluate_gnn(out, rows, pred, target, scalers, meta, root, cfg):
    hz = np.asarray(meta["frequency_hz"])
    indices = np.asarray(meta["indices"])
    full_hz, full, params = physical_rows(root, rows)
    mode = cfg["gnn"]["mode"]
    physical = scale(pred.numpy(), scalers, inverse=True)
    require(np.isfinite(physical).all(), "nonfinite inverse transform")
    predicted = magnitude(physical, mode, len(hz))
    # Prefer original float64 truth to avoid changing argmax on nearly flat curves.
    true = full[:, indices]
    target_physical = scale(target.numpy(), scalers, inverse=True)
    if mode != "complex":
        recovered = magnitude(target_physical, mode, len(hz))
        require(np.allclose(recovered, true, rtol=2e-6, atol=2e-5), "target/scaler mismatch")
    delta = predicted - true
    stats = summary_stats(delta)
    samples = pd.concat(
        [rows[FIELDS], params, sample_stats(delta), compare_circuit(hz, true, predicted)], axis=1
    )
    samples["prediction_row"] = np.arange(len(rows))
    samples["max_abs_hz"] = hz[np.abs(delta).argmax(1)]
    payload = dict(
        uid=rows.uid.to_numpy(str),
        prediction_row=samples.prediction_row.to_numpy(),
        merged_row=rows.merged_row.to_numpy(),
        frequency_hz=hz,
        indices=indices,
        true_db=true,
        predicted_db=predicted,
        physical_output=physical,
        target_from_pt=target_physical,
    )
    frequency = pd.DataFrame(
        dict(
            index=indices,
            frequency_hz=hz,
            rmse_db=np.sqrt((delta**2).mean(0)),
            mae_db=np.abs(delta).mean(0),
            r2=r2_score(true, predicted, multioutput="raw_values"),
        )
    )
    frequency.to_csv(out / "frequency.csv", index=False)
    bands = []
    for name, (lo, hi) in BANDS.items():
        active = (hz >= lo * 1e9) & (hz <= hi * 1e9)
        if active.any():
            part = delta[:, active]
            samples[f"rmse_db_{name}"] = np.sqrt(np.mean(part**2, axis=1))
            bands.append(
                dict(
                    band=name,
                    n=len(rows),
                    points=int(active.sum()),
                    first_hz=hz[active][0],
                    last_hz=hz[active][-1],
                    **summary_stats(part),
                )
            )
        else:
            bands.append(dict(band=name, n=0, points=0))
    bands = pd.DataFrame(bands)
    bands.to_csv(out / "bands.csv", index=False)
    # Fixed strata use the full true response, never predicted values.
    reference = circuit_metrics(full_hz, full)
    samples["peak_region"] = reference.peak_location
    for field, cuts in {
        "peak_frequency_ghz": [0.1, 1, 5, 10, 20, 30, 35, 40, 48, 60],
        "peaking_db": [1, 3, 6, 10, 15, 20],
        "peak_gain_db": [-10, -5, 0, 5, 10, 15, 20],
    }.items():
        samples[field + "_bin"] = pd.cut(reference[field], [-np.inf, *cuts, np.inf], right=False)
    group_keys = [
        *GROUPS,
        "peak_region",
        "peak_frequency_ghz_bin",
        "peaking_db_bin",
        "peak_gain_db_bin",
    ]

    def score(ix):
        return dict(
            **summary_stats(delta[ix]),
            **{
                k: float(np.sqrt(np.mean(samples.loc[ix, k] ** 2)))
                for k in samples
                if k.startswith("rmse_db_") and k != "rmse_db_all"
            },
        )

    groups = group_table(samples, group_keys, score, cfg["small_group_n"])
    groups.to_csv(out / "groups.csv", index=False)
    samples.to_csv(out / "predictions.csv", index=False)
    errors = samples.filter(regex="_error$")
    pd.DataFrame(
        dict(
            n=errors.count(),
            bias=errors.mean(),
            mae=errors.abs().mean(),
            rmse=np.sqrt(errors.pow(2).mean()),
        )
    ).to_csv(out / "circuit_errors.csv", index_label="metric")
    comparisons = [dict(comparison="direct", points=len(hz), **stats)]
    # No extrapolation outside the actual prediction band.
    if len(hz) < len(full_hz) and np.array_equal(hz[[0, -1]], full_hz[[0, -1]]):
        payload["full_hz"] = full_hz
        payload["full_true_db"] = full
        for key, values in [("prediction_interpolated", predicted), ("truth_interpolated", true)]:
            rebuilt = np.stack([np.interp(np.log10(full_hz), np.log10(hz), v) for v in values])
            payload[key + "_db"] = rebuilt
            comparisons.append(
                dict(comparison=key, points=len(full_hz), **summary_stats(rebuilt - full))
            )
            pd.concat(
                [
                    rows[["uid"]],
                    sample_stats(rebuilt - full),
                    compare_circuit(full_hz, full, rebuilt),
                ],
                axis=1,
            ).to_csv(out / f"{key}.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "grid_comparison.csv", index=False)
    np.savez_compressed(out / "responses.npz", **payload)
    regression_plots(out, samples, frequency, bands, hz, true, predicted)
    return dict(
        n=len(rows),
        points=len(hz),
        **stats,
        both_crossed=int(samples.both_crossed.sum()),
        mean_frequency_r2=float(frequency.r2.mean()),
    )
