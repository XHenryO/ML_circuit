"""Summarize validation artifacts without loading a model or evaluating a split."""

import itertools
from math import ceil

import numpy as np
import pandas as pd
from prepare_dataset import CLASSES, ROOT, old, require
from preprocess import fingerprint
from train.inputs import subset_positions

from evaluation.plots import chart

SEEDS = ["subset_seed", "training_seed"]
SIZE = "per_topology"
GROUP = ["topology", "sampling_group"]
LEVELS = {n: f"LC-{i:02d}" for i, n in enumerate([500, 1000, 2000, 3000, 4000], 1)}


def overview(run, key, result, cfg):
    seed, training_seed, size = key
    history = pd.read_csv(run / "training_history.csv").set_index("epoch")
    best = result["best_epoch"]
    require(
        history.index.tolist() == list(range(1, len(history) + 1)) and best in history.index,
        f"Incomplete epoch history: {run}",
    )
    count = result["training_count"]
    require(
        count == size * len(CLASSES) and result["val"]["n"] == 2000,
        f"Unexpected sample count: {run}",
    )
    ident = old.jread(run / "identity.json")
    samples = pd.read_csv(run / "samples.csv", usecols=["split", "numeric_op_pass"])
    train_op = samples.loc[samples.split == "train", "numeric_op_pass"]
    require(len(train_op) == count and train_op.notna().all(), f"Missing OP flags: {run}")
    # curve_inputs checks n_samples_seen_ for every column. One update per non-dropped batch.
    return dict(
        run=run.name,
        level=LEVELS.get(size, "custom"),
        per_topology=size,
        subset_seed=seed,
        training_seed=training_seed,
        training_count=count,
        train_op_rate=train_op.mean(),
        scaler_fit_n=count,
        train_uid_sha=ident["uid_sha"]["train"],
        val_uid_sha=ident["uid_sha"]["val"],
        scaler_stats_sha=ident["scaler_stats_sha"],
        best_epoch=best,
        epochs_completed=len(history),
        optimizer_updates=len(history) * ceil(count / cfg["training"]["batch_size"]),
        **history.loc[best].filter(regex="^train_").to_dict(),
        val_loss=result["val"]["loss"],
        **result["val"],
    )


def selections(cfg):
    path = ROOT / cfg["dataset_root"] / "splits.csv"
    rows = pd.read_csv(path)
    train, val, test = [
        rows.loc[rows.split == k].sort_values("position").reset_index(drop=True)
        for k in ("train", "val", "test")
    ]
    require(
        rows.uid.is_unique and (len(train), len(val), len(test)) == (16000, 2000, 2000),
        "Unexpected reference split",
    )
    expected = {}
    for seed in cfg["curve"]["subset_seeds"]:
        previous = set()
        for size in sorted(cfg["curve"]["per_topology"]):
            part = train.iloc[subset_positions(train, size, seed)]
            uids = set(part.uid)
            require(
                previous <= uids
                and len(uids) == 4 * size
                and part.topology.value_counts().to_dict() == dict.fromkeys(CLASSES, size),
                "Invalid nested selection",
            )
            expected[seed, size] = part
            previous = uids
    return old.sha(path), train, val, test, expected


def coverage(pool, part, val, keys, threshold):
    # Include combinations absent from a small subset or from validation.
    index = pd.concat([pool[keys], val[keys]]).drop_duplicates().set_index(keys).index
    train = part.groupby(keys).numeric_op_pass
    counts = pd.DataFrame(index=index)
    counts["train_n"] = train.size().reindex(index, fill_value=0)
    counts["train_op_rate"] = train.mean()
    counts["val_n"] = val.groupby(keys).size().reindex(index, fill_value=0)
    counts["small_group"] = (counts.train_n < threshold) | (counts.val_n < threshold)
    return counts.reset_index()


def classification(out, top):
    per = pd.read_csv(out / "per_topology.csv")
    per = per.merge(top[["topology", "n", "top_2"]], on=["topology", "n"], validate="1:1")
    require(len(per) == len(CLASSES), "Inconsistent class counts")
    matrix = pd.read_csv(out / "confusion.csv", index_col=0).loc[list(CLASSES), list(CLASSES)]
    errors = matrix.to_numpy().sum() - np.trace(matrix.to_numpy())
    sd, rc = "SD-CTLE", "CTLE-RC"
    a, b = matrix.loc[sd, rc], matrix.loc[rc, sd]
    acc = per.set_index("topology").top_2
    pair = {
        "sd_to_rc_count": a,
        "rc_to_sd_count": b,
        "sd_to_rc_rate": a / matrix.loc[sd].sum(),
        "rc_to_sd_rate": b / matrix.loc[rc].sum(),
        "errors": errors,
        "pair_error_share": (a + b) / errors if errors else np.nan,
        "sd_top_2": acc[sd],
        "rc_top_2": acc[rc],
    }
    return {"topology": per, "confusion": pd.DataFrame([pair])}


def regression(out, top, counts, val):
    bands = pd.read_csv(out / "bands.csv")
    # groups.csv already measures each topology on the evaluator's actual frequency grid.
    band_rows = []
    for row in bands.itertuples():
        col = "rmse_db" if row.band == "all" else f"rmse_db_{row.band}"
        band_rows.append(
            top[["topology", "n", col]]
            .rename(columns={col: "rmse_db"})
            .assign(band=row.band, points=row.points, first_hz=row.first_hz, last_hz=row.last_hz)
        )
    cols = ["rmse_db", "rmse_db_5-60", "rmse_db_10-40"]
    pred = pd.read_csv(out / "predictions.csv", usecols=["uid", *GROUP, *cols])
    require(pred.uid.tolist() == val.uid.tolist(), "Unexpected validation order")
    # Equal number of frequency points per sample within a band.
    grouped = pred.groupby(GROUP)
    joint = grouped[cols].agg(lambda x: np.sqrt(np.mean(np.square(x.to_numpy()))))
    joint["sample_rmse_p95_db"] = grouped.rmse_db.quantile(0.95)
    joint["observed"] = grouped.size()
    groups = counts.merge(joint.reset_index(), on=GROUP, how="left", validate="1:1")
    require(groups.observed.fillna(0).eq(groups.val_n).all(), "Group count mismatch")
    fields = ["topology", "band", "n", "points", "first_hz", "last_hz", "rmse_db"]
    band_rows.append(bands.assign(topology="Overall")[fields])
    circuit = pd.read_csv(out / "circuit_errors.csv").rename(columns={"metric": "circuit_metric"})
    return {
        "topology": top,
        "band": pd.concat(band_rows, ignore_index=True)[fields],
        "group": groups.drop(columns="observed"),
        "circuit": circuit,
    }


def details(parent, records, cfg, kind):
    split_sha, pool, val, test, expected = selections(cfg)
    pieces = {}
    for rec in records:
        run = parent / rec["run"]
        ident = old.jread(run / "identity.json")
        require(ident["splits_csv"] == split_sha, f"Split changed: {run}")
        part = expected[rec["subset_seed"], rec[SIZE]]
        saved = pd.read_csv(run / "samples.csv", usecols=["split", "uid"])
        for split, ref in [("train", part), ("val", val), ("test", test)]:
            ids = saved.loc[saved.split == split, "uid"].tolist()
            require(
                ids == ref.uid.tolist() and fingerprint(ids) == ident["uid_sha"][split],
                f"Unexpected {split} UIDs: {run}",
            )
        out = run / "validation"
        groups = pd.read_csv(out / "groups.csv")
        top = (
            groups.loc[groups.group == "topology"]
            .drop(columns="group")
            .rename(columns={"value": "topology"})
        )
        require(
            top.set_index("topology").n.to_dict() == val.topology.value_counts().to_dict(),
            f"Invalid topology counts: {run}",
        )
        threshold = cfg["small_group_n"]
        if kind == "mlp":
            tables = classification(out, top)
        else:
            tables = regression(out, top, coverage(pool, part, val, GROUP, threshold), val)
        tables["coverage"] = coverage(pool, part, val, [*GROUP, "stage"], threshold)
        for name, frame in tables.items():
            pieces.setdefault(name, []).append(
                frame.assign(**{k: rec[k] for k in ["run", SIZE, *SEEDS]})
            )
    return {name: pd.concat(frames, ignore_index=True) for name, frames in pieces.items()}


DIMENSIONS = {
    "learning": [],
    "topology": ["topology"],
    "confusion": [],
    "group": GROUP,
    "band": ["topology", "band"],
    "circuit": ["circuit_metric"],
    "coverage": [*GROUP, "stage"],
}


def measurements(name, frame):
    keys = [SIZE, *SEEDS, *DIMENSIONS[name]]
    metrics = [k for k in frame.select_dtypes(include="number") if k not in keys]
    return frame.melt(
        id_vars=keys, value_vars=metrics, var_name="metric", value_name="value"
    ).assign(scope=name)


def marginal(values, kind, sizes):
    if kind == "mlp":
        keep = (
            (values.scope == "learning") & values.metric.isin(["top_1", "top_2", "macro_f1"])
        ) | ((values.scope == "topology") & (values.metric == "recall"))
        dims = ["topology"]
    else:
        keep = (
            (values.scope == "band")
            & (values.metric == "rmse_db")
            & values.band.isin(["all", "5-60", "10-40"])
        )
        dims = ["topology", "band"]
    keys = ["scope", "metric", *dims, *SEEDS]
    points = values.loc[keep, [*keys, SIZE, "value"]].copy()
    points["topology"] = points.topology.fillna("Overall")
    # Match only consecutive planned sizes, with the same two seeds.
    before = points.rename(columns={SIZE: "from_size", "value": "previous"})
    before[SIZE] = before.from_size.map(dict(itertools.pairwise(sizes)))
    paired = points.merge(before.dropna(subset=[SIZE]), on=[*keys, SIZE], validate="1:1")
    paired["added_total"] = len(CLASSES) * (paired[SIZE] - paired.from_size)
    paired["gain"] = (paired.value - paired.previous) * (1 if kind == "mlp" else -1)
    paired["gain_per_1000_total"] = 1000 * paired.gain / paired.added_total
    if kind == "gnn":
        paired["relative_decrease"] = paired.gain / paired.previous.replace(0, np.nan)
    return paired


def draw(parent, summary, kind, sizes):
    def panel(name, title, unit, series):
        with chart(parent, name, title, unit, "Training samples per topology") as ax:
            for label, data in series.items():
                data = data.set_index(SIZE).reindex(sizes).reset_index()
                (line,) = ax.plot(data[SIZE], data["mean"], "o-", label=label)
                repeated = data.dropna(subset=["std"])
                if not repeated.empty:
                    ax.errorbar(
                        repeated[SIZE],
                        repeated["mean"],
                        yerr=repeated["std"],
                        fmt="none",
                        color=line.get_color(),
                        capsize=4,
                    )
            ax.set_xticks(sizes)
            ax.legend()
            ax.set_title(
                title
                + "\n"
                + (
                    "Single run per size"
                    if summary["count"].max() == 1
                    else "Mean ± SD where n ≥ 2, single points otherwise"
                )
            )

    def series(scope, *metrics):
        return {m: summary[(summary.scope == scope) & (summary.metric == m)] for m in metrics}

    if kind == "mlp":
        panel(
            "learning_curve",
            "Training and validation",
            "Accuracy",
            series("learning", "train_accuracy", "top_1"),
        )
        panel("top_k", "Validation", "Accuracy", series("learning", "top_1", "top_2"))
        panel(
            "loss",
            "Best validation epoch",
            "Cross entropy",
            series("learning", "train_loss", "val_loss"),
        )
        panel("macro_f1", "Validation", "Macro F1", series("learning", "macro_f1"))
        recalls = series("topology", "recall")["recall"]
        panel(
            "recall",
            "Validation by topology",
            "Recall",
            {t: g for t, g in recalls.groupby("topology")},
        )
        panel(
            "confusion",
            "SD-CTLE and CTLE-RC",
            "Fraction",
            series("confusion", "sd_to_rc_rate", "rc_to_sd_rate", "pair_error_share"),
        )
    else:
        panel(
            "learning_curve",
            "Validation magnitude",
            "Error (dB)",
            series("learning", "rmse_db", "mae_db"),
        )
        bands = series("band", "rmse_db")["rmse_db"]
        for band in ["all", "5-60", "10-40"]:
            part = bands[(bands.band == band) & (bands.topology != "Overall")]
            title = "Full range" if band == "all" else band + " GHz"
            panel(
                "topology_" + band,
                title,
                "Validation RMSE (dB)",
                {t: g for t, g in part.groupby("topology")},
            )
        path = bands[bands.topology == "CTLE-Path"]
        panel(
            "path_bands",
            "CTLE-Path by band (GHz)",
            "Validation RMSE (dB)",
            {b: g for b, g in path.groupby("band")},
        )


def summarize(parent, cfg, kind, records):
    tables = {"learning": pd.DataFrame(records), **details(parent, records, cfg, kind)}
    for name, frame in tables.items():
        frame.to_csv(parent / f"{name}_curve.csv", index=False)
    values = pd.concat(
        [measurements(name, frame) for name, frame in tables.items()], ignore_index=True
    )
    dims = list(dict.fromkeys(d for name in tables for d in DIMENSIONS[name]))
    summary = (
        values.groupby(["scope", SIZE, *dims, "metric"], dropna=False)
        .value.agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )
    summary["single_run"] = summary["count"] == 1
    summary.to_csv(parent / "curve_summary.csv", index=False)
    sizes = sorted(cfg["curve"]["per_topology"])
    gains = marginal(values, kind, sizes)
    if not gains.empty:
        gains.to_csv(parent / "marginal_gain.csv", index=False)
    draw(parent, summary, kind, sizes)
