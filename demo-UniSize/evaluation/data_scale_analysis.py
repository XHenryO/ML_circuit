"""Read-only Step 2 comparison. Run from demo-UniSize with python -m evaluation.data_scale_analysis."""

import argparse
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_modules.unisize_dataset import CLASSES, limits
from evaluation.metrics import normalized, physical, relative, validation
from train.checkpoints import load
from train.inputs import Release
from utils.data_utils import scale
from utils.io_tools import (
    AB,
    ABC,
    ROOT,
    device_for,
    dump,
    read,
    require,
    runtime,
    settings,
    sha,
)

OLD = (
    ROOT
    / "results/unisize/UNISIZE-01/summary/run_20261220T023749Z_f18d1bdc/registry.json"
)
DEST = ROOT / "reports/step2_data_scale_analysis"
SPLITS = {"val": "validation", "test": "development_test"}
WEAK = {
    "CTLE-RC": ["rlf_ohm", "clf_f"],
    "CTLE-Path": ["ws_finger_m", "ls_m", "rmul_ohm"],
}
SEED, NBOOT = 20261220, 2000
MODELS = ["AB", "ABC"]
COLORS = ["#276191", "#C45524"]
VERSIONS = "AB = UNISIZE-01    /    ABC = UNISIZE-ABC-01"
META = [
    "uid",
    "topology",
    "split",
    "stage",
    "sampling_group",
    "numeric_op_pass",
    "core_target",
    "extended_target",
]


def relpath(p):
    return p.relative_to(ROOT).as_posix()


def csv(p):
    return pd.read_csv(p, float_precision="round_trip")


def audit_release(old, new):
    require(
        {k for k in old.cfg if old.cfg[k] != new.cfg[k]}
        == {"dataset_version", "dataset_root", "mlp_run", "experiment"},
        "configuration drift",
    )
    require(
        old.identity["input_scaler"]["sha"] != new.identity["input_scaler"]["sha"],
        "mixed scalers",
    )
    np.testing.assert_array_equal(old.hz, new.hz)
    np.testing.assert_array_equal(old.indices, new.indices)
    a, b = [d.rows.set_index("uid", verify_integrity=True) for d in (old, new)]
    require(
        set(a.index) == set(b.index[b.stage != "4C"])
        and len(a) == 20000
        and len(b) == 38000,
        "history coverage",
    )
    cols = [
        "topology",
        "stage",
        "label",
        "split",
        "source",
        "sample_id",
        "npz_row",
        "sampling_group",
        "numeric_op_pass",
        "response_exact_key",
    ]
    pd.testing.assert_frame_equal(a[cols], b.loc[a.index, cols])
    for t in CLASSES:
        names = old.blocks[t][0]["order"]
        x, y = [d.blocks[t][1].set_index("uid") for d in (old, new)]
        np.testing.assert_array_equal(x[names], y.loc[x.index, names])
        with (
            np.load(old.root / t / "ac_response.npz") as u,
            np.load(new.root / t / "ac_response.npz") as v,
        ):
            np.testing.assert_array_equal(u["frequency"], v["frequency"])
            np.testing.assert_array_equal(
                u["magnitude_db"],
                v["magnitude_db"][y.loc[x.index, "merged_row"].values],
            )
        require(
            y.loc[y.stage == "4C", "split"].value_counts().to_dict()
            == {"train": 3600, "val": 450, "test": 450},
            t,
        )
    return {
        "preserved_uids": len(a),
        "matching_source_split_label_full_ac_si": True,
        "counts": {
            d.cfg["experiment"]: d.rows.groupby(["topology", "stage", "split"])
            .size()
            .unstack()
            .reset_index()
            .to_dict("records")
            for d in (old, new)
        },
    }


def saved_predictions(r, ds, block, split, summary):
    folder = r / SPLITS[split]
    scores = read(folder / "metrics.json")
    require(
        scores["sha256"] == sha(r / "best.pt")
        and scores["n"] == len(ds)
        and scores["split"] == split
        and not scores["smoke"]
        and not scores["postprocess"]
        and scores["version"] == block.identity["version"]
        and scores["topology"] == block.topology,
        "evaluation identity",
    )
    for file in ("groups.csv", "high_error.csv", "r2.png", "recovery.png"):
        require((folder / file).stat().st_size > 0, file)
    frame = csv(folder / "predictions.csv")
    cols = ["uid", "topology", "split", "parameter_name"]
    require(
        len(frame) == len(ds) * len(block.names) and not frame.duplicated(cols).any(),
        "prediction coverage",
    )
    frame = frame.set_index(cols, verify_integrity=True)
    order = pd.MultiIndex.from_product(
        [ds.rows.uid, [block.topology], [split], block.names], names=cols
    )
    frame = frame.loc[order].reset_index()
    for col in META:
        np.testing.assert_array_equal(
            frame[col], np.repeat(ds.rows[col].values, len(block.names))
        )
    np.testing.assert_array_equal(frame.unit, np.tile(block.stats["units"], len(ds)))
    shape = ds.si.shape
    np.testing.assert_array_equal(frame.true_value_si.values.reshape(shape), ds.si)
    pred = frame.predicted_value_si.values.reshape(shape)
    require(np.isfinite(pred).all(), "nonfinite evaluation")
    np.testing.assert_array_equal(
        limits(pred, block.schema)[1]["out_of_range"].ravel(), frame.out_of_range_flag
    )
    metrics = normalized(ds.z, block.scaler.transform(pred), block.names)
    for metric in ("mse", "rmse", "mae", "r2"):
        np.testing.assert_allclose(
            [summary[split][metric], scores["normalized"][metric]],
            metrics[metric],
            rtol=1e-10,
            atol=1e-13,
        )
    return pred


@torch.inference_mode()
def infer(model, x, device):
    return torch.cat([model(z.to(device)).cpu() for z in x.split(256)]).double().numpy()


def experiment(data, t, path, device, tables, histories):
    cfg = data.cfg
    tag = "AB" if cfg["experiment"] == "UNISIZE-01" else "ABC"
    r = path.parent
    require(
        path.name == "best.pt"
        and r.parent == ROOT / "results/unisize" / cfg["experiment"] / t,
        "run path",
    )
    summary, env = read(r / "summary.json"), read(r / "runtime.json")
    block = data.topology(t)
    n = 4000 if tag == "AB" else 7600
    require(
        summary["complete"]
        and not summary["smoke"]
        and summary["epoch"] == 300
        and summary["train_n"] == block.stats["n"] == n
        and env["seed"] == 42 + CLASSES[t]
        and env["device"] == "cuda"
        and env["training_source"] == sha(ROOT / "train/baseline.py")
        and env["resume_sha"] is None,
        "incompatible training",
    )
    require((r / "figures/training.png").is_file(), "missing training figure")
    hist = csv(r / "history.csv")
    np.testing.assert_array_equal(hist.epoch, np.arange(1, 301))
    require(np.isfinite(hist.to_numpy()).all(), "invalid history")
    np.testing.assert_allclose(hist.train_rmse**2, hist.train_mse)
    np.testing.assert_allclose(hist.val_rmse**2, hist.val_mse)
    best = hist.loc[hist.val_mse.idxmin()]
    last = hist.iloc[-1]
    require(
        int(best.epoch) == summary["best_epoch"]
        and best.val_mse == summary["best_val_mse"],
        "best selection",
    )
    steps = len(
        DataLoader(
            block.sets["train"], batch_size=cfg["training"]["batch_size"], shuffle=False
        )
    )
    histories[t, tag] = hist.assign(updates=hist.epoch * steps)
    preds = {k: saved_predictions(r, block.sets[k], block, k, summary) for k in SPLITS}
    gaps = {}
    for name in ("best", "last"):
        model, state = load(r / (name + ".pt"), block, cfg, device, best=name == "best")
        epoch = int(best.epoch) if name == "best" else 300
        require(
            state["epoch"] == state["scheduler"]["last_epoch"] == epoch
            and state["best_epoch"] == int(best.epoch),
            "checkpoint epoch",
        )
        require(
            {int(s["step"]) for s in state["optimizer"]["state"].values()}
            == {steps * epoch},
            "Adam steps",
        )
        pd.testing.assert_frame_equal(
            pd.DataFrame(state["history"]), hist.iloc[:epoch], check_exact=True
        )
        if name == "best":
            best_model = model
        for k in ("train", "val"):
            ds = block.sets[k]
            z = infer(model, ds.tensors[0], device)
            gaps[name + "_" + k + "_eval"] = float(np.mean((z - ds.z) ** 2))
            if name == "best" and k == "val":
                np.testing.assert_allclose(
                    z, block.scaler.transform(preds[k]), rtol=1e-4, atol=3e-5
                )
        gaps[name + "_eval_gap"] = gaps[name + "_val_eval"] - gaps[name + "_train_eval"]
    key = {"topology": t, "model": tag, "experiment": cfg["experiment"], "run": r.name}
    tables["experiment_identity"].append(
        dict(
            **key,
            path=relpath(r),
            version=cfg["dataset_version"],
            smoke=summary["smoke"],
            complete=summary["complete"],
            train_n=n,
            seed=env["seed"],
            manifest=data.identity["signature"]["manifest_sha"],
            split_sha=data.identity["signature"]["split_sha"],
            input_scaler_sha=data.identity["input_scaler"]["sha"],
            output_scaler_sha=block.identity["parameter_scaler_sha"],
            train_uid_sha=block.stats["uid_sha"],
            best_sha=sha(path),
            last_sha=sha(r / "last.pt"),
            history_sha=sha(r / "history.csv"),
            identity_sha=sha(r / "identity.json"),
            config_sha=sha(r / "config.yaml"),
            training_sha=env["training_source"],
            best_epoch=int(best.epoch),
        )
    )
    tail = hist.val_mse.tail(50)
    tables["training_summary"].append(
        dict(
            **key,
            best_epoch=int(best.epoch),
            best_lr=best.lr,
            best_val_mse=best.val_mse,
            best_val_rmse=best.val_rmse,
            best_train_mse=best.train_mse,
            best_train_rmse=best.train_rmse,
            final_val_mse=last.val_mse,
            final_val_rmse=last.val_rmse,
            final_train_mse=last.train_mse,
            final_train_rmse=last.train_rmse,
            train_drop=best.train_mse - last.train_mse,
            val_rise=last.val_mse - best.val_mse,
            gap_best=best.val_mse - best.train_mse,
            gap_final=last.val_mse - last.train_mse,
            rebound_pct=100 * (last.val_mse / best.val_mse - 1),
            late_rebound_pct=100 * (tail.tail(20).mean() / best.val_mse - 1),
            train_reduction_pct=100 * (1 - last.train_mse / best.train_mse),
            post_best_fraction_pct=100 * (300 - best.epoch) / 300,
            train_last20=hist.train_mse.tail(20).mean(),
            val_last20=tail.tail(20).mean(),
            val_last50=tail.mean(),
            std_last50=tail.std(ddof=0),
            range_last50=tail.max() - tail.min(),
            slope_last50=np.polyfit(np.arange(50), tail, 1)[0],
            late_10_vs_first10=tail.tail(10).mean() - tail.head(10).mean(),
            **gaps,
        )
    )
    tables["training_budget_comparison"].append(
        dict(
            **key,
            epochs=len(hist),
            train_n=n,
            batch_size=32,
            batches=steps,
            updates=steps * len(hist),
            best_updates=steps * int(best.epoch),
            epoch_seconds=hist.epoch_seconds.mean(),
            seconds=hist.epoch_seconds.sum(),
            # Approximate end-to-end times on the original workstation, including saves.
            start_utc=datetime.fromtimestamp(
                (r / "config.yaml").stat().st_mtime, UTC
            ).isoformat(),
            end_utc=datetime.fromtimestamp(
                (r / "summary.json").stat().st_mtime, UTC
            ).isoformat(),
            wall_seconds=(r / "summary.json").stat().st_mtime
            - (r / "config.yaml").stat().st_mtime,
            hardware=env["hardware"],
            torch=env["packages"]["torch"],
            cuda=env["cuda"],
        )
    )
    return block, best_model, preds


def r2(y, p):
    den = np.sum((y - y.mean(0)) ** 2, axis=0)
    return 1 - np.divide(
        np.sum((p - y) ** 2, axis=0), den, out=np.full_like(den, np.nan), where=den > 0
    )


def common(y, p, ref):
    e = (p - y) / ref.scaler.scale_
    mse = float(np.mean(e**2))
    re = relative(y, p, np.maximum(abs(ref.scaler.mean_), ref.scaler.scale_))
    flags = limits(p, ref.schema)[1]
    rr = r2(y, p) if len(y) > 1 else np.array([np.nan])
    return {
        "common_mse": mse,
        "common_rmse": mse**0.5,
        "common_mae": np.mean(abs(e)),
        "macro_r2": np.nanmean(rr) if np.isfinite(rr).any() else np.nan,
        "mean_re": np.nanmean(re),
        "median_re": np.nanmedian(re),
        "p90_re": np.nanpercentile(re, 90),
        "oob": flags["out_of_range"].mean(),
        "outside_sampling": flags["outside_sampling"].mean(),
        "any_oob": flags["out_of_range"].any(axis=1).mean(),
        "negative": flags["negative"].mean(),
    }


def paired(a, b):
    result = {}
    for k, u in a.items():
        v = b[k]
        if isinstance(u, str) or u is None or v is None:
            continue
        result.update({"old_" + k: u, "new_" + k: v, "delta_" + k: v - u})
        if k not in ("r2", "macro_r2", "undefined_re"):
            result["relative_change_" + k] = (v - u) / u if u else np.nan
    return result


def parameter_scores(block, y, p):
    re = relative(y, p, np.maximum(abs(block.scaler.mean_), block.scaler.scale_))
    stats = physical(y, p, re, block.schema)
    flags = limits(p, block.schema)[1]
    for j, name in enumerate(block.names):
        stats[name]["oob"] = float(flags["out_of_range"][:, j].mean())
        stats[name]["outside_sampling"] = float(flags["outside_sampling"][:, j].mean())
        stats[name]["common_rmse"] = stats[name]["rmse"] / block.scaler.scale_[j]
    return stats


def bootstrap(y, p, q, block, seed):
    # A multinomial count per UID is equivalent to drawing rows with replacement.
    # All response dimensions, both predictions and re-centred R² share the same counts.
    n = len(y)
    w = (
        np.random.default_rng(seed)
        .multinomial(n, np.full(n, 1 / n), size=NBOOT)
        .astype(float)
        / n
    )
    z = (y - block.scaler.mean_) / block.scaler.scale_
    var = w @ (z * z) - (w @ z) ** 2
    require((var > 0).all(), "undefined bootstrap variance")
    a, b = [(v - y) / block.scaler.scale_ for v in (p, q)]
    da = w @ (a * a)
    db = w @ (b * b)
    dr = (da - db) / var
    draws = {
        "common_rmse": np.sqrt(db.mean(1)) - np.sqrt(da.mean(1)),
        "common_mae": w @ (abs(b) - abs(a)).mean(1),
        "macro_r2": dr.mean(1),
        **{name: dr[:, j] for j, name in enumerate(block.names)},
    }
    delta = paired(common(y, p, block), common(y, q, block))
    rdiff = r2(y, q) - r2(y, p)
    for name, values in draws.items():
        low, high = np.percentile(values, [2.5, 97.5])
        param = name in block.names
        point = rdiff[block.names.index(name)] if param else delta["delta_" + name]
        yield {
            "metric": "r2" if param else name,
            "parameter": name if param else "",
            "seed": seed,
            "repeats": NBOOT,
            "delta": point,
            "lo95": low,
            "hi95": high,
            "excludes_zero": bool(low > 0 or high < 0),
        }


def distribution(y, p, train_mean):
    a = pd.Series(y)
    b = pd.Series(p)
    baseline = np.mean((y - train_mean) ** 2)
    return {
        "true_mean": y.mean(),
        "true_std": y.std(),
        "pred_mean": p.mean(),
        "pred_std": p.std(),
        "train_mean": train_mean,
        "std_ratio": p.std() / y.std(),
        "pearson": a.corr(b),
        "spearman": a.rank().corr(b.rank()),
        "pred_bias_in_true_sd": (p.mean() - y.mean()) / y.std(),
        "mean_predictor_rmse": baseline**0.5,
        "mean_predictor_r2": 1 - baseline / y.var(),
        "mse_gain_vs_mean": 1 - np.mean((y - p) ** 2) / baseline,
    }


def compare_pair(meta, y, p, q, old, new, split, cohort, tables):
    t = old.topology
    key = {"topology": t, "split": split, "cohort": cohort}
    n = len(meta)
    require(
        n == (500 if cohort == "AB" else 450) and meta.uid.is_unique,
        "paired sample count",
    )
    seed = SEED + 100 * CLASSES[t] + 10 * (split == "test") + (cohort == "4C")
    for row in bootstrap(y, p, q, old, seed):
        tables["bootstrap_intervals"].append(dict(**key, n=n, **row))
    ps, qs = [parameter_scores(old, y, v) for v in (p, q)]
    for j, name in enumerate(old.names):
        sub = dict(**key, parameter=name, unit=old.stats["units"][j])
        tables["per_parameter_comparison"].append(
            dict(**sub, n=n, **paired(ps[name], qs[name]))
        )
        if cohort == "AB" and split == "val":
            for tag, block, v in zip(MODELS, (old, new), (p, q), strict=True):
                tables["weak_parameter_analysis"].append(
                    dict(
                        **sub,
                        model=tag,
                        focus=name in WEAK.get(t, []),
                        r2=ps[name]["r2"] if tag == "AB" else qs[name]["r2"],
                        **distribution(y[:, j], v[:, j], block.scaler.mean_[j]),
                    )
                )
    a, b = [
        np.sqrt(np.mean(((v - y) / old.scaler.scale_) ** 2, axis=1)) for v in (p, q)
    ]
    table = (
        "stage4c_comparison"
        if cohort == "4C"
        else "historical_" + SPLITS[split].replace("development_", "") + "_comparison"
    )
    diff = r2(y, q) - r2(y, p)
    tables[table].append(
        dict(
            **key,
            n=n,
            win_rate=np.mean(b < a),
            improved_r2=int((diff > 0).sum()),
            declined_r2=int((diff < 0).sum()),
            **paired(common(y, p, old), common(y, q, old)),
        )
    )
    names = np.array(old.names)
    tables["sample_errors"].append(
        meta[META].assign(
            cohort=cohort,
            old_rmse=a,
            new_rmse=b,
            delta=b - a,
            old_largest=names[np.argmax(abs(p - y) / old.scaler.scale_, axis=1)],
            new_largest=names[np.argmax(abs(q - y) / old.scaler.scale_, axis=1)],
        )
    )
    for field in (
        "stage",
        "sampling_group",
        "numeric_op_pass",
        "core_target",
        "extended_target",
    ):
        for value, idx in meta.groupby(field).indices.items():
            tables["group_comparison"].append(
                dict(
                    **key,
                    group=field,
                    value=value,
                    n=len(idx),
                    descriptive_only=len(idx) < 30,
                    win_rate=np.mean(b[idx] < a[idx]),
                    **paired(common(y[idx], p[idx], old), common(y[idx], q[idx], old)),
                )
            )
    if cohort == "4C":
        for j, name in enumerate(old.names):
            tables["stage4c_predictions"].append(
                meta[["uid", "topology", "split"]].assign(
                    parameter_name=name,
                    unit=old.stats["units"][j],
                    true_si=y[:, j],
                    old_si=p[:, j],
                    new_si=q[:, j],
                )
            )


def compare(t, data, paths, device, tables, histories, scatter):
    runs = [
        experiment(d, t, path, device, tables, histories)
        for d, path in zip(data, paths, strict=True)
    ]
    (old, old_net, ab), (new, _, abc) = runs
    require(
        old.names == new.names
        and old.stats["units"] == new.stats["units"]
        and old.schema["parameters"] == new.schema["parameters"],
        "parameter identity",
    )
    for k in SPLITS:
        a, b = old.sets[k], new.sets[k]
        for tag, (block, _, pred) in zip(MODELS, runs, strict=True):
            ds = block.sets[k]
            v = pred[k]
            scores = normalized(ds.z, block.scaler.transform(v), block.names)
            scores.pop("per_parameter")
            valid = validation(v, block.schema)
            tables["full_dataset_comparison"].append(
                dict(
                    topology=t,
                    split=k,
                    model=tag,
                    n=len(ds),
                    **scores,
                    **common(ds.si, v, old),
                    joint_coverage_grid=valid["any_joint_sampling_box_and_grid"],
                )
            )
            for name, row in parameter_scores(old, ds.si, v).items():
                tables["full_parameters"].append(
                    dict(topology=t, split=k, model=tag, parameter=name, **row)
                )
        ii = pd.Index(b.rows.uid).get_indexer(a.rows.uid)
        require((ii >= 0).all(), "missing frozen UID")
        pd.testing.assert_frame_equal(
            a.rows[META], b.rows.iloc[ii][META].reset_index(drop=True)
        )
        np.testing.assert_array_equal(a.si, b.si[ii])
        np.testing.assert_array_equal(a.input_magnitude_db, b.input_magnitude_db[ii])
        compare_pair(a.rows, a.si, ab[k], abc[k][ii], old, new, k, "AB", tables)
        if k == "val":
            for name in WEAK.get(t, []):
                j = old.names.index(name)
                scatter[t, name] = [z[:, j] for z in (a.si, ab[k], abc[k][ii])]
        # No fitted ABC transform is applied to the old model.
        ic = np.flatnonzero(b.rows.stage.eq("4C"))
        require(len(set(ic) | set(ii)) == len(b), "unmatched stage")
        x = torch.tensor(
            scale(b.input_magnitude_db[ic], data[0].scalers), dtype=torch.float32
        )
        z = infer(old_net, x, device)
        require(np.isfinite(z).all(), "nonfinite extrapolation")
        compare_pair(
            b.rows.iloc[ic].reset_index(drop=True),
            b.si[ic],
            old.scaler.inverse_transform(z),
            abc[k][ic],
            old,
            new,
            k,
            "4C",
            tables,
        )


def tail_groups(samples):
    # Common threshold within each cohort/split, independent of topological class.
    for (cohort, split), g in samples.groupby(["cohort", "split"]):
        for model, key in zip(MODELS, ("old", "new"), strict=True):
            rmse = g[key + "_rmse"]
            threshold = rmse.quantile(0.90)
            marked = g.assign(high=rmse >= threshold)
            for field in ("topology", "sampling_group", key + "_largest"):
                for (t, v), part in marked.groupby(["topology", field]):
                    yield {
                        "cohort": cohort,
                        "split": split,
                        "model": model,
                        "threshold": threshold,
                        "topology": t,
                        "group": field,
                        "value": v,
                        "n": len(part),
                        "high_n": part.high.sum(),
                        "high_rate": part.high.mean(),
                        "descriptive_only": len(part) < 30,
                    }


def frames(tables):
    df = {
        k: pd.concat(rows, ignore_index=True)
        if isinstance(rows[0], pd.DataFrame)
        else pd.DataFrame(rows)
        for k, rows in tables.items()
    }
    s = df["training_summary"]
    df["high_error_groups"] = pd.DataFrame(tail_groups(df["sample_errors"]))
    a, b = [
        s[s.model == m].set_index("topology").select_dtypes("number") for m in MODELS
    ]
    df["overfitting_comparison"] = pd.concat(
        [a.add_prefix("old_"), b.add_prefix("new_"), (b - a).add_prefix("delta_")],
        axis=1,
    ).reset_index()
    full = df["full_parameters"].pivot(
        index=["topology", "split", "parameter"], columns="model", values="r2"
    )
    p = df["per_parameter_comparison"].merge(
        full.rename(columns={"AB": "full_old_r2", "ABC": "full_new_r2"}).reset_index(),
        on=["topology", "split", "parameter"],
        validate="many_to_one",
    )
    ci = df["bootstrap_intervals"].query("metric=='r2'")
    df["per_parameter_comparison"] = p.merge(
        ci[["topology", "split", "cohort", "parameter", "lo95", "hi95"]],
        on=["topology", "split", "cohort", "parameter"],
        validate="one_to_one",
    )
    family = {
        "m": "MOS dimensions",
        "ohm": "resistance",
        "F": "capacitance",
        "A": "bias current",
        "H": "inductance",
    }
    df["device_categories"] = (
        p.assign(category=p.unit.map(family))
        .groupby(["cohort", "split", "category"], as_index=False)
        .agg(
            parameters=("parameter", "size"),
            old_macro_r2=("old_r2", "mean"),
            new_macro_r2=("new_r2", "mean"),
            delta_macro_r2=("delta_r2", "mean"),
            improved=("delta_r2", lambda vals: int((vals > 0).sum())),
        )
    )
    return df


def canvas(nr, nc, title, detail, size=(12, 7), **kwargs):
    fig, axes = plt.subplots(nr, nc, figsize=size, **kwargs)
    fig.text(0.065, 0.966, title, fontsize=16, weight="bold", color="#163049", va="top")
    fig.text(
        0.065, 0.966 - 0.39 / size[1], detail, fontsize=10, color="#455c72", va="top"
    )
    fig.text(0.065, 0.024, VERSIONS, fontsize=9, color="#506b80")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#aabacc")
        ax.tick_params(colors="#344858", labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e8ee", linewidth=0.7)
    return fig, axes


def save(fig, out, name):
    fig.tight_layout(
        rect=(0.025, 0.05, 0.99, 1 - 0.94 / fig.get_figheight()), h_pad=2, w_pad=2
    )
    fig.savefig(out / (name + ".png"), dpi=160)
    plt.close(fig)


def curves(histories, out):
    for filename, limit, train, steps, title in [
        ("curves", 300, True, False, "Training and validation  /  300 epochs"),
        ("early", 60, True, False, "Early fitting  /  epochs 1–60"),
        ("validation", 300, False, False, "Validation MSE  /  300 epochs"),
        ("updates", 300, False, True, "Validation MSE  /  cumulative Adam updates"),
    ]:
        fig, axes = canvas(
            2,
            2,
            title,
            "AB  4,000 train + 500 val     •     ABC  7,600 train + 950 val per topology     •     Native scales, raw logs, dots at validation minima",
            (13, 8),
            sharex=True,
            sharey=True,
        )
        for ax, t in zip(axes.flat, CLASSES, strict=True):
            labels = []
            for tag, color in zip(MODELS, COLORS, strict=True):
                h = histories[t, tag]
                row = h.loc[h.val_mse.idxmin()]
                h = h.iloc[:limit]
                x = "updates" if steps else "epoch"
                if train:
                    ax.plot(
                        h[x],
                        h.train_mse,
                        "--",
                        lw=1.1,
                        alpha=0.85,
                        color=color,
                        label=tag + " train",
                    )
                ax.plot(h[x], h.val_mse, color=color, lw=1.35, label=tag + " val")
                if row.epoch <= limit:
                    ax.scatter(
                        row[x],
                        row.val_mse,
                        color=color,
                        s=53,
                        edgecolors="white",
                        zorder=4,
                    )
                labels.append(f"{tag}  {int(row[x]):,} / {row.val_mse:.4f}")
            ax.set_title(t, loc="left", fontsize=11, weight="bold")
            ax.set_title("      ".join(labels), loc="right", fontsize=9)
            ax.set_xlim(0, 71400 if steps else limit)
            if ax in axes[:, 0]:
                ax.set_ylabel("Standardized MSE")
            if ax in axes[1, :]:
                ax.set_xlabel("Update step" if steps else "Epoch")
        if train:
            top = max(
                h.iloc[:limit][["train_mse", "val_mse"]].max().max()
                for h in histories.values()
            )
            axes[0, 0].set_ylim(0, top * 1.05)
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="upper right",
            bbox_to_anchor=(0.985, 0.985),
            ncol=4,
            fontsize=9,
            frameon=False,
        )
        save(fig, out, filename)


def bars(ax, a, b, label, fmt="%.3f"):
    xx = np.arange(len(CLASSES))
    for i, values in enumerate([a, b]):
        bar = ax.bar(
            xx + (i - 0.5) * 0.38, values, width=0.36, color=COLORS[i], label=MODELS[i]
        )
        ax.bar_label(bar, fmt=fmt, fontsize=8, padding=2)
    ax.set_xticks(xx, list(CLASSES))
    ax.set_title(label, loc="left", fontsize=11, weight="bold")
    ax.margins(y=0.2)


def figures(df, histories, scatter, out):
    curves(histories, out)
    fig, axes = canvas(
        2,
        2,
        "When fitting stops generalizing",
        "300 epochs  •  AB 4,000 / 500 and ABC 7,600 / 950 train / val per topology  •  Gap = validation minus training MSE",
    )
    s = df["training_summary"]
    for ax, (field, label, fmt) in zip(
        axes.flat,
        [
            ("best_epoch", "Best epoch", "%d"),
            ("rebound_pct", "Validation rebound (%)", "%.1f"),
            ("gap_best", "Logged gap at best epoch", "%.3f"),
            ("gap_final", "Logged gap at epoch 300", "%.3f"),
        ],
        strict=True,
    ):
        bars(ax, *[s[s.model == m][field].values for m in MODELS], label, fmt)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        ncol=2,
        frameon=False,
    )
    save(fig, out, "overfitting")
    fig, axes = canvas(
        2,
        2,
        "Parameter recovery on identical UIDs",
        "RMSE in AB training standard deviations  •  Historical AB n=500 and additional 4C n=450 per topology and split",
    )
    for row, k in enumerate(SPLITS):
        for col, c in enumerate(("AB", "4C")):
            f = (
                df[
                    "historical_"
                    + ("validation" if k == "val" else "test")
                    + "_comparison"
                ]
                if c == "AB"
                else df["stage4c_comparison"]
            )
            f = f[f.split == k]
            bars(
                axes[row, col],
                f.old_common_rmse,
                f.new_common_rmse,
                ("Historical AB" if col == 0 else "New 4C")
                + "  /  "
                + SPLITS[k].replace("_", " "),
            )
    for ax in axes.flat:
        ax.set_ylim(0, max(a.get_ylim()[1] for a in axes.flat))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        ncol=2,
        frameon=False,
    )
    save(fig, out, "common_rmse")

    fig, axes = canvas(
        1,
        2,
        "Prediction outside nominal sampling bounds",
        "Historical AB  •  n=500 UIDs per topology and split  •  Element rate (%) before any processing, not a PDK test",
        (12, 4.7),
    )
    for ax, key in zip(axes, ("validation", "test"), strict=True):
        d = df["historical_" + key + "_comparison"]
        bars(
            ax,
            d.old_oob * 100,
            d.new_oob * 100,
            "Validation" if key == "validation" else "Development test",
            "%.2f",
        )
    for ax in axes:
        ax.set_ylim(0, max(a.get_ylim()[1] for a in axes))
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False
    )
    save(fig, out, "bounds")

    fig, axes = canvas(
        2,
        2,
        "Distribution of per-UID errors",
        "Historical AB  •  n=500 per topology per split  •  Each UID retains all parameters  •  Leftward shift indicates smaller errors",
        (12, 7.8),
        sharex=True,
        sharey=True,
    )
    sample = df["sample_errors"].query("cohort=='AB'")
    for ax, t in zip(axes.flat, CLASSES, strict=True):
        for k, style in zip(SPLITS, ("-", "--"), strict=True):
            d = sample[(sample.topology == t) & (sample.split == k)]
            for tag, color, field in zip(
                MODELS, COLORS, ("old_rmse", "new_rmse"), strict=True
            ):
                ax.step(
                    np.sort(d[field]),
                    np.arange(1, len(d) + 1) / len(d),
                    where="post",
                    ls=style,
                    lw=1.6,
                    color=color,
                    label=tag + " " + k,
                )
        ax.set_title(t, loc="left", weight="bold", fontsize=11)
        ax.set_xlabel("Common RMSE")
        ax.set_ylabel("Cumulative fraction")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    save(fig, out, "uid_cdf")

    param = df["per_parameter_comparison"].query("cohort=='AB'")
    for k, split_name in SPLITS.items():
        d = param[param.split == k].reset_index(drop=True)
        fig, axes = canvas(
            1,
            2,
            "All 32 parameters  /  historical " + split_name.replace("_", " "),
            "Identical 500 UIDs per topology  •  Right panel shows ABC minus AB with 95% paired bootstrap intervals",
            (12, 12),
            sharey=True,
        )
        yy = np.arange(len(d))
        ax, bx = axes
        ax.set_yticks(yy, [f"{r.topology}   {r.parameter}" for r in d.itertuples()])
        ax.set_ylim(len(d) - 0.35, -0.75)
        ax.hlines(yy, d.old_r2, d.new_r2, color="#8497aa", lw=2)
        for name, values, color, marker in zip(
            MODELS, [d.old_r2, d.new_r2], COLORS, ["o", "D"], strict=True
        ):
            ax.scatter(
                values, yy, s=30, label=name, color=color, marker=marker, zorder=3
            )
        for left in axes:
            left.axvline(0, color="#3d5367", lw=0.9)
            for i in np.flatnonzero(d.topology != d.topology.shift())[1:]:
                left.axhline(i - 0.5, color="#8eabbf", lw=1)
        bx.hlines(yy, d.lo95, d.hi95, color="#74869a", lw=1.6)
        bx.scatter(
            d.delta_r2,
            yy,
            c=np.where(
                d.lo95 > 0, "#087666", np.where(d.hi95 < 0, "#b22f32", "#505c70")
            ),
            s=28,
            zorder=3,
        )
        ax.set_title("R²", loc="left", weight="bold")
        bx.set_title("ΔR²     (positive favors ABC)", loc="left", weight="bold")
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="upper right",
            bbox_to_anchor=(0.975, 0.975),
            ncol=2,
            frameon=False,
        )
        save(fig, out, "parameters_" + k)

    fig, axes = canvas(
        5,
        2,
        "Weak parameters  /  historical validation",
        "Same 500 UIDs and limits per row  •  Dashed line is ideal recovery  •  Orange and blue use identical SI conversions",
        (9, 15),
    )
    for row, ((t, name), values) in zip(axes, scatter.items(), strict=True):
        factor, unit = {
            "rlf_ohm": (1, "Ω"),
            "clf_f": (1e15, "fF"),
            "ws_finger_m": (1e6, "μm"),
            "ls_m": (1e9, "nm"),
            "rmul_ohm": (0.001, "kΩ"),
        }[name]
        y, p, q = np.array(values) * factor
        vmin, vmax = np.min([y, p, q]), np.max([y, p, q])
        margin = 0.05 * (vmax - vmin)
        bounds = (vmin - margin, vmax + margin)
        for ax, v, tag, color in zip(row, [p, q], MODELS, COLORS, strict=True):
            ax.scatter(y, v, color=color, s=8, alpha=0.43, edgecolors="none")
            ax.plot(bounds, bounds, "--", lw=1, color="#383b4a")
            ax.set(
                xlim=bounds,
                ylim=bounds,
                xlabel=f"True ({unit})",
                ylabel=f"Predicted ({unit})",
            )
            ax.set_title(
                f"{tag}   {t}   {name}    R² {1 - np.mean((v - y) ** 2) / np.var(y):.3f}",
                fontsize=10,
                weight="bold",
            )
    save(fig, out, "weak_scatter")


def analyze(new_registry, out, device):
    require(
        not out.exists() and out.resolve().is_relative_to(ROOT / "reports"),
        "use a fresh reports subdirectory",
    )
    versions = [Release(settings(p)) for p in (AB, ABC)]
    audit = audit_release(*versions)
    tables = defaultdict(list)
    histories, scatter = {}, {}
    paths = [OLD, new_registry]
    regs = [read(p) for p in paths]
    historical = read(OLD.with_name("verification.json"))
    for t, filename in regs[0].items():
        require(
            sha(ROOT / filename) == historical["checks"][t]["sha256"],
            "AB best.pt changed",
        )
    require(all(set(reg) == set(CLASSES) for reg in regs), "incomplete registry")
    for t in CLASSES:
        print("Verifying and comparing", t, flush=True)
        compare(
            t,
            versions,
            [ROOT / reg[t] for reg in regs],
            device,
            tables,
            histories,
            scatter,
        )
    df = frames(tables)
    require(
        len(df["per_parameter_comparison"]) == 128 and len(df["sample_errors"]) == 7600,
        "cohort sizes",
    )
    ci = df["bootstrap_intervals"]
    for split, key in zip(SPLITS, ["validation", "test"], strict=True):
        merged = df[f"historical_{key}_comparison"]
        for cohort, row in [
            ("AB", merged),
            ("4C", df["stage4c_comparison"].query("split==@split")),
        ]:
            for metric in ("common_rmse", "common_mae", "macro_r2"):
                bounds = ci[
                    (ci.split == split) & (ci.cohort == cohort) & (ci.metric == metric)
                ]
                np.testing.assert_allclose(row["delta_" + metric], bounds.delta)
    info = {
        "experiment": "UNISIZE-ABC-01",
        "audit": audit,
        "registry": [relpath(p) for p in paths],
        "registry_sha": [sha(p) for p in paths],
        "bootstrap_seed_base": SEED,
        "bootstrap_repeats": NBOOT,
        "environment": runtime(device),
        "data": [d.identity for d in versions],
        "analysis_source_sha256": sha(Path(__file__)),
        "created_utc": datetime.now(UTC).isoformat(),
        "training_command": "python train_unisize.py --config configs/unisize_abc_01.yaml --topology all --device cuda",
        "analysis_command": f"python -m evaluation.data_scale_analysis --registry {relpath(new_registry)} --device {device} --out reports/step2_replay",
        "runs": df["experiment_identity"].to_dict("records"),
    }
    summary = {
        "status": "PASS",
        "common_scale": "AB training population SD by topology and parameter",
        "delta": "ABC - AB",
        "bootstrap": "paired within topology and cohort by UID, percentile 95%",
        "native_training": df["training_summary"].to_dict("records"),
        "scope": "development data only, no circuit simulation",
        "paired": pd.concat(
            [
                df[k]
                for k in [
                    "historical_validation_comparison",
                    "historical_test_comparison",
                    "stage4c_comparison",
                ]
            ]
        )
        .replace({np.nan: None})
        .to_dict("records"),
    }
    out.mkdir(parents=True)
    for name in ["tables", "figures"]:
        (out / name).mkdir()
    for name, table in df.items():
        table.to_csv(out / "tables" / (name + ".csv"), index=False)
    dump(out / "run_metadata.json", info)
    figures(df, histories, scatter, out / "figures")
    dump(out / "analysis_summary.json", summary)
    print("Verified", relpath(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--registry",
        type=Path,
        required=True,
        help="explicit UNISIZE-ABC-01 summary registry",
    )
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    analyze(
        (ROOT / args.registry).resolve(),
        (ROOT / args.out).resolve(),
        device_for(args.device),
    )
