"""CPU-only recomputation from the review directory, NumPy and pandas."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from oxf_stats import (
    THRESH,
    devices,
    ensure,
    load_arrays,
    partitions,
    read,
    robust,
    scores,
    sha,
    summary,
)


def frame(path):
    return pd.read_csv(path, float_precision="round_trip")


def write(folder, name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(
        folder / name,
        index=False,
        encoding="utf-8-sig",
        compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None,
    )
    return df


def histories(root, out):
    rows = []
    tail = []
    fixed = frame(root / "fixed.csv")
    gaps = []
    for v in fixed.to_dict("records"):
        for view in ("ab", "c", "abc"):
            for metric in ("z_mse", "z_rmse", "candidate_mean", "core"):
                a, b = [v[f"{split}_{view}_{metric}"] for split in ("train", "val")]
                gaps.append(
                    dict(
                        **{
                            k: v[k]
                            for k in (
                                "trial",
                                "topology",
                                "cohort",
                                "key",
                                "epoch",
                                "steps",
                            )
                        },
                        view=view,
                        metric=metric,
                        train=a,
                        val=b,
                        gap=b - a,
                    )
                )
    write(out, "gap.csv", gaps)
    for r in frame(root / "run_index.csv").itertuples():
        for cohort in ("AB", "ABC"):
            old = cohort == "AB"
            h = frame(root / r.new / (cohort + ".csv"))
            base = dict(trial=r.trial, topology=r.topology, cohort=cohort)
            for metric in ("z_mse", "candidate_mean"):
                col = metric if old else "val_ab_" + metric
                y = h[col]
                k = int(y.argmin())
                best = y.iloc[k]
                x = fixed[
                    (fixed.trial == r.trial)
                    & (fixed.topology == r.topology)
                    & (fixed.cohort == cohort)
                ]
                match = x[x.key == ("last" if old else "step37500")].iloc[0]
                rows.append(
                    dict(
                        **base,
                        metric=metric,
                        epoch=k + 1,
                        steps=(k + 1) * (125 if old else 238),
                        best=best,
                        last=y.iloc[-1],
                        tail20=y.tail(20).mean(),
                        last_abs=y.iloc[-1] - best,
                        last_pct=100 * (y.iloc[-1] / best - 1),
                        tail_abs=y.tail(20).mean() - best,
                        tail_pct=100 * (y.tail(20).mean() / best - 1),
                        step37500=match["val_ab_" + metric],
                        lr37500=match.lr,
                    )
                )
                if not old:
                    for view in ("ab", "c", "abc"):
                        for label, i in [
                            ("param", h.val_ab_z_mse.argmin()),
                            ("freq", h.val_ab_candidate_mean.argmin()),
                            ("last", 299),
                            ("tail20", None),
                        ]:
                            s = h["val_" + view + "_" + metric]
                            tail.append(
                                dict(
                                    **base,
                                    view=view,
                                    metric=metric,
                                    rule=label,
                                    value=s.tail(20).mean() if i is None else s.iloc[i],
                                )
                            )
    df = write(out, "rebound.csv", rows)
    write(
        out,
        "rebound_equal.csv",
        df.drop(columns=["epoch", "steps", "topology"])
        .groupby(["trial", "cohort", "metric"], as_index=False)
        .mean(),
    )
    write(out, "abc_views.csv", tail)


def pair_calc(old, new, seed, mask):
    # Identical 2,000 bootstrap samples for all paired endpoints and both models.
    x, y = [
        np.stack(
            [e["z_mse"], e["candidate"], e["candidate_core"], e["continuous"]], axis=1
        )[mask]
        for e in [old, new]
    ]
    n = len(x)
    idx = np.random.default_rng(seed).integers(n, size=(2000, n))
    means = [v[idx].mean(1) for v in [x, y]]
    for j, name in enumerate(
        ("z_mse", "candidate", "candidate_core", "continuous", "z_rmse")
    ):
        k = j % 4
        fn = np.sqrt if j == 4 else lambda a: a
        a, b = fn(x[:, k].mean()), fn(y[:, k].mean())
        draws = fn(means[1][:, k]) - fn(means[0][:, k])
        yield (
            name,
            dict(
                n=n, ab=a, abc=b, delta=b - a, win_pct=100 * (y[:, k] < x[:, k]).mean()
            ),
            draws,
        )


def recompute(root, out):
    out.mkdir(parents=True, exist_ok=True)
    histories(root, out)
    groups = frame(root / "groups.csv").set_index("uid")
    ensure(groups.index.is_unique and len(groups) == 3800, "groups")
    tables = defaultdict(list)
    drawsets = defaultdict(list)
    cache = {}
    extremes = {"MP_4A_000767", "MP_4B_002209", "MP_4B_003872", "MP_4B_000779"}
    for row in frame(root / "run_index.csv").itertuples():
        d = root / row.new
        schema = read(d / "scaler.json")
        shared = load_arrays(root / (row.topology + ".shared.npz"))
        uid = shared["uid"]
        g = groups.loc[uid].reset_index()
        ensure(
            len(set(uid)) == 950
            and g.stage.eq("4C").sum() == 450
            and g.stage.iloc[500:].eq("4C").all(),
            "UID",
        )
        views = {
            "ab": np.arange(950) < 500,
            "c": np.arange(950) >= 500,
            "abc": np.ones(950, bool),
        }
        rules = {
            "param": ("best_param", "best_param_ab500"),
            "freq": ("best_freq", "best_freq_ab500"),
            "last": ("last", "last"),
            "step37500": ("last", "step37500"),
            "param950": (None, "best_param_abc950"),
            "freq950": (None, "best_freq_abc950"),
        }
        for rule, keys in rules.items():
            pair = []
            base = dict(trial=row.trial, topology=row.topology, rule=rule)
            for cohort, key in zip(("AB", "ABC"), keys):
                if key is None:
                    continue
                a = {**shared, **load_arrays(d / cohort / (key + ".npz"))}
                for field in ("candidate_db", "continuous_db"):
                    if a[field].dtype == np.float32:
                        a[field] = a[field] * a["gnn_scale"] + a["gnn_mean"]
                e, flags, z2 = scores(a, schema)
                e["z_mse"] = z2.mean(1)
                pair.append(e)
                iden = dict(**base, cohort=cohort, key=key)
                masks = partitions(g)
                masks.update(
                    {
                        stage: g.stage.eq(stage).to_numpy()
                        for stage in ["4A", "4B", "4C"]
                    }
                )
                for view, cut in views.items():
                    for group, part in masks.items():
                        mask = part & cut
                        if not mask.any():
                            continue
                        tag = dict(**iden, view=view, group=group)
                        tables["summary"].append(dict(**tag, **summary(e, a, mask)))
                        if group in ["Full", "Regular", "Difficult"]:
                            for item in devices(schema, a, flags, z2, mask):
                                tables["devices"].append(dict(**tag, **item))
                    if rule in ("param", "freq", "last"):
                        for metric in ("candidate", "z_rmse"):
                            s, info = robust(
                                e[metric][cut], uid[cut], metric == "z_rmse"
                            )
                            tables["robust"].append(
                                dict(**iden, view=view, metric=metric, **s)
                            )
                            extremes.add(
                                groups.loc[s["max_influence_uid"], "sample_id"]
                            )
                            if view != "abc":
                                tables["influence"].append(
                                    pd.DataFrame(
                                        dict(
                                            **iden,
                                            view=view,
                                            metric=metric,
                                            uid=uid[cut],
                                            **info,
                                        )
                                    )
                                )
                if rule in ("freq", "param", "last"):
                    cache[(row.trial, row.topology, rule, cohort)] = (a, e, g, schema)
            if len(pair) != 2:
                continue
            for view, cut in views.items():
                tag = dict(**base, view=view)
                for metric, stats, draws in pair_calc(*pair, 420251 + row.seed, cut):
                    lo, hi = np.quantile(draws, [0.025, 0.975])
                    tables["paired"].append(
                        dict(**tag, metric=metric, **stats, low=lo, high=hi)
                    )
                    drawsets[(row.trial, rule, view, metric)].append((stats, draws))
                for band in ("full", "core", "both"):
                    x, y = [
                        (
                            e["candidate"]
                            if band == "full"
                            else e["candidate_core"]
                            if band == "core"
                            else np.maximum(e["candidate"], e["candidate_core"])
                        )[cut]
                        for e in pair
                    ]
                    for threshold in THRESH:
                        a, b = [int((v <= threshold).sum()) for v in (x, y)]
                        tables["success"].append(
                            dict(
                                **tag,
                                band=band,
                                threshold=threshold,
                                n=len(x),
                                ab_count=a,
                                abc_count=b,
                                ab_pct=a * 100 / len(x),
                                abc_pct=b * 100 / len(x),
                                delta_pp=(b - a) * 100 / len(x),
                            )
                        )
                if view == "abc":
                    continue
                detail = dict(
                    **tag, uid=uid[cut], sample_id=g.sample_id.to_numpy()[cut]
                )
                for metric in ("candidate", "candidate_core", "z_mse"):
                    x, y = [e[metric][cut] for e in pair]
                    diff = y - x
                    detail.update(
                        {
                            metric + "_AB": x,
                            metric + "_ABC": y,
                            metric + "_delta": diff,
                            metric + "_loo_delta": (diff.sum() - diff) / (len(x) - 1),
                        }
                    )
                    exclude = np.zeros(len(x), bool)
                    for v in (x, y):
                        w = np.sqrt(v) if metric == "z_mse" else v
                        _, flags = robust(w, uid[cut], metric == "z_mse")
                        exclude |= flags["mad_flag"] | flags["iqr_flag"]
                    tables["sensitivity"].append(
                        dict(
                            **tag,
                            metric=metric,
                            n=len(x),
                            excluded=int(exclude.sum()),
                            full_delta=diff.mean(),
                            retained_delta=diff[~exclude].mean(),
                            loo_min=detail[metric + "_loo_delta"].min(),
                            loo_max=detail[metric + "_loo_delta"].max(),
                        )
                    )
                tables["uid"].append(pd.DataFrame(detail))
    for (trial, rule, view, metric), pairs in drawsets.items():
        ensure(len(pairs) == 4, "missing topology")
        stats = pd.DataFrame([p[0] for p in pairs]).mean().to_dict()
        stats["n"] = int(stats["n"] * 4)
        lo, hi = np.quantile(np.mean([p[1] for p in pairs], 0), [0.025, 0.975])
        tables["paired"].append(
            dict(
                trial=trial,
                topology="Equal",
                rule=rule,
                view=view,
                metric=metric,
                **stats,
                low=lo,
                high=hi,
            )
        )
    for (trial, t, rule, cohort), (a, e, g, schema) in cache.items():
        for i in np.flatnonzero(g.sample_id.isin(extremes)):
            tag = dict(
                trial=trial,
                topology=t,
                rule=rule,
                cohort=cohort,
                uid=g.uid[i],
                sample_id=g.sample_id[i],
                index=i,
                reference=g.reference_db[i],
                difficulty=g.difficulty[i],
                op_pass=g.numeric_op_pass[i],
                core_target=g.core_target[i],
                stage=g.stage[i],
            )
            tables["cases"].append(
                dict(
                    **tag,
                    **{
                        k: e[k][i]
                        for k in [
                            "z_mse",
                            "candidate",
                            "candidate_core",
                            "continuous",
                            "distance_z",
                        ]
                    },
                    true_rmse="PENDING_SPECTRE",
                    proxy_rmse="PENDING_SPECTRE",
                    candidate_op="PENDING_SPECTRE",
                )
            )
            for j, name in enumerate(schema["names"]):
                tables["case_parameters"].append(
                    dict(
                        **tag,
                        parameter=name,
                        **{k: a[k][i, j] for k in ["truth", "raw", "candidate"]},
                    )
                )
            tables["case_curves"].append(
                pd.DataFrame(
                    dict(
                        **{k: v for k, v in tag.items() if k != "reference"},
                        hz=a["frequency"],
                        **{
                            k: a[k][i]
                            for k in [
                                "target",
                                "reference",
                                "candidate_db",
                                "continuous_db",
                            ]
                        },
                    )
                )
            )
    for name, rows in tables.items():
        if isinstance(rows[0], pd.DataFrame):
            write(out, name + ".csv.gz", pd.concat(rows, ignore_index=True))
        else:
            df = write(out, name + ".csv", rows)
            if name == "success":
                agg = df.groupby(
                    ["trial", "view", "rule", "band", "threshold"], as_index=False
                )[["n", "ab_count", "abc_count"]].sum()
                agg["ab_pct"] = 100 * agg.ab_count / agg.n
                agg["abc_pct"] = 100 * agg.abc_count / agg.n
                agg["delta_pp"] = agg.abc_pct - agg.ab_pct
                write(out, "success_equal.csv", agg)
            if name == "summary":
                for label in ("Full", "Regular", "Difficult"):
                    write(out, label + ".csv", df[df.group == label])
    print("Checked", len(cache), "case sets. Recomputed", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("recomputed"))
    opts = parser.parse_args()
    root = Path(__file__).resolve().parent
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, path = line.split("  ", 1)
        ensure(sha(root / path) == digest, path)
    recompute(root, opts.out)
    for file in opts.out.glob("*.csv"):
        if file.name in (
            "paired.csv",
            "gap.csv",
            "rebound.csv",
            "Full.csv",
            "success.csv",
        ):
            pd.testing.assert_frame_equal(
                frame(file), frame(root / "tables" / file.name), rtol=1e-10, atol=1e-12
            )
    print("Core tables verified")
