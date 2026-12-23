"""Rebuild the Phase 1 analysis from compact arrays. No torch, GPU or dataset dependency."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from oxf_stats import THRESH, ensure, load_arrays, read, robust, scores, sha

VAR = [f"R{i}" for i in range(7)]
SEEDS = [44, 45, 46]
RULES = ["best_freq", "best_param", "last"]
PAIRS = [(v, "R0") for v in VAR[1:]] + [
    ("R2", "R1"),
    ("R4", "R3"),
    ("R6", "R5"),
    ("R6", "R1"),
]
PENDING = "PENDING_SPECTRE"


def csv(p):
    return pd.read_csv(p, float_precision="round_trip")


def write(path, rows):
    d = pd.DataFrame(rows)
    d.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        compression={"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None,
    )
    return d


def arrays(root, r, shared):
    a = load_arrays(root / "predictions" / f"{r.name}_{r.checkpoint}.npz")
    for k in ["candidate_db", "continuous_db", "raw_db"]:
        if a[k].dtype == np.float32:
            a[k] = a[k] * shared["gnn_scale"] + shared["gnn_mean"]
    return {**a, **shared}


def curves(h):
    result = {}
    for tag, col in [("param", "original_z_mse"), ("freq", "full_frequency_rmse")]:
        y = h["val_" + col].to_numpy()
        x = h["train_eval_" + col].to_numpy()
        gap = y - x
        k = y.argmin()
        change = dict(
            best=y[k],
            epoch=k + 1,
            steps=125 * (k + 1),
            train_best=x[k],
            train_last=x[-1],
            last=y[-1],
            gap_best=gap[k],
            abs_rebound=y[-1] - y[k],
            pct_rebound=100 * (y[-1] / y[k] - 1),
            within105=int((y <= y[k] * 1.05).sum()),
            mean100_300=y[99:].mean(),
            post_best_slope100=100 * np.polyfit(np.arange(len(y) - k), y[k:], 1)[0]
            if k < 299
            else np.nan,
        )
        for i in [50, 100, 200, 300]:
            change["gap" + str(i)] = gap[i - 1]
        for w in [20, 50]:
            val = y[-w:].mean()
            change.update(
                {
                    f"tail{w}": val,
                    f"gap_tail{w}": gap[-w:].mean(),
                    f"abs_tail{w}": val - y[k],
                    f"pct_tail{w}": 100 * (val / y[k] - 1),
                    f"std_tail{w}": y[-w:].std(ddof=1),
                }
            )
        result.update({tag + "_" + k: v for k, v in change.items()})
    return result


def error_data(a, schema):
    e, flags, z2 = scores(a, schema)
    core = (a["frequency"] >= 1e10) & (a["frequency"] <= 4e10)
    sq = (a["raw_db"] - a["target"]) ** 2
    e["raw"] = np.sqrt(sq.mean(1))
    e["raw_core"] = np.sqrt(sq[:, core].mean(1))
    e["z_mse"] = z2.mean(1)
    mask = np.array(schema["log"])
    diff = a["raw"] - a["truth"]
    ensure((a["raw"][:, mask] > 0).all(), "log coordinates")
    diff[:, mask] = np.log(a["raw"][:, mask]) - np.log(a["truth"][:, mask])
    e["mixed_mse"] = np.mean((diff / np.array(schema["mixed_scale"])) ** 2, axis=1)
    e["projection_vs_raw"] = e["candidate"] - e["raw"]
    return e, flags, z2


def details(tag, mask, a, e, z2, schema, tab):
    n = int(mask.sum())
    rec = dict(**tag, n=n)
    for key in ["candidate", "continuous", "raw", "reference"]:
        for suffix in ["", "_core"]:
            col = key + suffix
            v = e[col][mask]
            rec[col] = v.mean()
            for label, x in zip(
                ["median", "p90", "p95", "p99", "max", "pooled"],
                [
                    *np.quantile(v, [0.5, 0.9, 0.95, 0.99]),
                    v.max(),
                    np.sqrt((v * v).mean()),
                ],
            ):
                rec[col + "_" + label] = x
    for col in ["z_mse", "mixed_mse"]:
        rec[col] = e[col][mask].mean()
        rec[col.replace("mse", "rmse")] = np.sqrt(rec[col])
    bound = {
        k: x[mask].mean()
        for k, x in e.items()
        if k.endswith(("_uid", "_element"))
        or k
        in [
            "joint_out",
            "continuous_out",
            "projection_db",
            "distance_z",
            "projection_vs_raw",
        ]
    }
    bound.update(
        distance_p95=np.quantile(e["distance_z"][mask], 0.95),
        projection_improves_pct=100 * (e["projection_db"][mask] < 0).mean(),
    )
    tab["boundary_metrics"].append(dict(**tag, n=n, **bound))
    rec.update(bound)
    for band, err in [
        ("full", e["candidate"]),
        ("core", e["candidate_core"]),
        ("both", np.maximum(e["candidate"], e["candidate_core"])),
    ]:
        for th in THRESH:
            hits = int((err[mask] <= th).sum())
            tab["success_rates"].append(
                dict(
                    **tag, band=band, threshold=th, count=hits, n=n, pct=100 * hits / n
                )
            )
            rec[f"{band}_{th}_pct"] = 100 * hits / n
    contrib = z2[mask].sum(0)
    for i, name in enumerate(schema["names"]):
        y = a["truth"][mask, i]
        d = a["raw"][mask, i] - y
        ok = np.abs(y) > 0
        rel = 100 * np.abs(d[ok] / y[ok])
        sst = np.sum((y - y.mean()) ** 2)
        tab["parameter_metrics"].append(
            dict(
                **tag,
                parameter=name,
                unit=schema["units"][i],
                n=n,
                relative_n=ok.sum(),
                r2=1 - (d * d).sum() / sst if sst else np.nan,
                mae=np.abs(d).mean(),
                rmse=np.sqrt((d * d).mean()),
                median_rel_pct=np.median(rel),
                p90_rel_pct=np.quantile(rel, 0.9),
                p95_rel_pct=np.quantile(rel, 0.95),
                contribution_pct=100 * contrib[i] / contrib.sum(),
            )
        )
    return rec


def paired(cache, masks, tab):
    rng = np.random.default_rng(440146)
    for label, mask in masks.items():
        n = int(mask.sum())
        ix = rng.integers(n, size=(2000, n))
        counts = np.stack([np.bincount(row, minlength=n) for row in ix]) / n
        for key in RULES:
            for col in ["candidate", "candidate_core", "z_mse", "mixed_mse"]:
                x = np.array(
                    [[cache[v, s, key][col][mask] for s in SEEDS] for v in VAR]
                )
                boot = (x.reshape(-1, n) @ counts.T).reshape(len(VAR), 3, -1)
                for v, b in PAIRS:
                    i, j = VAR.index(v), VAR.index(b)
                    delta = x[i] - x[j]
                    mean = delta.mean(1)
                    for k, seed in enumerate([*SEEDS, "Mean"]):
                        if k == 3:
                            a, c = x[i].mean(), x[j].mean()
                            draws = (boot[i] - boot[j]).mean(0)
                            wins = (delta.mean(0) < 0).mean()
                        else:
                            a, c = x[i, k].mean(), x[j, k].mean()
                            draws = boot[i, k] - boot[j, k]
                            wins = (delta[k] < 0).mean()
                        lo, hi = np.quantile(draws, [0.025, 0.975])
                        tab["bootstrap"].append(
                            dict(
                                variant=v,
                                baseline=b,
                                seed=seed,
                                checkpoint=key,
                                group=label,
                                metric=col,
                                n=n,
                                estimate=a,
                                control=c,
                                delta=a - c,
                                improve_pct=100 * (c - a) / c,
                                low=lo,
                                high=hi,
                                win_pct=100 * wins,
                                seed_wins=int((mean < 0).sum()),
                                seed_delta_std=mean.std(ddof=1),
                            )
                        )


def rebuild(root, out):
    info = read(root / "recheck.json")
    ensure(
        info["checkpoints"] == 63 and info["plan"] == sha(root / "plan.json"), "recheck"
    )
    for p, h in info["files"].items():
        ensure(sha(root / p) == h, p)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    groups = csv(root / "groups.csv")
    schema = read(root / "dataset_audit.json")["scaler"]
    shared = load_arrays(root / "shared.npz")
    ensure(
        groups.uid.is_unique and np.array_equal(groups.uid, shared["uid"]),
        "uid identity",
    )
    masks = {
        "Full": np.ones(500, bool),
        **{g: groups.difficulty.eq(g).to_numpy() for g in ["Regular", "Difficult"]},
    }
    idx = csv(root / "run_index.csv")
    fixed = csv(root / "fixed.csv")
    tab = defaultdict(list)
    cache = {}
    marked = defaultdict(lambda: np.zeros(500, bool))
    cases = set()
    per = []
    infl = []
    for r in fixed.itertuples():
        a = arrays(root, r, shared)
        e, flags, z2 = error_data(a, schema)
        ensure(
            np.allclose(
                [
                    e[k].mean()
                    for k in ["z_mse", "mixed_mse", "candidate", "candidate_core"]
                ],
                [
                    r.val_original_z_mse,
                    r.val_mixed_parameter_loss,
                    r.val_full_frequency_rmse,
                    r.val_core_frequency_rmse,
                ],
                rtol=1e-12,
                atol=1e-14,
            ),
            "prediction replay",
        )
        key = r.checkpoint
        cache[r.variant, r.seed, key] = e
        tag = dict(variant=r.variant, seed=r.seed, checkpoint=key, epoch=r.epoch)
        for label, mask in masks.items():
            tab[label].append(
                details(dict(**tag, group=label), mask, a, e, z2, schema, tab)
            )
        common = dict(
            **tag,
            uid=shared["uid"],
            sample_id=groups.sample_id.to_numpy(),
            difficulty=groups.difficulty.to_numpy(),
        )
        per.append(
            pd.DataFrame(
                dict(
                    **common,
                    **e,
                    box=a["box"],
                    true_rmse=PENDING,
                    proxy_rmse=PENDING,
                    candidate_op=PENDING,
                )
            )
        )
        for col in ["candidate", "z_rmse"]:
            x = e[col]
            stats, detail = robust(x, shared["uid"], col == "z_rmse")
            stats.pop("top5_pct", None)
            for n in [1, 5, 10]:
                stats[f"top{n}_pct"] = np.sort(detail["share_pct"])[-n:].sum()
            tab["outlier_analysis"].append(dict(**tag, metric=col, **stats))
            infl.append(pd.DataFrame(dict(**common, metric=col, value=x, **detail)))
            marked[key, col] |= detail["mad_flag"] | detail["iqr_flag"]
            cases.update(np.argsort(x)[-5:].tolist())
    write(tables / "per_uid_metrics.csv.gz", pd.concat(per, ignore_index=True))
    write(tables / "influence_analysis.csv.gz", pd.concat(infl, ignore_index=True))
    for (v, s, k), e in cache.items():
        for metric in ["candidate", "z_rmse"]:
            m = marked[k, metric]
            valid = ~m
            ensure(valid.any(), "sensitivity")
            x = e[metric] if metric == "candidate" else e["z_mse"]
            b = cache["R0", s, k][metric if metric == "candidate" else "z_mse"]
            delta = x - b
            loo = (delta.sum() - delta) / (len(x) - 1)
            tab["sensitivity"].append(
                dict(
                    variant=v,
                    seed=s,
                    checkpoint=k,
                    metric="candidate" if metric == "candidate" else "z_mse",
                    n=len(x),
                    retained=valid.sum(),
                    full=x.mean(),
                    trimmed=x[valid].mean(),
                    full_delta=delta.mean(),
                    trimmed_delta=delta[valid].mean(),
                    loo_min=loo.min(),
                    loo_max=loo.max(),
                )
            )
    paired(cache, masks, tab)
    boot = pd.DataFrame(tab["bootstrap"])
    tab["paired_comparison"] = boot[boot.seed == "Mean"]
    succ = pd.DataFrame(tab["success_rates"])
    keys = ["seed", "checkpoint", "group", "band", "threshold"]
    controls = succ[succ.variant == "R0"][keys + ["pct"]].rename(
        columns={"pct": "control_pct"}
    )
    succ = succ.merge(controls, on=keys, validate="many_to_one")
    succ["delta_pp"] = succ.pct - succ.control_pct
    tab["success_rates"] = succ
    full = pd.DataFrame(tab["Full"])
    for key, file in zip(RULES, ["best_frequency", "best_parameter", "last_epoch"]):
        tab[file] = full[full.checkpoint == key]
    seeds = []
    streams = {}
    for r in idx.itertuples():
        h = csv(root / "histories" / (r.name + ".csv"))
        ensure(
            len(h) == 300 and h.uid_sha.equals(streams.setdefault(r.seed, h.uid_sha)),
            "orders",
        )
        m = curves(h)
        sub = full[(full.variant == r.variant) & (full.seed == r.seed)].set_index(
            "checkpoint"
        )
        bf = sub.loc["best_freq"]
        ensure(
            np.allclose(
                [m["param_best"], m["freq_best"]],
                [sub.loc["best_param", "z_mse"], bf.candidate],
                rtol=1e-12,
            ),
            "selection",
        )
        tag = dict(variant=r.variant, seed=r.seed)
        for file, words in [
            ("generalization_gap", ["gap", "train_", "best", "last"]),
            ("rebound", ["best", "last", "epoch", "abs_", "pct_", "tail", "steps"]),
            ("stability", ["post_best", "mean100", "within", "std_tail"]),
        ]:
            tab[file].append(
                {**tag, **{k: v for k, v in m.items() if any(w in k for w in words)}}
            )
        rec = dict(
            **tag,
            seconds=r.seconds,
            peak_mib=r.peak_mib,
            parameters=r.parameters,
            model_bytes=r.model_bytes,
            **m,
        )
        for field in [
            "candidate_core",
            "candidate_p95",
            "candidate_max",
            "outside_uid",
            "nonpositive_uid",
            "joint_out",
            "distance_z",
            "full_0.25_pct",
            "full_0.5_pct",
            "both_0.5_pct",
        ]:
            rec[field] = bf[field]
        for group in ("Regular", "Difficult"):
            rec[group] = next(
                d["candidate"]
                for d in tab[group]
                if d["variant"] == r.variant
                and d["seed"] == r.seed
                and d["checkpoint"] == "best_freq"
            )
        seeds.append(rec)
    seed = write(out / "summary_by_seed.csv", seeds)
    mean = seed.drop(columns="seed").groupby("variant")
    agg = mean.agg(["mean", "std", "min", "max", "median"])
    agg.columns = ["_".join(x) for x in agg.columns]
    write(out / "summary_by_variant.csv", agg.reset_index())
    short = mean.mean().assign(
        freq_seed_std=mean.freq_best.std(),
        param_seed_std=mean.param_best.std(),
        seconds_total=mean.seconds.sum(),
    )
    write(out / "summary.csv", short.reset_index())
    v = short.drop(index="R0").freq_best.idxmin()
    vals = np.array(
        [
            [cache[variant, s, "best_freq"]["candidate"] for s in SEEDS]
            for variant in ["R0", v]
        ]
    ).mean(1)
    diff = vals[1] - vals[0]
    regular = np.flatnonzero(masks["Regular"])
    hard = np.flatnonzero(masks["Difficult"])
    selected = dict(
        improved=diff.argmin(),
        worse=diff.argmax(),
        extreme=vals.max(0).argmax(),
        difficult=hard[diff[hard].argmin()],
        typical=regular[
            np.abs(vals[0, regular] - np.median(vals[0, regular])).argmin()
        ],
    )
    for label, i in selected.items():
        tab["representative_cases"].append(
            dict(
                case=label,
                uid=shared["uid"][i],
                sample_id=groups.sample_id[i],
                difficulty=groups.difficulty[i],
                index=i,
                variant=v,
                control=vals[0, i],
                candidate=vals[1, i],
                delta=diff[i],
                reference=groups.reference_db[i],
            )
        )
    cases.update(selected.values())
    ids = sorted(cases)
    for r in fixed.itertuples():
        a = arrays(root, r, shared)
        e = cache[r.variant, r.seed, r.checkpoint]
        tag = dict(variant=r.variant, seed=r.seed, checkpoint=r.checkpoint)
        for i in ids:
            tab["case_index"].append(
                dict(
                    **tag,
                    index=i,
                    uid=shared["uid"][i],
                    difficulty=groups.difficulty[i],
                    candidate=e["candidate"][i],
                    reference=e["reference"][i],
                    z_mse=e["z_mse"][i],
                    joint_out=e["joint_out"][i],
                    outside=e["outside_uid"][i],
                    file=f"predictions/{r.name}_{r.checkpoint}.npz",
                )
            )
            for j, n in enumerate(schema["names"]):
                tab["case_parameters"].append(
                    dict(
                        **tag,
                        uid=shared["uid"][i],
                        parameter=n,
                        truth=a["truth"][i, j],
                        raw=a["raw"][i, j],
                        candidate=a["candidate"][i, j],
                    )
                )
        if r.variant in ["R0", v] and r.checkpoint == "best_freq":
            for label, i in selected.items():
                tab["case_curves"].append(
                    pd.DataFrame(
                        dict(
                            **tag,
                            case=label,
                            uid=shared["uid"][i],
                            frequency=a["frequency"],
                            target=a["target"][i],
                            reference=a["reference"][i],
                            candidate=a["candidate_db"][i],
                        )
                    )
                )
    tab["case_curves"] = pd.concat(tab["case_curves"], ignore_index=True)
    for name, rows in tab.items():
        write(tables / (name + ".csv"), rows)
    print(
        "Verified 63 predictions, 21 histories and 500 unique validation UIDs.",
        flush=True,
    )
    return short


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("recomputed"))
    opts = parser.parse_args()
    root = Path(__file__).resolve().parent
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        dig, path = line.split("  ", 1)
        ensure(sha(root / path) == dig, path)
    rebuild(root, opts.out)
    for p in opts.out.rglob("*.csv*"):
        pd.testing.assert_frame_equal(
            csv(root / p.relative_to(opts.out)), csv(p), rtol=1e-10, atol=1e-12
        )
    print("All recomputed tables match.")
