"""No GPU, project modules or learning data required. Rebuild using the review archive."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

THRESH = [0.1, 0.25, 0.5, 1, 2]
CONFIGS = [f"O{i}_F{j}" for i in range(5) for j in (0, 1)]
RULES = ["best_freq", "best_param"]
PENDING = "PENDING_SPECTRE"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure(cond, msg):
    if not cond:
        raise ValueError(msg)


def csv(path, frame):
    path.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(frame).to_csv(
        path, index=False, compression="infer", encoding="utf-8-sig"
    )


def load_arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def partitions(frame):
    op, core = frame.numeric_op_pass.to_numpy(bool), frame.core_target.to_numpy(bool)
    hard = frame.difficulty.eq("Difficult").to_numpy()
    return {
        "Full": np.ones(len(op), bool),
        "Difficult": hard,
        "Regular": ~hard,
        "OP Pass": op,
        "OP Fail": ~op,
        "Core": core,
        "Core Pass": op & core,
        "Core Fail": ~op & core,
    }


def scores(a, schema):
    f = a["frequency"]
    core = (f >= 1e10) & (f <= 4e10)
    errors = {}
    for name, key in [
        ("candidate", "candidate_db"),
        ("continuous", "continuous_db"),
        ("reference", "reference"),
    ]:
        sq = (a[key] - a["target"]) ** 2
        errors[name] = np.sqrt(sq.mean(1))
        errors[name + "_core"] = np.sqrt(sq[:, core].mean(1))
    raw, y = a["raw"], a["truth"]
    z2 = ((raw - y) / schema["scale"]) ** 2
    errors["z_rmse"] = np.sqrt(z2.mean(1))
    errors["projection_db"] = errors["candidate"] - errors["continuous"]
    errors["distance_z"] = np.sqrt(a["distance2"])
    ensure(np.isfinite(np.stack(list(errors.values()))).all(), "finite scores")
    flags = dict(
        nonpositive=raw <= 0,
        outside=(raw < schema["lower"]) | (raw > schema["upper"]),
        offgrid=a["offgrid"],
        clamp=raw != a["continuous"],
        corrected=raw != a["candidate"],
    )
    boxes = np.array(list(schema["boxes"].values()))

    def outside(x):
        return ~(
            (x[:, None] >= boxes[None, :, :, 0] * (1 - 1e-10))
            & (x[:, None] <= boxes[None, :, :, 1] * (1 + 1e-10))
        ).all(2).any(1)

    ensure(
        np.array_equal(a["joint_out"], outside(raw))
        and not outside(a["candidate"]).any(),
        "joint",
    )
    errors["joint_out"] = a["joint_out"]
    errors["continuous_out"] = outside(a["continuous"])
    for k, v in flags.items():
        errors[k + "_uid"] = v.any(1)
        errors[k + "_element"] = v.mean(1)
    return errors, flags, z2


def summary(e, a, mask):
    n = int(mask.sum())
    stats = dict(n=n, projection_failures=0, prediction_failures=0)
    if not n:
        return stats
    for k, v in e.items():
        x = v[mask]
        stats[k] = float(np.mean(x))
        if k == "z_rmse":
            stats[k] = float(np.sqrt((x * x).mean()))
        if (
            k.startswith(("candidate", "continuous", "reference"))
            and k != "continuous_out"
        ):
            for q, s in zip(
                ["median", "p90", "p95", "max", "pooled"],
                [*np.quantile(x, [0.5, 0.9, 0.95]), x.max(), np.sqrt((x * x).mean())],
            ):
                stats[k + "_" + q] = float(s)
    for name in ["candidate", "continuous"]:
        full, core = e[name][mask], e[name + "_core"][mask]
        for band, v in [
            ("full", full),
            ("core", core),
            ("both", np.maximum(full, core)),
        ]:
            for threshold in THRESH:
                key = f"{name}_{band}_{threshold}"
                stats[key + "_count"] = int((v <= threshold).sum())
                stats[key + "_pct"] = 100 * stats[key + "_count"] / n
    for k in ["old_box_diff", "old_point_diff"]:
        stats[k] = int(a[k][mask].sum())
    stats["projection_better_pct"] = 100 * float((e["projection_db"][mask] < 0).mean())
    return stats


def products(names):
    for x, y in [("rlf_ohm", "clf_f"), ("rmul_ohm", "cmul_f")]:
        if x in names:
            yield x + "*" + y, [names.index(x), names.index(y)]


def devices(schema, a, flags, z2, mask):
    if not mask.any():
        return
    names = schema["names"]
    sq = z2[mask].sum(0)
    for name, indices in [(v, [i]) for i, v in enumerate(names)] + list(
        products(names)
    ):
        target = a["truth"][mask][:, indices].prod(1)
        pred = a["raw"][mask][:, indices].prod(1)
        diff = pred - target
        denom = ((target - target.mean()) ** 2).sum()
        out = dict(
            parameter=name,
            n=len(diff),
            unit="s",
            mae_si=np.abs(diff).mean(),
            median_rel_pct=np.median(np.abs(diff / target)) * 100,
            r2=1 - (diff**2).sum() / denom if denom > 0 else np.nan,
        )
        if len(indices) == 1:
            j = indices[0]
            out.update(
                unit=schema["units"][j],
                z2_share_pct=100 * sq[j] / sq.sum(),
                z_rmse=np.sqrt(sq[j] / mask.sum()),
                **{k + "_pct": 100 * v[mask, j].mean() for k, v in flags.items()},
            )
        yield out


def robust(x, uid, root):
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    mad = np.median(abs(x - med))
    fence = q3 + 1.5 * iqr
    limit = med + 3.5 * 1.4826 * mad if mad else fence
    y = x * x
    k = int(np.ceil(len(x) * 0.01))
    mse = (y.sum() - y) / (len(x) - 1)
    loo = np.sqrt(mse) if root else (x.sum() - x) / (len(x) - 1)
    value = np.sqrt(y.mean()) if root else x.mean()
    worst = np.argmax(abs(loo - value))
    stats = dict(
        q1=q1,
        median=med,
        q3=q3,
        iqr=iqr,
        mad=mad,
        fence=fence,
        mad_limit=limit,
        iqr_count=(x > fence).sum(),
        mad_count=(x > limit).sum(),
        top1_pct=100 * y.max() / y.sum(),
        top5_pct=100 * np.sort(y)[-k:].sum() / y.sum(),
        max_influence_uid=uid[worst],
        included=value,
        excluded=loo[worst],
        impact=loo[worst] - value,
        included_mse=y.mean(),
        excluded_mse=mse[worst],
    )
    detail = dict(
        iqr_flag=x > fence,
        mad_flag=x > limit,
        share_pct=100 * y / y.sum(),
        loo=loo,
        impact=loo - value,
        loo_mse=mse,
        impact_mse=mse - y.mean(),
    )
    return stats, detail


def contrasts():
    eye = np.eye(10)
    result = {}
    effects = eye[1::2] - eye[::2]
    for i, row in enumerate(effects):
        result[f"F_{i}"] = row
    result["F_average"] = effects.mean(0)
    for j in (0, 1):
        for a, b in [(1, 0), (2, 0), (3, 0), (4, 0), (3, 1), (3, 2), (1, 4)]:
            result[f"O{a}-O{b}_F{j}"] = eye[2 * a + j] - eye[2 * b + j]
    for i in range(1, 5):
        result[f"interaction_{i}"] = effects[i] - effects[0]
    for k, c in enumerate(CONFIGS):
        result[c + "-O0_F0"] = eye[k] - eye[0]
    return result


def bootstrap(suite, scaler, idx):
    """First row is the empirical metric. UID counts and resampling are paired."""
    obs = np.arange(idx.shape[1])
    draws = np.vstack((obs, idx))
    w = np.stack([np.bincount(i, minlength=len(obs)) for i in draws]) / len(obs)
    errors = [v[1] for v in suite]

    def reduce(x, op="mean", target=None):
        if op == "median":
            y = np.stack([np.median(v[draws], axis=1) for v in x], 1)
        elif op == "r2":
            # Squared residuals have the same truth variance in paired comparisons.
            norm = target / target.mean()
            denom = w @ (norm * norm) - (w @ norm) ** 2
            y = 1 - (w @ (x / target.mean() ** 2).T) / denom[:, None]
        elif op == "root":
            y = np.sqrt(w @ (x * x).T)
        else:
            y = w @ x.T
        return y, x, op == "r2"

    for k in [
        "candidate",
        "candidate_core",
        "continuous",
        "continuous_core",
        "projection_db",
        "z_rmse",
        "joint_out",
        "clamp_uid",
        "outside_element",
        "nonpositive_uid",
        "corrected_uid",
    ]:
        x = np.stack([e[k] for e in errors]).astype(float)
        if k.endswith(("_uid", "_element", "_out")):
            x *= 100
            k += "_pct"
        yield k, reduce(x, "root" if k == "z_rmse" else "mean")
        if k == "candidate":
            yield "pooled_db", reduce(x, "root")
    for label in ["candidate", "continuous"]:
        full = np.stack([e[label] for e in errors])
        band = np.stack([e[label + "_core"] for e in errors])
        for k, z in [("full", full), ("core", band), ("both", np.maximum(full, band))]:
            for th in THRESH:
                yield f"{label}_{k}_{th}_pct", reduce(100.0 * (z <= th))
    names = scaler["names"]
    for key, indices in [(v, [i]) for i, v in enumerate(names)] + list(products(names)):
        target = suite[0][0]["truth"][:, indices].prod(1)
        err = np.stack([a["raw"][:, indices].prod(1) - target for a, _ in suite])
        yield key + "_r2", reduce(err**2, "r2", target)
        yield key + "_mae_si", reduce(abs(err))
        yield key + "_median_rel_pct", reduce(abs(err / target) * 100, "median")


def deltas(suites, scalers, indices, rule):
    c = contrasts()
    matrix = np.array(list(c.values()))
    pooled = {}
    for t, suite in suites.items():
        for k, (y, x, high) in bootstrap(suite, scalers[t], indices[t]):
            ensure(np.isfinite(y).all(), k)
            change = matrix @ y.T
            direction = (
                1
                if "_pct" in k
                and k.startswith(("candidate_", "continuous_"))
                and "_out" not in k
                else -1
            )
            win = (direction * (np.rint(5 * matrix) @ x) > 0).mean(1) * 100
            # For R² a win means smaller per-UID squared residual.
            pooled.setdefault(k, []).append((t, change, win))
    for k, items in pooled.items():
        if len(items) > 1:
            items.append(
                (
                    "Equal",
                    np.mean([v[1] for v in items], axis=0),
                    np.mean([v[2] for v in items], axis=0),
                )
            )
        for t, arr, wins in items:
            lo, hi = np.quantile(arr[:, 1:], [0.025, 0.975], axis=1)
            for i, key in enumerate(c):
                yield dict(
                    rule=rule,
                    topology=t,
                    metric=k,
                    contrast=key,
                    delta=arr[i, 0],
                    low=lo[i],
                    high=hi[i],
                    win_pct=wins[i],
                    topologies=len(suites)
                    if t == "Equal" and len(items) == 5
                    else (len(items) - 1 if t == "Equal" else 1),
                )


def ranks(x):
    return np.argsort(np.argsort(x, axis=0, kind="stable"), axis=0, kind="stable") + 1


def sensitivity(suites, rule):
    """Remove each single UID in all ten methods, and adjust only its topology in the macro score."""
    result = []
    for k in ["candidate", "z_rmse"]:
        allscores = {}
        for t, suite in suites.items():
            x = np.stack([e[k] for a, e in suite])
            allscores[t] = np.sqrt((x * x).mean(1)) if k == "z_rmse" else x.mean(1)
        macro = np.mean(list(allscores.values()), axis=0)
        for t, suite in suites.items():
            y = np.stack([e[k] for a, e in suite])
            n = y.shape[1]
            loo = (
                np.sqrt(((y * y).sum(1, keepdims=True) - y * y) / (n - 1))
                if k == "z_rmse"
                else (y.sum(1, keepdims=True) - y) / (n - 1)
            )
            new = macro[:, None] + (loo - allscores[t][:, None]) / len(suites)
            for j, c in enumerate(CONFIGS):
                result.append(
                    pd.DataFrame(
                        dict(
                            rule=rule,
                            topology=t,
                            trial=c,
                            metric=k,
                            uid=suite[0][0]["uid"],
                            included=allscores[t][j],
                            excluded=loo[j],
                            rank=ranks(allscores[t])[j],
                            rank_without=ranks(loo)[j],
                            macro=macro[j],
                            macro_without=new[j],
                            overall_rank=ranks(macro)[j],
                            overall_rank_without=ranks(new)[j],
                        )
                    )
                )
    return pd.concat(result, ignore_index=True)


def candidate_rows(meta, schema, a, e, weight, path):
    def compact(x):
        return json.dumps(x, separators=(",", ":"))

    frame = pd.DataFrame(
        dict(
            **meta,
            uid=a["uid"],
            checkpoint=path,
            weight_sha=weight["sha"],
            epoch=weight["epoch"],
            parameter_names=compact(schema["names"]),
            units=compact(schema["units"]),
            candidate_si=[compact(v.tolist()) for v in a["candidate"]],
            box=a["box"],
            distance_z=e["distance_z"],
            correction=[
                "+".join(
                    k
                    for k, b in zip(
                        ["global_clamp", "joint_out", "box_clip", "grid"], flags
                    )
                    if b
                )
                or "none"
                for flags in zip(
                    e["clamp_uid"],
                    e["joint_out"],
                    a["box_clip"].any(1),
                    e["offgrid_uid"],
                )
            ],
            predicted_db=e["candidate"],
            predicted_core_db=e["candidate_core"],
            reference_db=e["reference"],
            true_response=PENDING,
            candidate_proxy_error=PENDING,
            candidate_OP=PENDING,
        )
    )
    return frame


def aggregate(df):
    keys = ["rule", "trial", "group"]
    df = df.copy()
    num = list(df.select_dtypes(include="number").columns)
    total = [k for k in num if k.endswith(("_count", "_failures", "_diff")) or k == "n"]
    ops = {k: "sum" if k in total else "mean" for k in num if k != "epoch"}
    a = df.groupby(keys, as_index=False).agg(ops)
    a["rank"] = a.groupby(["rule", "group"]).candidate.rank(method="min")
    return a.sort_values(["rule", "group", "rank"])


def inspect_history(root, row):
    run = root / row["run"]
    metrics = read(run / "metrics.json")
    h = pd.read_csv(run / "history.csv", float_precision="round_trip")
    ensure(len(h) == 300 and h.epoch.tolist() == list(range(1, 301)), "history")
    gaps, rebound = [], []
    for rule, v in metrics.items():
        m = dict(
            topology=row["topology"], trial=row["trial"], rule=rule, epoch=v["epoch"]
        )
        for key in ("candidate_mean", "z_mse"):
            gaps.append(
                dict(
                    **m,
                    metric=key,
                    train=v["train"][key],
                    val=v["val"][key],
                    gap=v["gap"][key],
                )
            )
    for k, rule in [("candidate_mean", "best_freq"), ("z_mse", "best_param")]:
        v = h[k].to_numpy()
        best, last, end = v.min(), v[-1], v[-20:].mean()
        ep = v.argmin() + 1
        ensure(
            ep == metrics[rule]["epoch"] and best == metrics[rule]["val"][k],
            "best epoch",
        )
        rebound.append(
            dict(
                topology=row["topology"],
                trial=row["trial"],
                metric=k,
                epoch=ep,
                best=best,
                last=last,
                end20=end,
                last_pct=100 * (last / best - 1),
                end20_pct=100 * (end / best - 1),
            )
        )
    return gaps, rebound


def process(root, rep, out, partial=False):
    plan = read(rep / "plan.json")
    groups = pd.read_csv(rep / "groups.csv", float_precision="round_trip")
    ref = load_arrays(rep / "reference.npz")
    ensure(sha(rep / "plan.json") == (rep / "plan.sha256").read_text().strip(), "plan")
    for file, h in plan["files"].items():
        ensure(sha(rep / file) == h, file)
    rows = plan["index"]
    if partial:
        rows = [r for r in rows if (root / r["run"] / "metrics.json").exists()]
    rng = np.random.default_rng(plan["bootstrap"]["seed"])
    ts = list(dict.fromkeys(r["topology"] for r in rows))
    indices = {t: rng.integers(500, size=(2000, 500), dtype=np.int32) for t in ts}
    scalers = {}
    (
        gaps,
        rebound,
        summary_rows,
        robust_rows,
        params,
        uid_rows,
        inputs,
        paired,
        loo,
        details,
    ) = ([] for _ in range(10))
    for row in rows:
        gs, rs = inspect_history(root, row)
        gaps.extend(gs)
        rebound.extend(rs)
    for rule in RULES:
        suites = {t: [] for t in ts}
        for row in rows:
            t, c = row["topology"], row["trial"]
            folder = root / row["run"]
            schema = read(folder / "scaler.json")
            ensure(schema == scalers.setdefault(t, schema), "scaler")
            weight = read(folder / "metrics.json")[rule]
            npz = folder / (rule + ".npz")
            if npz.exists():
                ensure(sha(npz) == weight["pred_sha"], "npz hash")
                a = load_arrays(npz)
            else:
                a = load_arrays(folder / (rule + ".compact.npz"))
                a.update(load_arrays(rep / (t + ".shared.npz")))
                for key in ("candidate_db", "continuous_db"):
                    if a[key].dtype == np.float32:
                        a[key] = a[key] * a["gnn_scale"] + a["gnn_mean"]
            a["reference"] = ref[t]
            frame = groups[groups.topology == t].reset_index(drop=True)
            ensure(
                np.array_equal(a["uid"], frame.uid) and len(a["uid"]) == 500,
                "alignment",
            )
            ensure(
                np.array_equal(a["frequency"], schema["identity"]["frequency_hz"]),
                "frequency",
            )
            e, flags, z2 = scores(a, schema)
            ensure(
                np.allclose(e["reference"], frame.reference_db, atol=1e-12, rtol=0)
                and np.isclose(
                    e["candidate"].mean(), weight["val"]["candidate_mean"], rtol=1e-12
                )
                and np.isclose(z2.mean(), weight["val"]["z_mse"], rtol=1e-12),
                "weights vs arrays",
            )
            meta = dict(rule=rule, topology=t, trial=c)
            inputs.append(
                candidate_rows(
                    meta, schema, a, e, weight, row["run"] + "/" + rule + ".pt"
                )
            )
            for g, mask in partitions(frame).items():
                summary_rows.append(
                    dict(**meta, group=g, epoch=weight["epoch"], **summary(e, a, mask))
                )
                params.extend(
                    dict(**meta, group=g, **dev)
                    for dev in devices(schema, a, flags, z2, mask)
                )
            extra = {}
            for k in ["candidate", "z_rmse"]:
                stats, detail = robust(e[k], a["uid"], k == "z_rmse")
                robust_rows.append(dict(**meta, metric=k, **stats))
                extra.update({k + "_" + q: v for q, v in detail.items()})
            uid_rows.append(
                pd.DataFrame(
                    dict(
                        **meta,
                        epoch=weight["epoch"],
                        uid=a["uid"],
                        **e,
                        **extra,
                        box=a["box"],
                        old_point_diff=a["old_point_diff"],
                        old_box_diff=a["old_box_diff"],
                    )
                )
            )
            for j, name in enumerate(schema["names"]):
                details.append(
                    pd.DataFrame(
                        dict(
                            **meta,
                            uid=a["uid"],
                            parameter=name,
                            unit=schema["units"][j],
                            lower=schema["lower"][j],
                            upper=schema["upper"][j],
                            step=schema["step"][j],
                            **{
                                k: a[k][:, j]
                                for k in (
                                    "truth",
                                    "raw",
                                    "continuous",
                                    "candidate",
                                    "delta",
                                    "box_clip",
                                )
                            },
                            delta_z=a["delta"][:, j] / schema["scale"][j],
                            z2=z2[:, j],
                            **{k: v[:, j] for k, v in flags.items()},
                        )
                    )
                )
            suites[t].append((a, e))
        if all(len(v) == 10 for v in suites.values()):
            paired.extend(deltas(suites, scalers, indices, rule))
            loo.append(sensitivity(suites, rule))
    table = pd.DataFrame(summary_rows)
    candidates = pd.concat(inputs, ignore_index=True)
    ensure(
        not candidates.duplicated(["rule", "trial", "topology", "uid"]).any(),
        "duplicate",
    )
    if not partial:
        ensure(
            len(rows) == 40
            and len(candidates) == 40000
            and candidates.groupby(["rule", "trial"]).uid.nunique().eq(2000).all()
            and candidates.groupby("rule").size().eq(20000).all(),
            "coverage",
        )
    uid = pd.concat(uid_rows, ignore_index=True).merge(
        groups, on=["uid", "topology"], validate="many_to_one"
    )
    csv(out / "topology.csv", table)
    macro = aggregate(table)
    csv(out / "equal.csv", macro)
    for rule in RULES:
        csv(
            out / (rule + ".csv"), macro[(macro.rule == rule) & (macro.group == "Full")]
        )
    csv(out / "robust.csv", robust_rows)
    csv(out / "device.csv", params)
    csv(out / "gap.csv", gaps)
    csv(out / "rebound.csv", rebound)
    csv(out / "uid.csv.gz", uid)
    csv(out / "parameter_uid.csv.gz", pd.concat(details, ignore_index=True))
    csv(out / "spectre_candidates.csv", candidates)
    if paired:
        csv(out / "paired.csv", paired)
        sens = pd.concat(loo, ignore_index=True)
        csv(out / "leave_one_out.csv.gz", sens)
        flagged = sens.loc[
            (sens["rank"] != sens.rank_without)
            | (sens.overall_rank != sens.overall_rank_without)
        ]
        changed = set(flagged.uid)
        largest = set(pd.DataFrame(robust_rows).max_influence_uid)
        chosen = changed | largest | set(uid[uid.difficulty == "Difficult"].uid)
        cases = uid[uid.uid.isin(chosen)].copy()
        cases["rank_sensitive"] = cases.uid.isin(changed)
        cases["max_influence"] = cases.uid.isin(largest)
        csv(out / "case_pairs.csv", cases)
        csv(
            out / "case_parameters.csv.gz",
            pd.concat([d[d.uid.isin(chosen)] for d in details]),
        )
        csv(out / "directions.csv", directions(table, pd.DataFrame(params)))
    print(len(candidates), "candidate records", out, flush=True)


def directions(table, devices):
    rows = []
    for data, fields, keys in [
        (
            table,
            ["candidate", "continuous", "candidate_core", "z_rmse"],
            ["rule", "topology"],
        ),
        (
            devices,
            ["r2", "median_rel_pct", "mae_si"],
            ["rule", "topology", "parameter"],
        ),
    ]:
        for vals, part in data.groupby(keys):
            meta = dict(zip(keys, vals))
            for k in fields:
                p = part.pivot(index="trial", columns="group", values=k).reindex(
                    CONFIGS
                )
                for label, w in contrasts().items():
                    diff = dict(zip(p.columns, w @ p.to_numpy()))
                    rows.append(
                        dict(
                            **meta,
                            metric=k,
                            contrast=label,
                            **diff,
                            opposite_pass=diff["Full"] * diff.get("OP Pass", np.nan)
                            < 0,
                        )
                    )
    return rows


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument("--out", type=Path, default=Path("recomputed"))
    cli.add_argument("--partial", action="store_true")
    opt = cli.parse_args()
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        process(
            opt.root, opt.root / "reports/UNISIZE-AB-OXF-01/ab01", opt.out, opt.partial
        )
