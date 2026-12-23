"""Portable review with numpy and pandas only. No training data, GPU or weights."""

import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

P = ["gnn01", "gnnabc", "modelc"]
V = ["F0", "F1", "F2", "F3"]
S = [44, 45, 46]
K = ["final", "best_freq_gnn01", "best_param", "best_freq_gnnabc", "best_freq_modelc"]
TH = [0.1, 0.25, 0.5, 1.0, 2.0]
PAIRS = [
    ("F1", "F0"),
    ("F2", "F0"),
    ("F3", "F0"),
    ("F2", "F1"),
    ("F3", "F1"),
    ("F3", "F2"),
]


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def csv(p):
    return pd.read_csv(p, float_precision="round_trip",low_memory=False)


def write(p, x):
    df = x if isinstance(x, pd.DataFrame) else pd.DataFrame(x)
    df.to_csv(
        p,
        index=False,
        compression={"method": "gzip", "mtime": 0} if p.suffix == ".gz" else None,
    )
    return df


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def curves(b, key, proxy):
    p = b / "curves" / f"{key}_{proxy}.bin.gz"
    raw = gzip.decompress(p.read_bytes())
    v = np.frombuffer(raw, dtype="<f8" if len(raw) == 800000 else "<f4").reshape(
        500, 200
    )
    if v.dtype.itemsize == 4:
        scale = csv(b / "decoder.csv")
        v = v * scale[proxy + "_scale"].to_numpy() + scale[proxy + "_mean"].to_numpy()
    check(np.isfinite(v).all(), p)
    return v


def describe(a):
    return dict(
        mean=a.mean(),
        pooled=np.sqrt((a * a).mean()),
        median=np.median(a),
        sd=a.std(ddof=1),
        p90=np.quantile(a, 0.9),
        p95=np.quantile(a, 0.95),
        max=a.max(),
    )


def anomaly(a):
    q1, q3 = np.quantile(a, [0.25, 0.75])
    med = np.median(a)
    mad = np.median(abs(a - med))
    bounds = [q3 + 1.5 * (q3 - q1), q3 + 3 * (q3 - q1), med + 3.5 * 1.4826 * mad]
    masks = [a > x for x in bounds]
    top = np.sort(a**2)[::-1]
    loo = (a.sum() - a) / (len(a) - 1)
    return (
        dict(
            iqr_limit=bounds[0],
            extreme_limit=bounds[1],
            mad_limit=bounds[2],
            iqr=masks[0].sum(),
            extreme=masks[1].sum(),
            mad=masks[2].sum(),
            loo_low=loo.min(),
            loo_high=loo.max(),
            **{f"top{n}_pct": 100 * top[:n].sum() / top.sum() for n in [1, 3, 5, 10]},
        ),
        masks,
        loo,
    )


def aggregate(df, keys):
    cols = [c for c in df.select_dtypes("number") if c not in [*keys, "seed"]]
    a = df.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    a.columns = ["_".join(i) for i in a.columns]
    return a.reset_index()


def history(b, out):
    frames = []
    summ = []
    mapping = csv(b / "checkpoints.csv")
    for r in read(b / "plan.json")["index"]:
        name = r["name"]
        h = csv(b / "histories" / (name + ".csv"))
        tag = dict(name=name, seed=r["seed"], variant=r["variant"])
        check(
            np.array_equal(h.epoch, np.arange(1, 301))
            and h.steps.iloc[-1] == 37500
            and np.isfinite(h.select_dtypes("number")).all().all(),
            "history",
        )
        check(
            np.allclose(
                h.online_total,
                h.online_param + r["lam"] * h.online_freq,
                atol=1e-12,
                rtol=1e-12,
            ),
            "loss",
        )
        for k, col in read(b / "plan.json")["selection"].items():
            ep = mapping.query("name==@name and checkpoint==@k").epoch.item()
            check(ep == h[col].argmin() + 1, "selection")
        for col in (
            ["param", "z", "freq"] + [p + "_full" for p in P] + [p + "_core" for p in P]
        ):
            v = h["val_" + col].to_numpy()
            tr = h["train_" + col].to_numpy()
            if not v.any():
                continue
            j = int(v.argmin())
            summ.append(
                dict(
                    **tag,
                    metric=col,
                    best=v[j],
                    epoch=j + 1,
                    last=v[-1],
                    first105=np.flatnonzero(v <= 1.05 * v[j])[0] + 1,
                    within105=(v <= 1.05 * v[j]).sum(),
                    tail50=v[-50:].mean(),
                    rebound_pct=(v[-1] / v[j] - 1) * 100,
                    gap_best=v[j] - tr[j],
                    gap_final=v[-1] - tr[-1],
                    z_at_best=h.val_z.iloc[j],
                    outside_at_best=h.val_outside.iloc[j],
                    z_increase=h.val_z.iloc[j] - h.val_z.min(),
                    delta_from_z_best=v[j] - v[h.val_z.argmin()],
                    epoch_distance=abs(j - h.val_z.argmin()),
                    grad_max=h.grad_max.max(),
                )
            )
        frames.append(h.assign(**tag))
    f = pd.concat(frames, ignore_index=True)
    check(
        (f.groupby(["seed", "epoch"])[["uid_sha", "rng_sha", "lr"]].nunique() == 1)
        .all()
        .all(),
        "seed streams",
    )
    df = write(out / "learning.csv", summ)
    write(out / "learning_summary.csv", aggregate(df, ["variant", "metric"]))
    return f


def rebuild(b, out):
    out.mkdir(parents=True, exist_ok=True)
    hist = history(b, out)
    gradient_rows = []
    for model, run in hist.groupby("name"):
        for stage, window in [
            ("warmup", run.iloc[:25]),
            ("middle", run.iloc[25:250]),
            ("tail", run.iloc[250:]),
        ]:
            for col in [
                "online_grad_norm",
                "grad_max",
                "val_z",
                "val_outside",
                "val_boundary",
            ]:
                a = window[col].to_numpy()
                stats, flags, _ = anomaly(a)
                gradient_rows.append(
                    dict(
                        model=model,
                        stage=stage,
                        metric=col,
                        median=np.median(a),
                        peak=a.max(),
                        peak_epoch=window.epoch.iloc[a.argmax()],
                        iqr=stats["iqr"],
                        extreme=stats["extreme"],
                        mad=stats["mad"],
                        epochs=" ".join(map(str, window.epoch[flags[1]].tolist())),
                    )
                )
    write(out / "training_anomalies.csv", gradient_rows)
    g = csv(b / "groups.csv")
    ids = g.uid.to_numpy()
    hz = csv(b / "axis.csv").frequency_hz.to_numpy()
    core = (hz >= 1e10) & (hz <= 4e10)
    check(
        g.common_clean.all() and len(set(ids)) == 500 and core.sum() == 20, "identity"
    )
    groups = {
        "Full": np.ones(500, bool),
        **{k: (g.difficulty == k).to_numpy() for k in ["Regular", "Difficult"]},
    }
    target = curves(b, "shared", "target")
    plan = read(b / "plan.json")
    scale = plan["scaler"]
    ck = csv(b / "checkpoints.csv")
    par = csv(b / "candidates.csv.gz")
    check(
        len(par) == 30000
        and len(ck) == 60
        and par.groupby(["model_id", "checkpoint"]).target_uid.nunique().eq(500).all(),
        "candidates",
    )
    samples = []
    outliers = []
    metrics = []
    success = []
    freq = []
    sensitivity = []
    u = {}
    bad = {}
    agreements = []
    devices = []
    for r in [None, *ck.itertuples()]:
        if r is None:
            key = "truth"
            tag = dict(variant="reference", seed=0, checkpoint="truth", epoch=0)
            aux = {}
        else:
            tag = dict(
                variant=r.variant, seed=r.seed, checkpoint=r.checkpoint, epoch=r.epoch
            )
            key = r.name + "_" + str(r.epoch)
            a = par[(par.model_id == r.name) & (par.checkpoint == r.checkpoint)]
            check(
                np.array_equal(a.target_uid, ids)
                and (a.model_sha256 == r.model_sha256).all(),
                "parameter order",
            )

            def block(prefix):
                return a[[prefix + "_" + n for n in scale["names"]]].to_numpy()

            raw, truth, cont, cand = map(
                block, ["raw", "truth", "continuous", "candidate"]
            )
            z = block("output").astype(np.float32) * scale["mixed_scale"] + scale["mixed_mean"]
            z[:, 2:] = np.exp(z[:, 2:])
            check(
                np.allclose(z, raw, atol=0, rtol=1e-12)
                and np.array_equal(cont, np.clip(raw, scale["lower"], scale["upper"])),
                "decode",
            )
            step = np.array(scale["step"])
            discrete = step > 0
            boxes = np.array([scale["boxes"][n] for n in sorted(scale["boxes"])])
            lo, hi = boxes.transpose(2, 0, 1)
            rounded = raw.copy()
            rounded[:, discrete] = (
                np.rint(raw[:, discrete] / step[discrete]) * step[discrete]
            )
            l = lo.copy()
            h = hi.copy()
            l[:, discrete] = (
                np.ceil(lo[:, discrete] / step[discrete] - 1e-8) * step[discrete]
            )
            h[:, discrete] = (
                np.floor(hi[:, discrete] / step[discrete] + 1e-8) * step[discrete]
            )
            pts = np.clip(rounded[:, None], l, h)
            cost = (((pts - raw[:, None]) / scale["scale"]) ** 2).sum(2)
            cost[:, (l > h).any(1)] = np.inf
            check(
                np.array_equal(cand, pts[np.arange(len(raw)), cost.argmin(1)]), "grid"
            )
            errors = ((raw - truth) / scale["scale"]) ** 2
            aux = dict(
                z=errors.mean(1),
                outside=(raw != cont).any(1),
                clamp=(raw != cont).mean(1),
                joint=a.joint_out.to_numpy(),
                boundary=a.boundary.to_numpy(),
                distance=a.distance.to_numpy(),
                projection=(raw != cand).any(1),
            )
            check(np.isclose(aux["z"].mean(), r.val_z, rtol=1e-12), "z")
            for grp, mask in groups.items():
                for j, n in enumerate(scale["names"]):
                    er = raw[mask, j] - truth[mask, j]
                    devices.append(
                        dict(
                            **tag,
                            group=grp,
                            parameter=n,
                            z_mse=errors[mask, j].mean(),
                            share=errors[mask, j].sum() / errors[mask].sum(),
                            mae_si=abs(er).mean(),
                            r2=1
                            - (er**2).sum()
                            / ((truth[mask, j] - truth[mask, j].mean()) ** 2).sum(),
                            boundary_raw=(raw[mask, j] != cont[mask, j]).mean(),
                        )
                    )
        preds = {p: curves(b, key, p) for p in P}
        spread = {
            p + "_" + q: np.sqrt(((preds[p] - preds[q]) ** 2).mean(1))
            for p, q in itertools.combinations(P, 2)
        }
        diff = np.max(list(spread.values()), axis=0)
        values = {}
        for p, y in preds.items():
            e = y - target
            vals = dict(
                full=np.sqrt((e**2).mean(1)), core=np.sqrt((e[:, core] ** 2).mean(1))
            )
            values[p] = vals["full"]
            if r:
                for k, v in vals.items():
                    check(
                        abs(v.mean() - getattr(r, "val_" + p + "_" + k)) < 1e-12
                        and np.allclose(a[p + "_" + k], v, atol=1e-12, rtol=0),
                        "RMSE",
                    )
            label = dict(**tag, proxy=p)
            fields = dict(
                **label,
                uid=ids,
                sample_id=g.sample_id,
                difficulty=g.difficulty,
                **vals,
                **aux,
                **spread,
                max_disagreement=diff,
            )
            freq.append(
                pd.DataFrame(
                    dict(
                        **label,
                        hz=hz,
                        mae=abs(e).mean(0),
                        bias=e.mean(0),
                        rmse=np.sqrt((e * e).mean(0)),
                        p95_abs=np.quantile(abs(e), 0.95, axis=0),
                    )
                )
            )
            for grp, mask in groups.items():
                unit = dict(**label, group=grp, n=mask.sum())
                row = dict(
                    **unit,
                    disagreement=diff[mask].mean(),
                    **{k: v[mask].mean() for k, v in aux.items()},
                )
                for k, v in vals.items():
                    o, masks, loo = anomaly(v[mask])
                    outliers.append(dict(**unit, metric=k, **o))
                    if grp == "Full":
                        fields.update(
                            {
                                k + "_iqr": masks[0],
                                k + "_extreme": masks[1],
                                k + "_mad": masks[2],
                                k + "_loo": loo,
                            }
                        )
                        if r:
                            key2 = (r.checkpoint, p, k)
                            u[key2 + (r.variant, r.seed)] = v
                            bad[key2] = (
                                bad.get(key2, np.zeros(500, bool)) | masks[0] | masks[2]
                            )
                    for n, x in describe(v[mask]).items():
                        row[k + "_" + n] = x
                    row[k + "_mae"] = abs(
                        e[mask] if k == "full" else e[mask][:, core]
                    ).mean()
                metrics.append(row)
                for threshold in TH:
                    counts = {
                        k: int((v[mask] <= threshold).sum())
                        for k, v in {**vals, "both": np.maximum(*vals.values())}.items()
                    }
                    success.append(
                        dict(
                            **unit,
                            threshold=threshold,
                            **counts,
                            **{
                                k + "_pct": 100 * v / mask.sum()
                                for k, v in counts.items()
                            },
                        )
                    )
            samples.append(pd.DataFrame(fields))
        for p, q in itertools.combinations(P, 2):
            agreements.append(
                dict(
                    **tag,
                    left=p,
                    right=q,
                    spearman=pd.Series(values[p])
                    .rank()
                    .corr(pd.Series(values[q]).rank()),
                    mean_curve_distance=spread[p + "_" + q].mean(),
                    max_curve_distance=spread[p + "_" + q].max(),
                )
            )
    # Diagnose tails before ranking. Preserve all original observations.
    write(out / "outliers.csv", outliers)
    per = write(out / "per_uid.csv.gz", pd.concat(samples, ignore_index=True))
    write(out / "agreement.csv", agreements)
    write(out / "devices.csv", devices)
    write(out / "frequency.csv.gz", pd.concat(freq, ignore_index=True))
    df = write(out / "cross.csv", metrics)
    write(out / "forward.csv", df[df.variant == "reference"])
    rate = write(out / "success.csv", success)
    for f, title, extra in [(df, "cross", []), (rate, "success", ["threshold"])]:
        agg = aggregate(
            f[f.variant != "reference"],
            ["checkpoint", "group", "variant", "proxy"] + extra,
        )
        if title == "cross":
            for k in ["full", "core"]:
                agg[k + "_rank"] = agg.groupby(["checkpoint", "group", "proxy"])[
                    k + "_mean_mean"
                ].rank(method="min")
        write(out / (title + "_summary.csv"), agg)
    boot = []
    rng = np.random.default_rng(440246)
    for grp, mask in groups.items():
        n = int(mask.sum())
        draws = plan["config"]["bootstrap"]
        ix = rng.integers(n, size=(draws, n))
        for key2, drop in bad.items():
            rule, p, k = key2
            tag = dict(checkpoint=rule, proxy=p, metric=k, group=grp)
            block = {v: np.stack([u[key2 + (v, s)][mask] for s in S]) for v in V}
            keep = ~drop[mask]
            for v in V:
                vals = block[v].mean(0)
                sensitivity.append(
                    dict(
                        **tag,
                        variant=v,
                        retained=int(keep.sum()),
                        original=vals.mean(),
                        trimmed=vals[keep].mean() if keep.any() else np.nan,
                    )
                )
            for v, base in PAIRS:
                diff = block[v] - block[base]
                delta = diff.mean(0)
                loo = (delta.sum() - delta) / (n - 1)
                low, high = np.quantile(delta[ix].mean(axis=1), [0.025, 0.975])
                boot.append(
                    dict(
                        **tag,
                        variant=v,
                        baseline=base,
                        delta=delta.mean(),
                        median=np.median(delta),
                        win_pct=(delta < 0).mean() * 100,
                        low=low,
                        high=high,
                        seed_wins=(diff.mean(1) < 0).sum(),
                        **{f"seed{s}": x for s, x in zip(S, diff.mean(1))},
                        seed_delta_sd=diff.mean(1).std(ddof=1),
                        loo_min=loo.min(),
                        loo_max=loo.max(),
                        influential_uid=ids[mask][np.argmax(abs(loo - delta.mean()))],
                        trim_delta=delta[keep].mean() if keep.any() else np.nan,
                    )
                )
    write(out / "paired.csv", boot)
    write(out / "sensitivity.csv", sensitivity)
    diagnostics = []
    rankings = []
    flagged = []
    for rule in K:
        subset = per[per.checkpoint == rule]
        for grp in groups:
            dat = subset if grp == "Full" else subset[subset.difficulty == grp]
            for s in [*S, 0]:
                records = dat if not s else dat[dat.seed == s]
                by = records.pivot_table(
                    index=["variant", "uid"], columns="proxy", values="full"
                ).loc[:, P]
                mean = by.groupby(level=0).mean()
                for v, p in zip(V[1:], P):
                    gain = mean.loc["F0"] - mean.loc[v]
                    foreign = gain.drop(p)
                    err = by.loc[v] - by.loc["F0"]
                    diagnostics.append(
                        dict(
                            checkpoint=rule,
                            group=grp,
                            seed=s,
                            variant=v,
                            source=p,
                            own_gain=gain[p],
                            transfer_gain=foreign.mean(),
                            own_advantage=gain[p] - foreign.mean(),
                            worst_gain=gain.min(),
                            all_improve_pct=100 * (err < 0).all(axis=1).mean(),
                            own_only_pct=100
                            * (
                                (err[p] < 0) & (err.drop(columns=p) >= 0).all(axis=1)
                            ).mean(),
                            average_rmse=mean.loc[v].mean(),
                            range_rmse=mean.loc[v].max() - mean.loc[v].min(),
                            mean_worst_uid=by.loc[v].max(axis=1).mean(),
                        )
                    )
                win = pd.DataFrame(
                    {p: by[p].unstack("variant").idxmin(axis=1) for p in P}
                )
                rankings.append(
                    dict(
                        checkpoint=rule,
                        group=grp,
                        seed=s,
                        all_agree_pct=100 * win.nunique(axis=1).eq(1).mean(),
                        **{
                            p + "_" + q: 100 * win[p].eq(win[q]).mean()
                            for p, q in itertools.combinations(P, 2)
                        },
                    )
                )
        f = subset[subset.proxy == "gnn01"]
        for (v, s), frame in f.groupby(["variant", "seed"]):
            flagged.append(
                frame.nlargest(10, "max_disagreement")[
                    [
                        "variant",
                        "seed",
                        "checkpoint",
                        "epoch",
                        "uid",
                        "sample_id",
                        "difficulty",
                        "max_disagreement",
                        "gnn01_gnnabc",
                        "gnn01_modelc",
                        "gnnabc_modelc",
                        "outside",
                        "boundary",
                        "z",
                    ]
                ]
            )
    write(out / "transfer.csv", diagnostics)
    write(out / "ranking.csv", rankings)
    write(out / "disagreements.csv", pd.concat(flagged, ignore_index=True))
    print(
        "Recomputed 60 checkpoints, 3 evaluators, 500 paired targets,",
        len(boot),
        "contrasts.",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("recomputed"))
    args = ap.parse_args()
    b = Path(__file__).resolve().parent
    for line in (b / "SHA256SUMS.txt").read_text().splitlines():
        h, f = line.split("  ", 1)
        check(sha(b / f) == h, f)
    check(
        args.out.resolve() != (b / "tables").resolve(),
        "choose a separate output directory",
    )
    rebuild(b, args.out)
    for p in (b / "tables").glob("*.csv*"):
        pd.testing.assert_frame_equal(
            csv(p), csv(args.out / p.name), rtol=1e-10, atol=1e-12
        )
    print("All analysis tables match.")
