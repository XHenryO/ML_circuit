"""Offline, paired Step 4A replay. Run with -B from demo. No model/simulator calls."""

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest

DEMO = Path(__file__).resolve().parents[1]
OLD = DEMO / "reports/inverse_step4a_physical_analysis"
DEFAULT = DEMO / "reports/inverse_step4a_stratified_analysis"
RUN = DEMO / "results/inverse/STEP4A/run_20261219T145748Z"
SIM = DEMO.parent / "Inverse-main/dataset/setup/inverse/step4a" / RUN.name
DB = DEMO / "dataset_4abc"
N, R, G = M = ["NN", "Random_GNN", "NN_GNN"]
TOLS = [0.1, 0.25, 0.5, 1, 2]
CASES = ["MP_4A_000767", "PATH_4C_D_001218"]
SEED = 20261220
BOOT = 10000
EPS = 1e-9
KEY = ["candidate_uid", "target_uid", "short", "method", "category", "topology"]
METRICS = [
    "pred200_full",
    "true1201_full",
    "surrogate200_full",
    "abs_gap",
    "true1201_lf",
    "true1201_core",
    "surrogate200_lf",
    "surrogate200_core",
    "true1201_weighted",
]


def csv(p, **kw):
    return pd.read_csv(p, float_precision="round_trip", **kw)


def save(name, rows):
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "tables" / (name + ".csv"), index=False)
    return data


def dump(p, data):
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=lambda v: v.item()),
        encoding="utf8",
    )


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def old_digest():
    return hashlib.sha256(
        b"".join(bytes.fromhex(digest(p)) for p in sorted(OLD.rglob("*")) if p.is_file())
    ).hexdigest()


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def ratio(a, b):
    return a / b if b else np.nan


def db(h):
    return 20 * np.log10(abs(h))


def load():
    from inverse import physical_analysis as pa

    pa.OUT = OUT
    fresh, f, ix, t, p, h, _ = pa.audit()
    x = csv(OLD / "tables/candidate_physical_results.csv")
    z = dict(np.load(OLD / "curves.npz"))
    assert np.array_equal(z["indices"], ix) and np.array_equal(z["frequency_hz"], f)
    for key in [
        "candidate_uid",
        "target_uid",
        "method",
        "category",
        "op",
        "source",
        "ac_valid",
        "init_uid",
        "quantized_si",
        "prediction_row",
    ]:
        assert np.array_equal(fresh[key], x[key]), (
            f"Changed evidence ({key}), refresh baseline in a new directory first"
        )
    for key, v in [
        ("candidate_uid", x.candidate_uid),
        ("target_uid", x.target_uid),
        ("target", t),
        ("pred_db", p["quantized_db"]),
        ("spectre", h),
    ]:
        np.testing.assert_array_equal(z[key], v)
    assert np.isfinite(h).all(1).tolist() == list(x.ac_valid)
    target = db(t)
    measured = db(h)
    pred = p["quantized_db"]
    assert not x.duplicated(["target_uid", "method"]).any()
    x["common"] = x.groupby("target_uid").ac_valid.transform("all")
    x["regular"] = x.category.isin(["core", "ordinary"])
    x["engineering_failure"] = ((~x.success_1) & x.ac_valid).where(x.ac_valid)
    x["abs_gap"] = x.gap200.abs()
    x["init_phase_deg"] = np.angle(z["initial"][:, 0], deg=True)
    x["init_full_lf_real"] = z["initial"][:, 0].real
    raw = {
        "true1201": (measured - target, f),
        "pred200": (pred - target[:, ix], f[ix]),
        "surrogate200": (pred - measured[:, ix], f[ix]),
        "true200": (measured[:, ix] - target[:, ix], f[ix]),
    }
    residual = {}
    for pre, (a, hz) in raw.items():
        err = pa.errs(a, hz)
        masks = pa.masks(hz)
        assert np.all(sum(v for k, v in masks.items() if k != "full") == 1)
        for k, mask in masks.items():
            col = pre + "_" + k
            np.testing.assert_allclose(err[k], x[col], atol=1e-11, rtol=0)
            x[col] = err[k]
            residual[col] = (mask.sum(), np.abs(a[:, mask]).mean(1))
        np.testing.assert_allclose(err.weighted, x[pre + "_weighted"], atol=1e-11)
        residual[pre + "_weighted"] = (len(hz), 0.5 * abs(a).mean(1) + 0.5 * abs(a[:, masks["core"]]).mean(1))
    np.testing.assert_allclose(x.true200_full - x.pred200_full, x.gap200, atol=1e-12)
    for k in TOLS:
        for pre in raw:
            if pre == "surrogate200":
                continue
            val = (x[pre + "_full"] <= k) & (x[pre + "_core"] <= k)
            assert val.equals(x[f"{pre}_ok_{k}"])
        assert (x.ac_valid & x.technical_success & x.op_pass & x[f"true1201_ok_{k}"]).equals(
            x[f"success_{k}"]
        )
    for col in ["gap200", "abs_gap"]:
        residual[col] = (200, x.gap200.abs().values)
    return x, z, residual


def scopes(x):
    sets = {}
    for key, u in [
        ("A1", x[x.category == "core"]),
        ("A2", x[x.category == "ordinary"]),
        ("A3", x[x.regular]),
        ("B", x[~x.regular]),
        ("C", x),
    ]:
        sets[key + "_requests"] = u
        sets[key] = u[u.common]
    d = sets["C"]
    for i, exclude in enumerate([[], CASES[1:], CASES[:1], CASES]):
        sets[f"D{i}"] = d[~d.short.isin(exclude)]
    sets["D4"] = sets["A3"]
    for name, u in sets.copy().items():
        if name in ["A3", "B", "C"]:
            for top, v in u.groupby("topology"):
                sets[name + "_" + top] = v
    return sets


def scope_counts(sets):
    rows = []
    for scope, u in sets.items():
        for name, v in [("all", u), *u.groupby("topology")]:
            pivot = v.pivot(index="target_uid", columns="method", values="ac_valid")
            rows.append(
                dict(
                    scope=scope,
                    topology=name,
                    requested=len(pivot),
                    slots=len(v),
                    valid=v.ac_valid.sum(),
                    **{m: pivot[m].sum() for m in M},
                    nn_random=(pivot[N] & pivot[R]).sum(),
                    nn_opt=(pivot[N] & pivot[G]).sum(),
                    random_opt=(pivot[R] & pivot[G]).sum(),
                    common=pivot.all(axis=1).sum(),
                    missing=",".join(v.loc[~v.ac_valid, "candidate_uid"]),
                )
            )
    save("dataset_scope_summary", rows)


def describe(y):
    v = np.sort(np.asarray(y, float))
    n = len(v)
    q1, med, q3, p90, p95, p99 = np.quantile(v, [0.25, 0.5, 0.75, 0.9, 0.95, 0.99], method="linear")
    k = n // 10
    return {
        "n": n,
        "pooled": rms(v),
        "mean": v.mean(),
        "median": med,
        "std": v.std(ddof=1) if n > 1 else np.nan,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "mad": np.median(abs(v - med)),
        "p75": q3,
        "p90": p90,
        "p95": p95,
        "p99": p99,
        "maximum": v.max(),
        "mean_abs": abs(v).mean(),
        "trim_each": k,
        "trimmed": v[k : n - k].mean(),
        "winsorized": np.clip(v, v[k], v[n - k - 1]).mean(),
    }


def summarize(sets, residual):
    stats = []
    comp = []
    success = []
    fallback = []
    for scope, u in sets.items():
        for m in M:
            w = u[u.method == m]
            g = w[w.ac_valid]
            n = len(w)
            nv = len(g)
            if not nv:
                continue
            ident = {"scope": scope, "method": m}
            rec = dict(
                **ident,
                n=nv,
                requested=n,
                op=g.op_pass.sum(),
                mean_gap=g.gap200.mean(),
                median_gap=g.gap200.median(),
                positive=(g.gap200 > 0).mean(),
                negative=(g.gap200 < 0).mean(),
                actual_mae=g.true1201_mae.mean(),
            )
            for col, (points, ab) in residual.items():
                for subset, v in [("verified", g)] + (
                    [("all_predictions", w)] if col.startswith("pred") and nv < n else []
                ):
                    row = describe(v[col])
                    stats.append(
                        dict(**ident, metric=col, sample=subset, points=points, mae=ab[v.index].mean(), **row)
                    )
                    if subset == "verified":
                        if col.endswith("_full"):
                            for fld in ("pooled", "mean", "median", "p90", "p95", "maximum"):
                                rec[col + "_" + fld] = row[fld]
                        elif col.endswith(("_core", "_lf", "_weighted")):
                            rec[col] = row["pooled"]
            for k in TOLS:
                pr = w[f"pred200_ok_{k}"]
                ok = w[f"success_{k}"]
                ac = w[f"true1201_ok_{k}"]
                v = w.ac_valid
                tp = (ok & pr).sum()
                fp = (pr & v & ~ok).sum()
                fn = (~pr & ok).sum()
                success.append(
                    dict(
                        **ident,
                        tol=k,
                        n=n,
                        valid=nv,
                        unknown=n - nv,
                        op=w.op_pass.sum(),
                        op_rate=w.op_pass.sum() / n,
                        predicted=pr.sum(),
                        pred_rate=pr.mean(),
                        pred_unknown=(pr & ~v).sum(),
                        actual200=w[f"true200_ok_{k}"].sum(),
                        response=ac.sum(),
                        response_rate=ac.mean(),
                        physical=ok.sum(),
                        rate=ok.mean(),
                        upper=(ok.sum() + n - nv) / n,
                        verified_rate=ok.sum() / nv,
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        tn=nv - tp - fp - fn,
                        precision=ratio(tp, tp + fp),
                    )
                )
                rec[f"ok_{k}"] = ok.sum()
            comp.append(rec)
        a, b = [u[u.method == m].set_index("target_uid") for m in [N, G]]
        b = b.loc[a.index]
        for k in TOLS:
            va = a[f"success_{k}"]
            vb = b[f"success_{k}"]
            either = va | vb
            possible = either | ~a.ac_valid | ~b.ac_valid
            fallback.append(
                {
                    "scope": scope,
                    "tol": k,
                    "n": len(a),
                    "nn": va.sum(),
                    "nn_gnn": vb.sum(),
                    "union": either.sum(),
                    "rate": either.mean(),
                    "upper": possible.mean(),
                    "nn_only_verified": (va & ~vb & b.ac_valid).sum(),
                    "added_verified": (~va & vb & a.ac_valid).sum(),
                    "confirmed_both": (va & vb).sum(),
                    "extra_checks_if_nn_known_fail": (~va & a.ac_valid).sum(),
                    "nn_unknown": (~a.ac_valid).sum(),
                }
            )
    save("statistical_metrics", stats)
    save("physical_success_rates", success)
    save("fallback_strategy_analysis", fallback)
    c = save("method_comparison", comp)
    for key, name in [("A3", "regular"), ("B", "difficult"), ("C", "full")]:
        save(name + "_method_comparison", c[c.scope.isin([key, key + "_requests"])])
    save("regular_topology_comparison", c[c.scope.str.startswith("A3_CT") | c.scope.eq("A3_SD-CTLE")])
    for k, pre in [
        ("surrogate_rmse", "surrogate200"),
        ("actual_rmse", "true1201"),
        ("predicted_rmse", "pred200"),
    ]:
        save(
            k + "_comparison",
            c[
                ["scope", "method", "n"]
                + [col for col in c if col.startswith(pre) or col == "actual_mae" and pre == "true1201"]
            ],
        )
    save(
        "prediction_gap_comparison",
        c[
            [
                "scope",
                "method",
                "n",
                "pred200_full_pooled",
                "true200_full_pooled",
                "true1201_full_pooled",
                "surrogate200_full_pooled",
                "mean_gap",
                "median_gap",
                "positive",
                "negative",
            ]
        ],
    )
    sen = c[c.scope.str.startswith("D")].copy()
    for col in [
        "true1201_full_pooled",
        "surrogate200_full_pooled",
        "pred200_full_pooled",
        "true1201_weighted",
    ]:
        sen[col + "_rank"] = sen.groupby("scope")[col].rank()
    save("sensitivity_analysis", sen)
    save("method_ranking_changes", sen[["scope", "method", "n"] + [k for k in sen if k.endswith("rank")]])
    return c


def anomalies(sets):
    flags = []
    limits = []
    ranked = []
    top = []
    loo = []
    for scope in ["C", "A3", "B", "A1", "A2", "D3", "C_requests"]:
        w = sets[scope]
        w = w[w.ac_valid]
        for metric in METRICS:
            for m in M:
                g = w[w.method == m]
                n = len(g)
                v = g[metric].to_numpy()
                keys = {"scope": scope, "method": m, "metric": metric}
                frame = g[KEY + ["engineering_failure"]].copy()
                frame["scope"] = scope
                frame["metric"] = metric
                frame["value"] = v
                frame["zero"] = v == 0
                for scale in ["raw", "log"]:
                    y = v if scale == "raw" else np.log10(np.where(v > 0, v, np.nan))
                    q1, mid, q3 = np.nanquantile(y, [0.25, 0.5, 0.75], method="linear")
                    mad = np.nanmedian(abs(y - mid))
                    iqr = q3 - q1
                    score = 0.67448975 * (y - mid) / mad if mad > 0 else np.full(n, np.nan)
                    limits.append(
                        dict(
                            **keys,
                            scale=scale,
                            n=np.isfinite(y).sum(),
                            q1=q1,
                            median=mid,
                            q3=q3,
                            iqr=iqr,
                            mild=q3 + 1.5 * iqr,
                            extreme=q3 + 3 * iqr,
                            mad=mad,
                            mad_available=mad > 0,
                        )
                    )
                    frame[scale + "_iqr"] = y > q3 + 1.5 * iqr
                    frame[scale + "_far"] = y > q3 + 3 * iqr
                    frame[scale + "_z"] = score
                    frame[scale + "_mad"] = score > 3.5
                frame["statistical"] = frame.raw_iqr | frame.raw_mad
                frame["log_flag"] = frame.log_iqr | frame.log_mad
                frame["extreme"] = frame.raw_far & (frame.raw_mad | frame.log_flag)
                sq = v**2
                total = sq.sum()
                frame["share"] = sq / total if total else np.nan
                frame["relative_to_uniform"] = n * frame.share
                frame["influence"] = (
                    1 - np.sqrt(np.maximum(0, total - sq) / (n - 1)) / rms(v) if total else np.nan
                )
                if n > 10:
                    frame["high_influence"] = (frame.share >= 0.1) | (frame.influence.abs() >= 0.1)
                    frame["dominant"] = frame.share >= 0.5
                else:
                    frame["high_influence"] = frame["dominant"] = np.nan
                flags.append(frame)
                q = frame.sort_values("share", ascending=False, kind="stable").copy()
                q["rank"] = np.arange(n) + 1
                q["cumulative_share"] = q.share.cumsum()
                ranked.append(q)
                top.append(
                    dict(
                        **keys,
                        n=n,
                        **{f"top{k}": q.share.head(k).sum() for k in [1, 2, 3, 5]},
                        top10_n=math.ceil(n * 0.1),
                        top10=q.share.head(math.ceil(n * 0.1)).sum(),
                        leader=q.candidate_uid.iloc[0],
                    )
                )
            if scope.endswith("requests"):
                continue
            mat = w.pivot(index="target_uid", columns="method", values=metric)[M]

            def snapshot(a):
                return np.vstack(
                    [np.sqrt((a * a).mean(0)), a.mean(0), np.median(a, axis=0), np.quantile(a, 0.95, axis=0)]
                )

            base = snapshot(mat.values)
            for i, uid in enumerate(mat.index):
                alt = snapshot(np.delete(mat.values, i, axis=0))
                for l, label in enumerate(["pooled", "mean", "median", "p95"]):
                    orig, new = base[l], alt[l]
                    rec = {
                        "scope": scope,
                        "metric": metric,
                        "target_uid": uid,
                        "stat": label,
                        "ranking": " < ".join(np.array(M)[orig.argsort()]),
                        "after_ranking": " < ".join(np.array(M)[new.argsort()]),
                    }
                    for a, m in enumerate(M):
                        rec[m] = orig[a]
                        rec[m + "_without"] = new[a]
                        rec[m + "_influence"] = ratio(orig[a] - new[a], orig[a])
                    for a, b in [(2, 0), (2, 1), (1, 0)]:
                        key = M[a] + "_minus_" + M[b]
                        rec[key] = orig[a] - orig[b]
                        rec[key + "_without"] = new[a] - new[b]
                    loo.append(rec)
    fl = save("outlier_detection", pd.concat(flags))
    save("outlier_thresholds", limits)
    save("squared_error_contribution", pd.concat(ranked))
    save("contribution_summary", top)
    save("leave_one_out_influence", loo)
    save(
        "flagged_candidates",
        fl[(fl.scope == "C") & (fl.statistical | fl.log_flag | fl.high_influence.eq(True))],
    )
    # Joint removal of targets flagged on actual full RMSE in any method, as secondary regular sensitivity.
    bad = fl[(fl.scope == "A3") & (fl.metric == "true1201_full") & (fl.statistical | fl.log_flag)]
    reg = sets["A3"]
    return reg[~reg.target_uid.isin(bad.target_uid)]


def paired(sets):
    sums = []
    rows = []
    rates = []
    rng = np.random.default_rng(SEED)

    def exact(a, b):
        return binomtest(int(a), int(a + b)).pvalue if a + b else 1

    for scope, u in sets.items():
        if scope.startswith(("A3_CT", "A3_SD", "B_CT", "C_CT", "C_SD")):
            continue
        nn, rand, opt = [u[u.method == m].set_index("target_uid").sort_index() for m in M]
        first = opt[opt.start == 1]
        same = nn.loc[first.index]
        assert (first.init_uid == same.init_uid).all() and (first.init_si == same.init_si).all()
        for code, a, b in [
            ("A", opt, nn),
            ("B", opt, rand),
            ("C", rand, nn),
            ("D", opt, None),
            ("E", first, same),
            ("F", rand, None),
        ]:
            if not len(a):
                continue
            verified = a.ac_valid.copy()
            if b is not None:
                verified &= b.ac_valid
            v = a[verified]
            n = len(v)
            base = a if b is None else b
            oldop = base.init_op.eq("pass") if b is None else base.op_pass
            change = (a.op_pass.astype(int) - oldop.astype(int)).where(verified)
            tag = {
                "scope": scope,
                "comparison": code,
                "n": len(a),
                "valid": n,
                "unavailable": len(a) - n,
                "op_gained": (change == 1).sum(),
                "op_lost": (change == -1).sum(),
            }
            pre = "init1201_" if b is None else "true1201_"
            pp = "initial_pred_" if b is None else "pred200_"
            if not n:
                continue
            strata = v.reset_index().groupby(["topology", "category"]).indices.values()
            index = np.hstack([rng.choice(z, size=(BOOT, len(z))) for z in strata])

            def interval(d, index=index, n=n, strata=strata):
                return (
                    np.quantile(np.asarray(d)[index].mean(1), [0.025, 0.975])
                    if n >= 4 and len(strata) < n
                    else [np.nan, np.nan]
                )

            for band in ["full", "core", "weighted"]:
                orig = base[pre + band]
                after = a["true1201_" + band]
                delta = orig - after
                pred = base[pp + band] - a["pred200_" + band]
                gain = delta[verified]
                rel = gain / orig[verified].where(orig[verified] > 1e-6)
                pos = (gain > EPS).sum()
                neg = (gain < -EPS).sum()
                lo, hi = interval(gain)
                sums.append(
                    dict(
                        **tag,
                        metric=band,
                        improved=pos,
                        worsened=neg,
                        tied=n - pos - neg,
                        improved_rate=pos / n,
                        mean_gain=gain.mean(),
                        median_gain=gain.median(),
                        mean_relative=rel.mean(),
                        median_relative=rel.median(),
                        pooled_before=rms(orig[verified]),
                        pooled_after=rms(after[verified]),
                        ci_low=lo,
                        ci_high=hi,
                        pred_improved=((pred > EPS) & verified).sum(),
                        converted=((pred > EPS) & (delta > EPS)).sum(),
                        reversal=((pred > EPS) & (delta < -EPS)).sum(),
                        sign_p=exact(pos, neg),
                    )
                )
                rows.append(
                    pd.DataFrame(
                        {
                            "scope": scope,
                            "comparison": code,
                            "metric": band,
                            "available": verified,
                            "candidate_uid": a.candidate_uid,
                            "reference": base.init_uid if b is None else base.candidate_uid,
                            "before": orig,
                            "after": after,
                            "predicted_gain": pred,
                            "gain": delta,
                            "op_change": change,
                        }
                    ).reset_index()
                )
            for k in TOLS:
                before = oldop & (base[pre + "full"] <= k) & (base[pre + "core"] <= k)
                change = (a[f"success_{k}"].astype(int) - before.astype(int))[verified]
                plus = (change == 1).sum()
                minus = (change == -1).sum()
                lo, hi = interval(change)
                rates.append(
                    dict(
                        **tag,
                        tol=k,
                        gained=plus,
                        lost=minus,
                        rate_gain=change.mean(),
                        ci_low=lo,
                        ci_high=hi,
                        mcnemar=exact(plus, minus),
                    )
                )
    save("paired_improvement", pd.concat(rows))
    summary = save("paired_bootstrap", sums)
    save("initialization_gain_analysis", summary[summary.comparison.isin(list("DEF"))])
    save("paired_success", rates)


def run():
    global OUT
    if not __debug__:
        raise RuntimeError("Do not disable checks")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT)
    args = ap.parse_args()
    OUT = args.out.resolve()
    if OUT == DEFAULT and OUT.exists() and not (OUT / "run_metadata.json").exists():
        assert (OUT / "tables/candidate_metrics.csv").exists() and not (OUT / "report.md").exists()
    else:
        OUT.mkdir()
    for sub in ["tables", "figures", "cases", "abnormal_cases"]:
        (OUT / sub).mkdir(exist_ok=True)
    before = old_digest()
    x, z, res = load()
    sets = scopes(x)
    sets["A3_posthoc"] = anomalies(sets)
    scope_counts(sets)
    c = summarize(sets, res)
    paired(sets)
    save("difficult_target_comparison", sets["B_requests"])
    save("candidate_metrics", x)
    from inverse.stratified_path import investigate

    investigate(OUT, x, z)
    proxy = []
    rng = np.random.default_rng(SEED)
    for key in ["A1", "A2", "A3", "B", "C", "D1", "D2", "D3"]:
        w = (
            sets[key]
            .pivot(index=["target_uid", "topology", "category"], columns="method", values="surrogate200_full")
            .reset_index()
        )
        idx = np.hstack(
            [rng.choice(v, size=(BOOT, len(v))) for v in w.groupby(["topology", "category"]).indices.values()]
        )
        for compare in [N, R]:
            v = w[G].values
            u = w[compare].values
            delta = np.sqrt(np.mean(v[idx] ** 2, 1)) - np.sqrt(np.mean(u[idx] ** 2, 1))
            lo, hi = np.quantile(delta, [0.025, 0.975])
            proxy.append(
                {
                    "scope": key,
                    "comparator": compare,
                    "n": len(w),
                    "delta_gnn_minus_other": rms(v) - rms(u),
                    "lower": lo,
                    "upper": hi,
                    "median_delta": np.median(v - u),
                    "wins": (v < u).sum(),
                }
            )
    save("proxy_paired", proxy)
    save(
        "risk_indicators",
        csv(OUT / "tables/training_density.csv").merge(
            x[
                [
                    "candidate_uid",
                    "target_uid",
                    "init_peaking_db",
                    "pred200_full",
                    "pred200_lf",
                    "op",
                    "init_lf_gain_db",
                    "category",
                ]
            ],
            on="candidate_uid",
            validate="one_to_one",
        ),
    )
    from inverse.stratified_figures import overview

    overview(OUT)
    assert old_digest() == before
    dump(
        OUT / "run_metadata.json",
        {
            "run_id": RUN.name,
            "utc": datetime.now(UTC).isoformat(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "seed": SEED,
            "bootstrap": BOOT,
            "args": sys.argv[1:],
            "v1_digest": before,
            "manifest": digest(RUN / "spectre_candidate_manifest.json"),
            "curves": digest(OLD / "curves.npz"),
            "inputs": {
                p.relative_to(DEMO.parent).as_posix(): digest(p)
                for p in [
                    *Path(__file__).parent.glob("stratified*.py"),
                    *SIM.glob("*/summary.json"),
                    *SIM.glob("*/identity.json"),
                    DB / "manifest.json",
                ]
            },
        },
    )
    dump(
        OUT / "analysis_summary.json",
        {
            "available": int(x.ac_valid.sum()),
            "op_pass": int(x.op_pass.sum()),
            "missing": x[~x.ac_valid].candidate_uid.tolist(),
            "common": int(x.common.sum() // 3),
            "comparison": json.loads(c.to_json(orient="records", double_precision=12)),
        },
    )
    print(
        c.loc[
            c.scope.isin(["A3", "B", "C", "D3"]),
            ["scope", "method", "n", "surrogate200_full_pooled", "true1201_full_pooled", "ok_1"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
