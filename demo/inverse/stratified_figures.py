"""Render stratified figures and case notes from exported tables only."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from inverse.stratified_analysis import DEFAULT, TOLS, G, M, N, R

C = {N: "#2466ae", R: "#db7918", G: "#008168", "target": "#111827"}
red = "#bf3647"
ink = "#15324a"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "grid.alpha": 0.22,
        "pdf.fonttype": 42,
        "axes.titlepad": 9,
    }
)


def canvas(n, m, title, note, w=12, h=3.4):
    fig, a = plt.subplots(n, m, figsize=(w, h * n + 1.12), squeeze=False)
    for y, txt, size in [(0.31, title, 16), (0.66, note, 9)]:
        fig.text(
            0.046,
            1 - y / fig.get_figheight(),
            txt,
            fontsize=size,
            weight="bold" if size > 10 else "regular",
            va="center",
            color=ink,
        )
    return fig, a.ravel()


def finish(fig, path):
    fig.tight_layout(rect=(0.015, 0.01, 0.985, 1 - 0.82 / fig.get_figheight()), h_pad=2, w_pad=2)
    for ext in ["png", "pdf"]:
        fig.savefig(path.with_suffix("." + ext), dpi=320, facecolor="white")
    plt.close(fig)


def gridbar(a, df, field, labels, title, log=False):
    for i, m in enumerate(M):
        u = df[df.method == m].set_index("scope").loc[list(labels)]
        rect = a.bar(np.arange(len(u)) + 0.25 * (i - 1), u[field], 0.232, label=m, color=C[m])
        a.bar_label(rect, fmt="%.2f", fontsize=8, padding=3)
    a.set_xticks(range(len(labels)), labels.values())
    a.set_title(title)
    if log:
        a.set_yscale("log")
    a.set_ylim(top=a.get_ylim()[1] * (1.7 if log else 1.25))


def overview(out):
    def read(name):
        return pd.read_csv(out / "tables" / (name + ".csv"))

    x = read("candidate_metrics")
    u = x[x.common]
    reg = u[u.regular]
    c = read("method_comparison")
    rates = read("physical_success_rates")
    flags = read("outlier_detection")
    scopes = {"A3": "Regular (32)", "B": "Difficult (6)", "C": "Full (38)"}
    figures = out / "figures"
    note = "Common targets, OP failures retained in errors  |  Physical: 1,201 points   ·   Surrogate: 200 points   ·   Yield: dual threshold + OP"
    fig, a = canvas(2, 2, "01    Typical performance and tail risk", note)
    for ax, key, name in zip(
        a,
        ["surrogate200_full_pooled", "true1201_full_pooled", "true1201_full_median", "rate"],
        [
            "Surrogate RMSE (dB, log)",
            "Actual RMSE (dB, log)",
            "Median actual RMSE (dB)",
            "Physical success at 0.25 dB",
        ],
    ):
        gridbar(ax, c if key != "rate" else rates[rates.tol == 0.25], key, scopes, name, "pooled" in key)
    a[3].legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    finish(fig, figures / "01_strata")
    fig, a = canvas(2, 3, "02    Distribution of physical matching errors", note, w=13)
    for i, (k, title) in enumerate(scopes.items()):
        q = reg if i == 0 else u[~u.regular] if i == 1 else u
        vals = [q[q.method == m].true1201_full for m in M]
        a[i].boxplot(vals, tick_labels=M, showfliers=False, medianprops={"color": ink})
        for j, m in enumerate(M):
            v = vals[j]
            a[i].scatter(j + 1 + np.linspace(-0.13, 0.13, len(v)), v, color=C[m], s=15, alpha=0.78)
            a[i + 3].step(
                np.sort(v), np.arange(1, len(v) + 1) / len(v), where="post", color=C[m], label=m, lw=2
            )
        a[i].set(title=title, ylabel="Sample RMSE (dB)", yscale="log")
        a[i + 3].set(xscale="log", xlabel="Full RMSE (dB)", ylabel="ECDF")
    a[3].legend()
    finish(fig, figures / "02_distribution")
    fig, a = canvas(2, 2, "03    Regular designs and difficult queries", note, w=13)
    labs = {"A3_" + k: k for k in x.topology.unique()}
    for ax, key, title in zip(
        a,
        ["true1201_full_pooled", "surrogate200_full_pooled"],
        ["Regular: actual RMSE (dB, log), n=8 each", "Regular: surrogate RMSE (dB), n=8 each"],
    ):
        gridbar(ax, c, key, labs, title, ax == a[0])
    for ax, fld, title in zip(
        a[2:], ["true1201_full", "surrogate200_full"], ["Difficult: actual RMSE", "Difficult: surrogate RMSE"]
    ):
        q = x[~x.regular]
        ids = q.short.unique()
        for i, m in enumerate(M):
            v = q[q.method == m].set_index("short").loc[ids, fld]
            ax.scatter(np.arange(len(v)) + 0.15 * (i - 1), v, label=m, c=C[m])
        ax.set_xticks(range(8), ids, rotation=32, ha="right", fontsize=8)
        ax.set(yscale="log", ylabel="dB", title=title + " (8 requested, SD incomplete)")
        ax.legend(ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.02))
        ax.set_ylim(top=ax.get_ylim()[1] * 3)
    finish(fig, figures / "03_topology")
    fig, a = canvas(2, 3, "04    Physical yield and predicted passes", note, w=13)
    for i, (k, title) in enumerate(scopes.items()):
        for m in M:
            v = rates[(rates.scope == k) & (rates.method == m)]
            a[i].plot(v.tol, v.rate, "o-", label=m, color=C[m])
            a[i + 3].plot(v.tol, v.pred_rate - v.rate, "o-", label=m, color=C[m])
        a[i].set(title=title, ylim=(-0.05, 1.06), ylabel="Physical success")
        a[i + 3].axhline(0, color=ink, lw=0.8)
        a[i + 3].set(ylabel="Predicted minus physical")
    for ax in a:
        ax.set_xscale("log")
        ax.set_xticks(TOLS, ["0.1", "0.25", "0.5", "1", "2"])
        ax.set_xlabel("Dual threshold (dB)")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    a[3].legend(fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    finish(fig, figures / "04_success")
    fig, a = canvas(
        2,
        3,
        "05    Error concentration across common targets",
        "38 per method  |  Ranks within each method, no OP filter  |  Dots: samples    Curves: cumulative share of squared error",
        w=13,
    )
    for i, (metric, title) in enumerate(
        [
            ("pred200_full", "Predicted (200)"),
            ("true1201_full", "Physical (1,201)"),
            ("surrogate200_full", "Surrogate (200)"),
        ]
    ):
        for m in M:
            v = flags[(flags.scope == "C") & (flags.method == m) & (flags.metric == metric)].sort_values(
                "value", ascending=False
            )
            ii = np.arange(1, len(v) + 1)
            a[i].scatter(ii, v.value, s=13, c=C[m], label=m)
            a[i + 3].plot(ii, v.share.cumsum(), color=C[m], label=m)
        a[i].set(title=title, yscale="log", ylabel="Full RMSE (dB)", xlabel="Rank, largest first")
        a[i + 3].set(xlabel="Top k samples", ylabel="Cumulative share")
        a[i + 3].yaxis.set_major_formatter(PercentFormatter(1))
    a[3].legend()
    finish(fig, figures / "05_pareto")
    fig, a = canvas(
        2,
        2,
        "06    Who drives the pooled error?",
        "NN_GNN, n=38  |  No OP filter  |  Full extent, symmetric log scale   ·   Highlight: two Path queries",
        w=13,
    )
    for i, (metric, title) in enumerate(
        [("true1201_full", "Physical, 1,201 points"), ("surrogate200_full", "Surrogate, 200 points")]
    ):
        v = flags[(flags.scope == "C") & (flags.method == G) & (flags.metric == metric)].nlargest(12, "share")
        for j, (key, label) in enumerate(
            [("share", "Squared error share"), ("influence", "Leave-one-out influence")]
        ):
            ax = a[i + 2 * j]
            ax.bar(
                v.candidate_uid.str[-3:],
                v[key],
                color=[red if cid in ["S4A_117", "S4A_120"] else C[G] for cid in v.candidate_uid],
            )
            ax.set_yscale("symlog", linthresh=0.005)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            ax.set(xlabel="Candidate suffix · top 12 by share", ylabel=label, title=title)
    finish(fig, figures / "06_influence")
    fig, a = canvas(
        2,
        2,
        "07    Matched exclusions and ranking reversals",
        "D0 all 38   ·   D1 omit 120   ·   D2 omit 117   ·   D3 omit both   ·   D4 regular 32  |  All three methods omit the same targets",
    )
    q = read("sensitivity_analysis")
    for i, (key, label) in enumerate(
        [
            ("surrogate200_full_pooled", "Surrogate, 200 points"),
            ("true1201_full_pooled", "Physical, 1,201 points"),
        ]
    ):
        for m in M:
            v = q[q.method == m]
            a[i].plot(v.scope, v[key], "o-", color=C[m], label=m)
            a[i + 2].plot(v.scope, v[key + "_rank"], "o-", color=C[m], label=m)
        a[i].set(yscale="log", title=label, ylabel="Pooled RMSE (dB)")
        a[i + 2].set(ylim=(3.18, 0.82), yticks=[1, 2, 3], ylabel="Rank (lower is better)")
    a[2].legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    finish(fig, figures / "07_sensitivity")
    fig, a = canvas(
        2,
        2,
        "08    Outlier rules and proxy accuracy",
        "Common 38 each, OP failures retained  |  Red outlines: flagged by the indicated rule  |  Dashed: upper 1.5 IQR fence",
    )
    for i, scale in enumerate(["raw", "log"]):
        for j, m in enumerate(M):
            v = flags[(flags.scope == "C") & (flags.metric == "surrogate200_full") & (flags.method == m)]
            vals = v.value if i == 0 else np.log10(v.value)
            ids = j + np.linspace(-0.17, 0.17, len(v))
            flag = v.statistical if i == 0 else v.log_flag
            a[i].scatter(ids, vals, c=C[m], s=19)
            a[i].scatter(ids[flag], vals[flag], facecolors="none", edgecolors=red, s=50)
            limit = vals.quantile(0.75) + 1.5 * (vals.quantile(0.75) - vals.quantile(0.25))
            a[i].hlines(limit, j - 0.25, j + 0.25, ls="--", color=ink)
        a[i].set(
            xticks=range(3),
            xticklabels=M,
            title=["Raw scale", "Log scale"][i],
            ylabel=["Surrogate RMSE (dB)", "log10(RMSE / 1 dB)"][i],
        )
    for ax, q, title in [(a[2], u, "Full · 38 per method"), (a[3], reg, "Regular · 32 per method")]:
        for m in M:
            v = q[q.method == m]
            ax.scatter(v.surrogate200_full, v.true1201_full, c=C[m], label=m, alpha=0.78, s=22)
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Surrogate RMSE (dB, 200)",
            ylabel="Physical RMSE (dB, 1,201)",
            title=title,
        )
        ax.legend()
    finish(fig, figures / "08_detection")
    fig, a = canvas(
        2,
        2,
        "09    Does predicted gain turn into physical gain?",
        "Common 38, no OP filter  |  Full-band error  |  Gain = comparator minus NN_GNN   ·   Red: predicted improvement, actual loss",
    )
    for i, m in enumerate([N, R]):
        pivot = u[u.method == m].set_index("target_uid")
        v = u[u.method == G].set_index("target_uid").loc[pivot.index]
        s = pivot.true1201_full
        y = v.true1201_full
        gain = pivot.pred200_full - v.pred200_full
        color = np.where((gain > 0) & (s < y), red, C[G])
        a[i].scatter(s, y, c=color)
        ends = [min(s.min(), y.min()), max(s.max(), y.max())]
        a[i].plot(ends, ends, ls=":", color=ink)
        a[i].set(
            xscale="log",
            yscale="log",
            xlabel=m + " (dB, 1,201)",
            ylabel="NN_GNN (dB, 1,201)",
            title="Paired vs " + m,
        )
        ax = a[i + 2]
        ax.scatter(gain, s - y, c=color)
        for fun in [ax.axhline, ax.axvline]:
            fun(0, color=ink, lw=0.75)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set(
            xlabel="Predicted gain (dB, 200)",
            ylabel="Physical gain (dB, 1,201)",
            title="Gain over " + m + " · symmetric log",
        )
    finish(fig, figures / "09_paired")
    q = read("training_density")
    fig, a = canvas(
        1,
        3,
        "10    Parameter support and design risk",
        "All verified optimized candidates, no OP filter  |  Red outlines: 117 and 120  |  Distances in normalized parameter coordinates",
        w=13,
    )
    for ax, key, y, title in zip(
        a,
        ["norm_move", "d20", "boundaries"],
        ["actual", "surrogate", "actual"],
        ["Start to final RMS", "20th Train distance", "Number of active limits"],
    ):
        for m in [R, G]:
            v = q[(q.method == m) & q.actual.notna()]
            ax.scatter(v[key], v[y], c=C[m], label=f"{m} ({len(v)})", alpha=0.75, s=24)
            sub = v[v.candidate_uid.isin(["S4A_117", "S4A_120"])]
            ax.scatter(sub[key], sub[y], facecolors="none", edgecolors=red, s=68)
        ax.set(
            yscale="log",
            xlabel=title,
            ylabel=("Actual (1,201)" if y == "actual" else "Surrogate (200)") + " RMSE (dB)",
        )
    a[0].legend()
    finish(fig, figures / "10_support")

    fig, a = canvas(1, 3, "11    Mean, median and pooled errors", note, w=13)
    for ax, (scope, name) in zip(a, scopes.items()):
        q = c[c.scope == scope].set_index("method").loc[M]
        for i, m in enumerate(M):
            ax.plot(
                ["Median", "Mean", "Pooled"],
                [q.loc[m, "true1201_full_" + fld] for fld in ["median", "mean", "pooled"]],
                color=C[m],
                marker="o",
                label=m,
            )
        ax.set(title=name, yscale="log", ylabel="Full physical RMSE (dB)")
    a[0].legend()
    finish(fig, figures / "11_robustness")
    fig, a = canvas(
        1,
        3,
        "12    Path transfer near the low-frequency limit",
        "One regular reference vs two difficult NN_GNN designs  |  Spectre: 1,201 points, no OP filter  |  GNN: 200 points",
        w=13,
    )
    # Fixed example for display, not a new design selection.
    from inverse.stratified_analysis import OLD

    with np.load(OLD / "curves.npz") as archive:
        for k, color in zip(["S4A_099", "S4A_117", "S4A_120"], [C[G], C[N], red]):
            i = list(archive["candidate_uid"]).index(k)
            h = archive["spectre"][i]
            f = archive["frequency_hz"] / 1e9
            ix = archive["indices"]
            a[0].semilogx(f, 20 * np.log10(abs(h)), label=k, color=color)
            a[1].semilogx(f, h.real, label=k, color=color)
            a[2].semilogx(f[ix], archive["pred_db"][i] - 20 * np.log10(abs(h[ix])), label=k, color=color)
    for ax, label in zip(a, ["Magnitude (dB)", "Real transfer (V/V)", "GNN minus physical (dB)"]):
        ax.set(xlabel="Frequency (GHz)", ylabel=label)
        ax.axhline(0, lw=0.5, color=ink)
    a[0].legend()
    finish(fig, figures / "12_path_reference")
    fig, a = canvas(
        1,
        3,
        "13    All requested designs and available evidence",
        "Predicted: 120 slots    ·    Actual and surrogate: 116 verified slots    ·    Ranked within method, no OP filter",
        w=13,
    )
    for ax, key, label in zip(
        a,
        ["pred200_full", "true1201_full", "surrogate200_full"],
        ["Predicted · 200", "Physical · 1,201", "Surrogate · 200"],
    ):
        for m in M:
            values = x[x.method == m][key].dropna().sort_values(ascending=False)
            ax.plot(np.arange(len(values)) + 1, values, ".-", color=C[m], label=f"{m} ({len(values)})", lw=1)
        ax.set(yscale="log", title=label, xlabel="Rank, largest first", ylabel="Full RMSE (dB)")
        ax.legend(fontsize=8)
    finish(fig, figures / "13_all_ranks")
    for cid in ["S4A_117", "S4A_120"]:
        pathfig(out / "abnormal_cases" / cid)


def pathfig(folder):
    cid = folder.name

    def read(n):
        return pd.read_csv(folder / (n + ".csv"))

    q = read("frequency_response")
    f = q.hz / 1e9
    ix = q.prediction_index
    plots = folder / "figures"
    plots.mkdir(exist_ok=True)
    fig, a = canvas(
        2,
        3,
        cid + "    /    Candidate matching",
        "One fixed target  |  Solid: 1,201-point Spectre, black: target, dashed: 200-point prediction  |  All methods, no OP filter",
        w=14,
    )
    for ax, m in zip(a, [None, G, R, N, None, None]):
        ids = [m] if m else M
        for k in ["target"] + ids:
            ax.semilogx(f, q[k + "_db"], color=C[k], lw=1.8, label=k)
        if m:
            ax.semilogx(f[ix], q.loc[ix, m + "_pred_db"], color=C[m], ls="--", lw=1.6, label="GNN")
        ax.set(xlabel="Frequency (GHz)", ylabel="Magnitude (dB)", title=(m or "All candidates"))
        if m or ax == a[0]:
            ax.legend(fontsize=8)
    for ax, lo, hi, title in [
        (a[4], 0.0001, 0.1, "LF detail · 100 kHz–100 MHz"),
        (a[5], 10, 40, "Core detail · 10–40 GHz"),
    ]:
        vals = q.loc[(f >= lo) & (f <= hi), [k + "_db" for k in ["target"] + M]].values
        ax.set(xlim=(lo, hi), ylim=(vals.min() - 1, vals.max() + 1), title=title)
    finish(fig, plots / "01_bode")
    fig, a = canvas(
        2,
        3,
        cid + "    /    Polarity and complex transfer",
        "Spectre only except residuals at 200 points  |  Forward model predicts magnitude only  |  All methods, no OP filter",
        w=14,
    )
    for m in ["target"] + M:
        for ax, k, label in zip(
            a,
            ["wrapped_deg", "unwrapped_deg", "real", "imag"],
            ["Wrapped phase (deg)", "Unwrapped phase (deg)", "Real H (V/V)", "Imaginary H (V/V)"],
        ):
            ax.semilogx(f, q[m + "_" + k], color=C[m], label=m)
            ax.set(xlabel="Frequency (GHz)", ylabel=label)
        a[4].plot(q[m + "_real"], q[m + "_imag"], color=C[m], label=m)
        a[4].scatter(q[m + "_real"][0], q[m + "_imag"][0], c=C[m], s=23)
        if m != "target":
            a[5].semilogx(f[ix], q.loc[ix, m + "_residual_db"], color=C[m], label=m)
    a[4].set(xlabel="Real H (V/V)", ylabel="Imaginary H (V/V)", title="Complex plane · dot at 100 kHz")
    a[5].set(xlabel="Frequency (GHz)", ylabel="Prediction minus Spectre (dB)")
    for ax in a:
        ax.axhline(0, color=ink, lw=0.6)
    a[0].legend(fontsize=8)
    finish(fig, plots / "02_complex")
    p = read("parameter_comparison")
    op = read("op_comparison")
    fig, a = canvas(
        2,
        2,
        cid + "    /    Device changes and operating points",
        "Top: selected designs relative to start or target  |  Bottom: physical OP, M2 main and M6 auxiliary  |  No OP filter",
        w=14,
        h=3.7,
    )
    v = p[p.method == G]
    ii = np.arange(len(v))
    for i, m in enumerate(M):
        values = v.nn_si.values if m == N else p[p.method == m].final.values
        a[0].scatter(ii + 0.17 * (i - 1), values / v.target_si.values, s=35, label=m, color=C[m])
        if m != N:
            a[1].bar(ii + 0.35 * (i - 1.5), p[p.method == m].local_delta, 0.32, color=C[m], label=m)
    a[0].set_yscale("log")
    a[0].axhline(1, color=ink, ls=":")
    a[0].set_ylabel("Candidate / target (ratio)")
    a[1].set_ylabel("Change in group coordinates")
    for sign in [-1, 1]:
        a[1].axhline(sign * 0.12, color=ink, ls=":")
    for ax in a[:2]:
        ax.set_xticks(ii, v.field, rotation=28, ha="right", fontsize=8)
        ax.legend(ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    for ax, key, factor, label in [
        (a[2], "id_a", 1e6, "Drain current (µA)"),
        (a[3], "gm_s", 1e3, "Transconductance (mS)"),
    ]:
        for k, device in enumerate(["M2", "M6"]):
            v = op[op.device_name == device]
            ii = np.arange(len(v))
            ax.bar(ii + 0.35 * (k - 0.5), v[key] * factor, 0.33, color=[ink, "#47a9b5"][k], label=device)
        ax.set_xticks(ii, v.curve, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(label)
        ax.legend(ncols=2)
    finish(fig, plots / "03_op")
    trace = read("trajectory")
    best = read("optimization_summary")
    fig, a = canvas(
        3,
        2,
        cid + "    /    Six archived searches",
        "201 recorded states per start  |  Circles: best continuous step    ·    Bold: selected start    ·    No intermediate physical results",
        w=12,
        h=2.7,
    )
    for i, m in enumerate([R, G]):
        for k, color in zip([1, 2, 3], [C[N], C[R], C[G]]):
            w = trace[(trace.method == m) & (trace.start == k)]
            sel = best[(best.method == m) & (best.start == k)].iloc[0]
            for ax, fld, label in zip(
                a[i::2],
                ["loss_db2", "grad_norm", "at_bounds"],
                ["Predicted loss (dB²)", "Gradient L2 norm", "Active bounds"],
            ):
                ax.plot(w.iteration, w[fld], lw=2 if sel.selected else 1, color=color, label=f"Start {k}")
                ax.set(xlabel="Adam step", ylabel=label)
            a[i].scatter(sel.best_iteration, sel.continuous_loss_db2, color=color, s=26)
        a[i].set_title(m)
        a[i].legend(ncols=3)
        a[2 + i].set_yscale("symlog", linthresh=0.01)
    finish(fig, plots / "04_trajectory")
    fig, a = canvas(
        2,
        2,
        cid + "    /    Parameter and gradient histories",
        "All 11 coordinates of the selected random and nearest-neighbor starts  |  Normalized parameter changes, signed gradients (symmetric log)",
        w=14,
        h=4,
    )
    for i, m in enumerate([R, G]):
        w = trace[
            (trace.method == m) & (trace.start == best[(best.method == m) & best.selected].start.item())
        ]
        for j, key in enumerate(p.field.unique()):
            color = plt.get_cmap("tab20")(j if j < 8 else j + 2)
            a[i].plot(w.iteration, w["z_" + key] - w["z_" + key].iloc[0], label=key, color=color, lw=1.3)
            a[i + 2].plot(w.iteration, w["grad_" + key], color=color, lw=1.2)
        a[i].set(title=m, ylabel="Coordinate change")
        a[i].legend(fontsize=7, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        a[i + 2].set_yscale("symlog", linthresh=0.01)
        a[i + 2].set(ylabel="Loss gradient", xlabel="Adam step")
    finish(fig, plots / "05_coordinates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    overview(parser.parse_args().out)
