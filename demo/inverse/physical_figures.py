"""Publication plots and casebook. No simulator or model calls."""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

N, R, G = M = ["NN", "Random_GNN", "NN_GNN"]
C = dict(zip(M, ["#2266ad", "#e58225", "#008669"]))
ink = "#132f45"


def plots(out):
    def read(name):
        return pd.read_csv(out / "tables" / (name + ".csv"))

    x = read("candidate_physical_results")
    z = np.load(out / "curves.npz")
    f = z["frequency_hz"] / 1e9
    j = f[z["indices"]]
    t, h, b, p = [20 * np.log10(abs(z[k])) for k in ["target", "spectre", "initial"]] + [z["pred_db"]]
    assert np.array_equal(z["candidate_uid"], x.candidate_uid)
    per = read("method_comparison").set_index("method").loc[M]
    rates = read("physical_success_rates")
    groups = [x[(x.method == m) & x.ac_valid] for m in M]
    counts = " / ".join(str(len(g)) for g in groups)
    caption = "All valid AC, no OP filter  |  NN / Random_GNN / NN_GNN: " + counts + "  |  1,201 points"

    def init(nr, nc, title, note=caption, w=12, height=3.55):
        fig, ax = plt.subplots(nr, nc, figsize=(w, height * nr + 1.05), squeeze=False)
        fig.text(
            0.05, 1 - 0.31 / fig.get_figheight(), title, fontsize=16, color=ink, weight="bold", va="center"
        )
        fig.text(0.05, 1 - 0.62 / fig.get_figheight(), note, fontsize=9, color="#415f72", va="center")
        return fig, ax.ravel()

    def finish(fig, name, sub="figures"):
        fig.tight_layout(rect=(0.015, 0.01, 0.985, 1 - 0.78 / fig.get_figheight()), w_pad=2, h_pad=2)
        for ext in ["png", "pdf"]:
            fig.savefig(out / sub / (name + "." + ext), dpi=320, facecolor="white")
        plt.close(fig)

    def diag(ax, a, y, color, lab=None, log=True):
        ax.scatter(a, y, s=32, c=color, alpha=0.76, edgecolors="white", lw=0.45, label=lab)
        lo = min(min(a), min(y)) * 0.8
        hi = max(max(a), max(y)) * 1.16
        if log:
            ax.set(xscale="log", yscale="log")
        ax.plot([lo, hi], [lo, hi], ls=":", color=ink, lw=1)

    def box(ax, field):
        bb = ax.boxplot(
            [u[field] for u in groups],
            tick_labels=M,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": ink},
        )
        for m, k, u, rect in zip(M, range(1, 4), groups, bb["boxes"]):
            rect.set(facecolor=C[m], alpha=0.22)
            ax.scatter(k + np.linspace(-0.14, 0.14, len(u)), u[field], color=C[m], s=12, alpha=0.8)

    def bars(ax, v, title, unit):
        rect = ax.bar(M, v, color=list(C.values()), width=0.62)
        ax.bar_label(rect, fmt="%.3f", padding=3)
        ax.set(title=title, ylabel=unit, ylim=(0, max(v) * 1.23))

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )
    fig, ax = init(
        2,
        3,
        "01    Physical matching and confirmed design yield",
        caption + "  |  Yield requires OP pass, 40 requests per method",
    )
    for a, k, label in zip(ax, ["full", "core", "weighted"], ["Full band", "10–40 GHz", "Weighted error"]):
        bars(a, per["true1201_" + k], label, "Pooled error (dB)")
    box(ax[3], "true1201_full")
    ax[3].set(yscale="log", title="Per-target distribution", ylabel="Full RMSE (dB)")
    for m, u in zip(M, groups):
        ax[4].step(
            np.sort(u.true1201_full),
            np.arange(1, len(u) + 1) / len(u),
            where="post",
            color=C[m],
            label=m,
            lw=2,
        )
        sub = rates.query("scope=='ALL' and method==@m")
        ax[5].plot(sub.tolerance, sub.rate, "o-", color=C[m], label=m, lw=2)
        ax[5].fill_between(sub.tolerance, sub.rate, sub.upper, color=C[m], alpha=0.13)
    ax[4].set(title="Empirical CDF", xscale="log", xlabel="Full RMSE (dB)", ylabel="Fraction")
    ax[4].legend()
    ax[5].set(
        title="Yield and missing-data bounds",
        xscale="log",
        xlabel="Dual threshold (dB)",
        ylabel="Confirmed / requested",
    )
    ax[5].set_xticks([0.1, 0.25, 0.5, 1, 2], ["0.1", "0.25", "0.5", "1", "2"])
    for a in ax[4:]:
        a.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig, "01_performance")
    fig, ax = init(
        2,
        2,
        "02    Where does optimization help?",
        "1,201 points  |  RMSE includes OP fails, counts in method order NN / Random_GNN / NN_GNN  |  Yield = dual 1 dB + OP, all requests",
    )
    for row, scope in enumerate(["topology", "category"]):
        df = read(("topology" if row == 0 else "target_category") + "_comparison")
        keys = df.label.unique()
        for col in [0, 1]:
            a = ax[2 * row + col]
            for i, m in enumerate(M):
                v = df[df.method == m].set_index("label").loc[keys]
                y = (
                    v.true1201_full
                    if col == 0
                    else rates.query("scope==@scope and method==@m and tolerance==1")
                    .set_index("label")
                    .loc[keys]
                    .rate
                )
                rect = a.bar(np.arange(len(keys)) + (i - 1) * 0.25, y, 0.235, label=m, color=C[m])
                a.bar_label(rect, fmt="%.2f" if not col else lambda y: f"{y:.0%}", fontsize=8, padding=2)
            a.set_xticks(
                range(len(keys)),
                [
                    k
                    + "\n"
                    + (
                        "/".join(str(int(df[(df.label == k) & (df.method == m)].valid.iloc[0])) for m in M)
                        if not col
                        else "n=" + str(int(df[df.label == k].n.iloc[0]))
                    )
                    for k in keys
                ],
            )
            a.set(
                ylabel=["Pooled full RMSE (dB)", "Confirmed / requested"][col],
                ylim=(0, a.get_ylim()[1] * 1.18),
            )
            if col:
                a.yaxis.set_major_formatter(PercentFormatter(1))
    ax[0].legend(ncols=3, loc="upper left")
    finish(fig, "02_subgroups")
    bands = read("frequency_band_comparison")
    fig, ax = init(
        1,
        2,
        "03    Error by frequency band",
        "Pooled RMSE (dB), no OP filter  |  n = "
        + counts
        + "  |  Columns in GHz, LF starts at 100 kHz, point counts in parentheses",
        height=3,
    )
    for a, k, label in zip(
        ax,
        ["true1201", "surrogate200"],
        ["Physical vs target  ·  1,201 points", "GNN vs physical  ·  200 points"],
    ):
        q = bands.query("scope=='ALL' and kind==@k and method!='ALL' and band!='full'")
        u = q.pivot(index="method", columns="band", values="rmse").loc[M, q.band.unique()].values
        a.imshow(u, cmap="Blues", vmin=0, vmax=u.max(), aspect="auto")
        a.grid(False)
        a.set_xticks(
            range(6),
            [
                l + "\n(" + str(n) + ")"
                for l, n in zip(["LF–0.1", "0.1–5", "5–10", "10–40", "40–60", "60–100"], q.points[:6])
            ],
        )
        a.set_yticks(range(3), M)
        a.set_title(label)
        for (i, l), v in np.ndenumerate(u):
            a.text(l, i, f"{v:.3f}", ha="center", va="center", color="white" if v > u.max() * 0.55 else ink)
    finish(fig, "03_bands")
    fig, ax = init(
        2,
        2,
        "04    Proxy calibration and frequency residuals",
        caption.replace("1,201", "200") + "  |  Signed residual = prediction minus Spectre",
    )
    freq = read("surrogate_frequency_error")
    for m, u in zip(M, groups):
        diag(ax[0], u.pred200_full, u.true200_full, C[m], m)
        v = freq.query("scope=='ALL' and method==@m")
        for a, k in zip(ax[2:], ["rmse", "bias"]):
            a.semilogx(v.hz / 1e9, v[k], label=m, color=C[m], lw=2)
            a.axvspan(10, 40, color=ink, alpha=0.05)
    ax[0].set(
        xlabel="Predicted full RMSE (dB)",
        ylabel="Actual full RMSE (dB)",
        title="Target matching  ·  dotted y = x",
    )
    ax[0].legend()
    box(ax[1], "gap200")
    ax[1].set_yscale("symlog", linthresh=0.1)
    ax[1].set(title="Prediction gap  ·  symmetric log", ylabel="Actual minus predicted RMSE (dB)")
    for a, k in zip(ax[2:], ["Surrogate RMSE", "Signed bias"]):
        a.set(xlabel="Frequency (GHz)", ylabel=k + " (dB)", title=k)
        a.legend()
    finish(fig, "04_surrogate")
    fig, ax = init(
        2,
        3,
        "05    Can predicted passes be trusted?",
        "Predictions at 200 points vs 1,201 points + OP  |  Lines use 40 requests per method  |  Matrices at 0.25 dB exclude missing evidence",
    )
    conf = read("success_confusion_matrix")
    for i, m in enumerate(M):
        q = rates.query("scope=='ALL' and method==@m")
        for k, l, ls in [("pred", "Predicted", "--"), ("physical", "Confirmed", "-")]:
            ax[i].plot(q.tolerance, q[k] / 40, "o" + ls, color=C[m], label=l)
        ax[i].set(
            title=m,
            xlabel="Dual threshold (dB)",
            ylabel="Share of requests",
            ylim=(-0.04, 1.08),
            xscale="log",
        )
        ax[i].set_xticks(q.tolerance, ["0.1", "0.25", "0.5", "1", "2"])
        ax[i].legend(loc="lower right")
        v = conf.query("scope=='ALL' and method==@m and version=='B' and tolerance==0.25").iloc[0]
        mat = np.array([[v.tp, v.fp], [v.fn, v.tn]], float)
        a = ax[i + 3]
        a.imshow(mat, cmap="Blues", vmin=0, vmax=40)
        a.grid(False)
        a.set(
            xticks=[0, 1],
            xticklabels=["Pass", "Fail"],
            yticks=[0, 1],
            yticklabels=["Pass", "Fail"],
            ylabel="Predicted",
            xlabel="Physical",
            title=f"{m}  ·  n={int(v.valid)}",
        )
        for (l, k), val in np.ndenumerate(mat):
            a.text(
                k,
                l,
                str(int(val)),
                ha="center",
                va="center",
                color="white" if val >= 20 else ink,
                fontsize=15,
            )
    finish(fig, "05_reliability")

    pairs = [read("paired_nn_gnn_vs_" + m) for m in ["nn", "random_gnn"]]
    fig, ax = init(
        2,
        2,
        "06    Paired full-band gains",
        "Matched targets only, no OP filter  |  Top: 1,201 points  |  Bottom: 200-point prediction vs Spectre  |  Gain = comparator minus NN_GNN",
    )
    gains = read("predicted_gain_vs_actual_gain")
    for i, (m, v) in enumerate(zip([N, R], pairs)):
        u = v[v.available]
        diag(ax[i], u.b_true1201_full, u.a_true1201_full, C[m])
        ax[i].set(title=f"{m} vs NN_GNN  ·  n={len(u)}", xlabel=m + " RMSE (dB)", ylabel="NN_GNN RMSE (dB)")
        for grid, col, marker in [(1201, C[m], "o"), (200, ink, "+")]:
            q = gains[
                (gains.pair == G + "_vs_" + m) & (gains.grid == grid) & (gains.metric == "full")
            ].dropna()
            a = ax[i + 2]
            a.scatter(q.predicted, q.actual, s=34, c=col, marker=marker, alpha=0.75, label=f"{grid} actual")
        a.axhline(0, color=ink, lw=0.8)
        a.axvline(0, color=ink, lw=0.8)
        a.set(xlabel="Predicted gain (dB)", ylabel="Actual gain (dB)", title=f"Gain over {m}  ·  n={len(u)}")
        a.set_xlim(min(-0.12 * a.get_xlim()[1], a.get_xlim()[0]), a.get_xlim()[1])
        a.legend()
    finish(fig, "06_pairs")
    fig, ax = init(
        1,
        1,
        "07    Full-band gain over retrieval  /  40 targets",
        "NN minus NN_GNN  |  1,201 points, no OP filter  |  Positive favors optimization, NA = unverified pair",
        w=14,
        height=5,
    )
    a = ax[0]
    v = pairs[0].sort_values("delta_full")
    a.bar(range(len(v)), -v.delta_full, color=np.where(v.delta_full < 0, C[G], "#bf4849"))
    a.set_xticks(range(len(v)), v.short, rotation=70, ha="right", fontsize=8)
    a.axhline(0, color=ink, lw=0.7)
    a.set_yscale("symlog", linthresh=0.25)
    a.set_ylabel("Actual gain (dB, symmetric log)")
    for i in np.flatnonzero(~v.available):
        a.text(i, 0, "NA", ha="center", va="bottom")
    finish(fig, "07_waterfall")
    fig, ax = init(
        1,
        2,
        "08    Change from the selected start",
        "Historical start vs final Spectre  |  Weighted error, 1,201 points, no OP filter  |  Dotted y = x",
    )
    for m, u, a in zip([R, G], groups[1:], ax):
        diag(a, u.init1201_weighted, u.true1201_weighted, C[m])
        a.set(title=f"{m}  ·  n={len(u)}", xlabel="Starting error (dB)", ylabel="Final error (dB)")
    finish(fig, "08_starts")
    c = read("circuit_metric_comparison").query("scope=='method' and comparison=='actual-target'")
    fig, ax = init(
        2,
        2,
        "09    Circuit specifications and operating point",
        caption + "  |  OP bars use all 40 requests, shaded cap = unknown",
    )
    for a, cols, labs, unit in [
        (
            ax[0],
            ["lf_gain_db", "peak_gain_db", "peaking_db"] + [f"gain_{k}ghz_db" for k in [10, 25, 40, 50]],
            ["LF", "Peak", "Peaking", "10 G", "25 G", "40 G", "50 G"],
            "dB",
        ),
        (ax[1], ["peak_frequency_ghz", "post_3db_ghz"], ["Peak frequency", "Post-peak −3 dB"], "GHz"),
    ]:
        for i, m in enumerate(M):
            u = c[c.label == m].set_index("metric").loc[cols]
            rect = a.bar(np.arange(len(cols)) + (i - 1) * 0.25, u.mae, 0.23, color=C[m], label=m)
            if unit == "GHz":
                a.bar_label(rect, labels=["n=" + str(n) for n in u.n], padding=3)
        a.set_xticks(range(len(cols)), labs)
        a.set(ylabel="MAE (" + unit + ")", ylim=(0, a.get_ylim()[1] * 1.27))
    ax[0].legend(ncols=3)
    ax[2].bar(M, per.op_rate, color=list(C.values()))
    ax[2].bar(M, 1 - per.valid / 40, bottom=per.op_rate, color="#cbd7e2")
    ax[2].set(ylabel="Numeric OP pass / requested", ylim=(0, 1.08))
    for m, u in zip(M, groups):
        ax[3].scatter(u.power_mw, u.true1201_full, c=C[m], label=m, alpha=0.75, s=22)
    ax[3].set(xlabel="Supply power (mW)", ylabel="Full RMSE (dB)", yscale="log")
    ax[3].legend()
    finish(fig, "09_circuit")
    fig, ax = init(
        1,
        2,
        "10    Training support and search constraints",
        caption.replace("1,201", "200") + "  |  Effective bounds, optimized candidates only on right",
    )
    for m, u in zip(M, groups):
        ax[0].scatter(u.nearest_train_rms, u.surrogate200_full, c=C[m], label=m, s=24, alpha=0.7)
    ax[0].set(xlabel="Nearest train RMS distance (normalized)", ylabel="Surrogate RMSE (dB)", yscale="log")
    ax[0].legend()
    for i, (m, hit) in enumerate([(R, True), (G, False), (G, True)]):
        u = x[x.ac_valid & (x.method == m) & (x.boundary == hit)]
        ax[1].scatter(np.linspace(i - 0.14, i + 0.14, len(u)), u.surrogate200_full, c=C[m], alpha=0.7)
        ax[1].hlines(u.surrogate200_full.median(), i - 0.2, i + 0.2, color=ink)
        ax[1].text(
            i,
            -0.06,
            f"{m}\n{'Bound' if hit else 'Interior'} · n={len(u)}",
            transform=ax[1].get_xaxis_transform(),
            ha="center",
            va="top",
        )
    ax[1].set(xticks=[], ylabel="Surrogate RMSE (dB)", yscale="log", title="Black line = group median")
    finish(fig, "10_support")
    fig, ax = init(
        1,
        2,
        "11    Retrieval repeatability",
        f"NN  |  Historical train vs new Spectre, 1,201 points  |  n={len(groups[0])}, no OP filter  |  No substitution for missing runs",
    )
    ii = groups[0].index
    for a, y, label in [
        (ax[0], h[ii] - b[ii], "Gain change (dB)"),
        (ax[1], np.angle(z["spectre"][ii] / z["initial"][ii], deg=True), "Circular phase change (degrees)"),
    ]:
        a.semilogx(f, y.T, color=C[N], alpha=0.4)
        a.set(
            xlabel="Frequency (GHz)", ylabel=label, title=f"Maximum absolute difference: {abs(y).max():.3g}"
        )
    finish(fig, "11_repeatability")
    cases = read("representative_cases")
    book = [
        "# 逐目标案例与器件变化",
        "",
        "各候选保留原始方法，参数为 SI。预测、代理为 200 点，实际为 1,201 点。虚线代表量化后预测，实线代表回传仿真。NA 表示未回传。",
        "",
    ]
    fmt = lambda v: "NA" if pd.isna(v) else f"{v:.4f}"
    for k, u in cases.groupby("short", sort=False):
        fig, ax = init(
            1,
            3,
            k + "    /    " + u.topology.iloc[0],
            f"One target, {u.ac_valid.sum()} verified AC curves, no OP filter  |  Black: target (1,201)    Solid: Spectre (1,201)    Dashed: GNN (200)    Shading: 10–40 GHz",
            height=3.65,
            w=13,
        )
        first = u.iloc[0]
        book.extend(
            [
                f"## {k}",
                "",
                f"`{first.target_uid}` · {first.topology} · {first.category} · {first.case_reason}",
                "",
                f"![{k}]({k}.png)",
                "",
            ]
        )
        for a, m in zip(ax, M):
            row = u[u.method == m].iloc[0]
            i = int(row.prediction_row)
            a.axvspan(10, 40, color=ink, alpha=0.07)
            a.semilogx(f, t[i], color="black", lw=2.2)
            a.semilogx(f, h[i], color=C[m], lw=1.8)
            a.semilogx(j, p[i], color=C[m], lw=1.55, ls="--")
            a.set(
                title=f"{m}   {row.candidate_uid}   OP {row.op}",
                xlabel="Frequency (GHz)",
                ylabel="Magnitude (dB)",
            )
            a.text(
                0.03,
                0.04,
                "Full RMSE: " + fmt(row.true1201_full) + " dB",
                transform=a.transAxes,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
            book.extend(
                [
                    f"### {m} · {row.candidate_uid}",
                    "",
                    "起点 " + row.init_uid + "。来源 " + row.source + "。",
                    "",
                    f"全带匹配预测 {fmt(row.pred200_full)} dB，真实 {fmt(row.true1201_full)} dB，代理 {fmt(row.surrogate200_full)} dB。真实核心 {fmt(row.true1201_core)} dB，加权 {fmt(row.true1201_weighted)} dB。OP {row.op}，功耗 {fmt(row.power_mw)} mW。",
                    "",
                    "| 参数 | 初始 SI | 最终 SI | 变化 |",
                    "|---|---:|---:|---:|",
                ]
            )
            start = json.loads(row.init_si)
            for key, v in json.loads(row.quantized_si).items():
                book.append(f"|{key}|{start[key]:.12g}|{v:.12g}|{v / start[key] - 1:+.2%}|")
            book.append("")
        lim = np.array([a.get_ylim() for a in ax])
        for a in ax:
            a.set_ylim(lim[:, 0].min(), lim[:, 1].max())
        finish(fig, k, "cases")
    (out / "cases/index.md").write_text("\n".join(book), encoding="utf8")

    fig, ax = init(
        1,
        2,
        "12    Low-frequency polarity in CTLE-Path",
        "100 kHz on the native grid  |  n=30, no OP filter  |  Dotted lines = 0 degrees and 1:1 magnitude  |  Labels identify candidate slots",
    )
    for m, u in zip(M, groups):
        q = u[u.topology == "CTLE-Path"]
        ii = q.index
        ax[0].scatter(np.angle(z["initial"][ii, 0], deg=True), q.lf_phase_deg, color=C[m], label=m)
        ax[1].scatter(p[ii, 0], h[ii, 0], color=C[m], label=m)
        for i in ii[abs(q.lf_phase_deg) > 90]:
            ax[0].annotate(
                x.loc[i, "candidate_uid"],
                (np.angle(z["initial"][i, 0], deg=True), x.loc[i, "lf_phase_deg"]),
                xytext=(8, 2),
                textcoords="offset points",
            )
            ax[1].annotate(
                x.loc[i, "candidate_uid"], (p[i, 0], h[i, 0]), xytext=(6, 3), textcoords="offset points"
            )
    ax[0].set(
        xlabel="Initial phase (degrees)", ylabel="Final phase (degrees)", xlim=(-0.3, 3.7), ylim=(-10, 194)
    )
    ax[0].axhline(0, ls=":", c=ink)
    ax[0].legend(loc="center right")
    ax[1].plot([-45, 6], [-45, 6], color=ink, ls=":")
    ax[1].set(xlabel="GNN magnitude (dB)", ylabel="Spectre magnitude (dB)")
    ax[1].legend()
    finish(fig, "12_path_polarity")
