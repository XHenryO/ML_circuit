"""Recreate the full figure set from the review directory."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if __package__:
    from .recompute import K, P, V, csv, curves, write
else:
    from recompute import K, P, V, csv, curves, write
names = ["Parameter only", "GNN-01 loss", "GNN-ABC loss", "Model C loss"]
proxies = ["GNN-01", "GNN-ABC", "Model C"]
pal = ["#52627c", "#008782", "#c76622", "#764ca5"]
ink = "#142f46"
cp = ["#008782", "#c76622", "#764ca5"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#aec2ce",
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "text.color": ink,
        "xtick.color": "#426177",
        "ytick.color": "#426177",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "font.size": 10,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "svg.fonttype": "none",
        "svg.hashsalt": "phase2a",
        "path.simplify": False,
    }
)
titles = [
    "Epoch 300",
    "Selected by GNN-01",
    "Selected by parameter error",
    "Selected by GNN-ABC",
    "Selected by Model C",
]


def sheet(title, sub, r, c, w=14, h=None, legend=True):
    h = h or r * 3.55 + 1.9
    fig, ax = plt.subplots(r, c, figsize=(w, h), squeeze=False)
    fig.subplots_adjust(
        top=1 - 1.38 / h,
        bottom=(1.12 if legend else 0.75) / h,
        left=0.075,
        right=0.975,
        wspace=0.3,
        hspace=0.54,
    )
    fig.text(0.055, 1 - 0.42 / h, title, fontsize=18, weight="bold")
    fig.text(0.055, 1 - 0.77 / h, sub, color="#476679", fontsize=10)
    for a in ax.flat:
        a.grid(axis="y", color="#dfe9ef", lw=0.7)
    if legend:
        fig.legend(
            [Line2D([], [], color=c, lw=3) for c in pal],
            names,
            ncol=4,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.07 / h),
        )
    return fig, ax


def series(ax, x, y, color, ls="-"):
    y = np.array(y)
    m = y.mean(0)
    s = y.std(0, ddof=1)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.13, lw=0)
    ax.plot(x, m, color=color, lw=1.45, ls=ls)


def plot(b):
    figdir = b / "figures"
    figdir.mkdir(exist_ok=True)

    def emit(fig, stem):
        for ext in ["png", "svg"]:
            fig.savefig(figdir / (stem + "." + ext), dpi=210, facecolor="white")
        plt.close(fig)

    def t(n):
        return csv(b / "tables" / n)

    h = pd.concat(
        [
            csv(p).assign(variant=p.stem[3:5], seed=int(p.stem[-2:]))
            for p in sorted((b / "histories").glob("*.csv"))
        ]
    )
    for number, metric, unit, title in [
        (1, "param", "Mixed-space MSE", "Parameter loss"),
        (2, "freq", "Continuous MSE (dB²)", "Frequency loss"),
    ]:
        fig, axes = sheet(
            f"0{number}   /   {title} in training and validation",
            "Fixed weights, dropout off. Bands show one sample SD across three seeds. Dotted lines show online training.",
            2,
            2,
            legend=False,
        )
        for v, a, name in zip(V, axes.flat, names):
            a.set_title(name)
            a.set(xlabel="Epoch", ylabel=unit, xlim=(1, 300))
            if metric == "freq" and v == "F0":
                a.text(
                    0.5,
                    0.5,
                    "No frequency supervision\nEvaluation shown in Figures 03 and 04",
                    ha="center",
                    va="center",
                    transform=a.transAxes,
                )
                a.set_yticks([])
                continue
            a.set_yscale("log")
            for s, col, ls in [
                ("train", "#008782", "-"),
                ("val", "#c76622", "-"),
                ("online", "#677f96", ":"),
            ]:
                data = h[h.variant == v].pivot(
                    index="epoch", columns="seed", values=s + "_" + metric
                )
                series(a, data.index, data.T, col, ls)
        fig.legend(
            [
                Line2D([], [], color=c, ls=l, lw=2)
                for c, l in zip(["#008782", "#c76622", "#677f96"], ["-", "-", ":"])
            ],
            ["Train · eval", "Validation · eval", "Train · online"],
            loc="lower center",
            ncol=3,
        )
        emit(fig, "0" + str(number) + "_" + metric)
    for num, band, title in [
        (3, "full", "100 kHz – 100 GHz"),
        (4, "core", "10 – 40 GHz"),
    ]:
        fig, axes = sheet(
            f"0{num}   /   Validation response error   ·   {title}",
            "The same projected parameters enter all three evaluators. Left panels show all epochs. Right panels show epochs 51–300.",
            3,
            2,
        )
        for j, p in enumerate(P):
            for q, a in enumerate(axes[j]):
                for v, color in zip(V, pal):
                    data = (
                        h[h.variant == v]
                        .pivot(
                            index="epoch",
                            columns="seed",
                            values="val_" + p + "_" + band,
                        )
                        .iloc[50 * q :]
                    )
                    series(a, data.index, data.T, color)
                a.set_title(proxies[j] + "   /   " + ["All epochs", "Detail"][q])
                a.set(xlabel="Epoch", ylabel="Mean RMSE (dB)", xlim=(1 + 50 * q, 300))
        emit(fig, f"0{num}_" + band)
    df = t("cross.csv")
    full = df[df.group == "Full"]
    m = t("per_uid.csv.gz")
    rate = t("success.csv")
    freq = t("frequency.csv.gz")

    def sub(data, k=K[1]):
        return data[data.checkpoint == k]

    def matrix(k, band):
        return (
            sub(full, k)
            .pivot_table(index="variant", columns="proxy", values=band + "_mean")
            .loc[V, P]
            .to_numpy()
        )

    for n, keys, band in [
        ("05", K[:2], "full"),
        ("05b", K[2:], "full"),
        ("05c", K[:2], "core"),
    ]:
        fig, ax = sheet(
            n + "   /   Cross-evaluation   ·   " + band + " band",
            "Mean per-target RMSE (dB) across three seeds. Each column has one best cell in bold. Lower is better.",
            1,
            len(keys),
            w=8 * len(keys),
            h=5.9,
            legend=False,
        )
        fig.subplots_adjust(left=0.11, wspace=0.45)
        mats = np.array([matrix(k, band) for k in keys])
        lo = mats.min()
        hi = mats.max()
        for a, k, mat in zip(ax.flat, keys, mats):
            im = a.imshow(mat, aspect="auto", cmap="GnBu", vmin=lo, vmax=hi)
            a.grid(False)
            a.set_xticks(range(3), proxies)
            a.set_yticks(range(4), names)
            a.set_title(titles[K.index(k)], pad=12)
            for (i, j), v in np.ndenumerate(mat):
                a.text(
                    j,
                    i,
                    f"{v:.5f}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    weight="bold" if i == mat[:, j].argmin() else "normal",
                    color="white" if im.norm(v) > 0.65 else ink,
                )
        emit(fig, n + "_matrix")
    data = sub(m)
    fig, axes = sheet(
        "06   /   Parameter recovery and response error",
        "GNN-01 selection. Each point averages the same validation UID over three seeds. Horizontal position uses original SI parameter z-scores.",
        1,
        3,
        h=6,
    )
    for a, p, n in zip(axes.flat, P, proxies):
        a.set_title(n)
        for v, col in zip(V, pal):
            g = (
                data[(data.variant == v) & (data.proxy == p)]
                .groupby("uid")[["z", "full"]]
                .mean()
            )
            a.scatter(g.z, g.full, color=col, alpha=0.32, s=9, edgecolors="none")
        a.set(xlabel="Original Z-MSE", ylabel="Full RMSE (dB)")
    emit(fig, "06_parameters")
    fig, axes = sheet(
        "07   /   Agreement between proxy errors",
        "GNN-01 selection. Each point is a three-seed target mean. The dashed diagonal marks equal RMSE.",
        1,
        3,
        h=6,
    )
    pivot = data.pivot_table(index=["variant", "uid"], columns="proxy", values="full")
    for a, (j, k) in zip(axes.flat, [(0, 1), (0, 2), (1, 2)]):
        for v, col in zip(V, pal):
            d = pivot.loc[v]
            a.scatter(d[P[j]], d[P[k]], s=9, color=col, alpha=0.36, edgecolors="none")
        lim = pivot.max().max() * 1.02
        a.plot([0, lim], [0, lim], "--", color=ink, lw=0.85)
        a.set(
            xlabel=proxies[j] + " (dB)",
            ylabel=proxies[k] + " (dB)",
            xlim=(0, lim),
            ylim=(0, lim),
        )
    emit(fig, "07_agreement")
    fig, axes = sheet(
        "08   /   Full-band validation distribution",
        "GNN-01 selection. 500 UID means per training scheme. Boxes show quartiles and 1.5 IQR whiskers. No clipping.",
        2,
        3,
    )
    for j, p in enumerate(P):
        a, ec = axes[:, j]
        a.set_title(proxies[j])
        for i, (v, col) in enumerate(zip(V, pal)):
            y = np.sort(pivot.loc[v][p].to_numpy())
            a.boxplot(
                y,
                positions=[i],
                widths=0.58,
                patch_artist=True,
                boxprops={"facecolor": col, "alpha": 0.68},
                flierprops={"markersize": 2, "markeredgecolor": col},
                medianprops={"color": ink},
            )
            ec.step(y, np.arange(1, 501) / 500, color=col, where="post")
        a.set_xticks(range(4), ["Param", "GNN-01", "ABC", "C6"])
        a.set_ylabel("Full RMSE (dB)")
        ec.set(xlabel="Full RMSE (dB)", ylabel="Cumulative share")
    emit(fig, "08_tail")
    fig, axes = sheet(
        "09   /   Success at five thresholds",
        "GNN-01 selection. Mean percentage across seeds. Both requires the same target to pass both bands.",
        3,
        3,
    )
    for j, p in enumerate(P):
        g = sub(rate)
        g = g[(g.proxy == p) & (g.group == "Full")]
        for k, a in zip(["full", "core", "both"], axes[j]):
            for i, (v, col) in enumerate(zip(V, pal)):
                y = g[g.variant == v].groupby("threshold")[k + "_pct"].mean()
                a.bar(np.arange(5) + 0.2 * (i - 1.5), y, width=0.19, color=col)
            a.set_title(proxies[j] + "   /   " + k)
            a.set_xticks(range(5), ["0.1", "0.25", "0.5", "1", "2"])
            a.set(xlabel="Threshold (dB)", ylabel="Success (%)", ylim=(0, 105))
    emit(fig, "09_success")
    fig, axes = sheet(
        "10   /   Fixed difficulty strata",
        "GNN-01 selection. Mean and sample SD over three seeds. The 20 difficult targets were defined before this experiment.",
        1,
        3,
        h=6,
    )
    for a, p, n in zip(axes.flat, P, proxies):
        for i, (v, col) in enumerate(zip(V, pal)):
            g = sub(df)
            y = (
                g[(g.proxy == p) & (g.variant == v)]
                .groupby("group")
                .full_mean.agg(["mean", "std"])
                .loc[["Regular", "Difficult", "Full"]]
            )
            a.bar(
                np.arange(3) + 0.2 * (i - 1.5),
                y["mean"],
                yerr=y["std"],
                width=0.18,
                capsize=2,
                color=col,
            )
        a.set_xticks(range(3), ["Regular", "Difficult", "Full"])
        a.set_ylabel("Full RMSE (dB)")
        a.set_title(n)
    emit(fig, "10_groups")
    fig, axes = sheet(
        "11   /   Variation across training seeds",
        "Individual starts in seed order 44, 45, 46. Black diamonds show mean ± one sample SD.",
        2,
        3,
    )
    for k, line in zip(K[:2], axes):
        for a, p, n in zip(line, P, proxies):
            for i, (v, col) in enumerate(zip(V, pal)):
                f = sub(full, k)
                y = f[(f.proxy == p) & (f.variant == v)].sort_values("seed").full_mean
                a.scatter(i + np.array([-0.17, 0, 0.17]), y, color=col, s=35)
                a.errorbar(
                    i, y.mean(), yerr=y.std(), fmt="D", color=ink, capsize=5, ms=4
                )
            a.set_title(n + "   /   " + titles[K.index(k)])
            a.set_xticks(range(4), ["Param", "GNN-01", "ABC", "C6"])
            a.set_ylabel("Full RMSE (dB)")
    emit(fig, "11_seeds")
    fig, axes = sheet(
        "12   /   Exposure to physical limits",
        "Validation targets. Outside means at least one raw coordinate is invalid. Boundary contact is measured after projection.",
        2,
        2,
    )
    for a, (k, n) in zip(
        axes.flat,
        [
            ("outside", "Raw envelope violations"),
            ("joint", "Outside the joint domain"),
            ("boundary", "Final contact with outer limits"),
            ("box_clip", "Joint-box clipping after grid rounding"),
        ],
    ):
        for v, col in zip(V, pal):
            y = h[h.variant == v].pivot(
                index="epoch", columns="seed", values="val_" + k
            )
            series(a, y.index, 100 * y.T, col)
        a.set_title(n)
        a.set(xlabel="Epoch", ylabel="Targets (%)", xlim=(1, 300))
    emit(fig, "12_limits")

    grad = csv(b / "gradients.csv")
    fig, axes = sheet(
        "13   /   Gradient scales at initialization",
        "First shuffled batch of each seed. Norms cover all UniSize weights. The final panel includes the fixed frequency weight.",
        1,
        3,
        h=6,
    )
    for a, k, title in zip(
        axes.flat,
        ["param_norm", "freq_norm", "ratio"],
        [
            "Parameter gradient",
            "Unweighted frequency gradient",
            "Weighted frequency / parameter",
        ],
    ):
        for i, (v, col) in enumerate(zip(V, pal)):
            x = grad[grad.name.str.contains(v)][k]
            a.bar(i, x.mean(), width=0.58, color=col, alpha=0.86)
            a.scatter(i + np.array([-0.16, 0, 0.16]), x, color=ink, s=20)
        a.set_title(title)
        a.set_xticks(range(4), ["Param", "GNN-01", "ABC", "C6"])
        a.set_ylabel("L2 norm" if k != "ratio" else "Ratio")
    emit(fig, "13_gradients")
    fig, axes = sheet(
        "14   /   Frequency-resolved error",
        "GNN-01 selection. Black dashes show the proxy evaluated at original device parameters. Shaded region marks 10–40 GHz.",
        2,
        3,
    )
    for j, p in enumerate(P):
        for a, k in zip(axes[:, j], ["mae", "bias"]):
            for v, col in zip(V, pal):
                f = sub(freq)
                d = f[(f.proxy == p) & (f.variant == v)].pivot(
                    index="hz", columns="seed", values=k
                )
                series(a, d.index / 1e9, d.T, col)
            truth = freq[(freq.proxy == p) & (freq.variant == "reference")]
            a.plot(truth.hz / 1e9, truth[k], "--", color=ink, lw=1.2)
            a.axvspan(10, 40, color="#ebc35a", alpha=0.12)
            a.set(
                xscale="log",
                xlabel="Frequency (GHz)",
                ylabel=("MAE" if k == "mae" else "Signed bias") + " (dB)",
                xlim=(1e-4, 100),
            )
            a.set_title(proxies[j])
    emit(fig, "14_spectrum")
    # Fixed anchor: F1 seed 44 at GNN-01 selection. Apply same targets to every scheme.
    anchor = data[
        (data.variant == "F1") & (data.seed == 44) & (data.proxy == "gnn01")
    ].reset_index(drop=True)
    ranked = anchor.full.rank(pct=True)
    mid = (anchor.full - anchor.full.median()).abs()
    cases = [
        ("Best", anchor.full),
        ("Typical", mid),
        ("Worst", -anchor.full),
        ("Large parameter error, low RMSE", ranked - anchor.z.rank(pct=True)),
        ("Largest proxy disagreement", -anchor.max_disagreement),
        ("Difficult target", mid.where(anchor.difficulty == "Difficult")),
    ]
    taken = []
    case_rows = []
    hz = csv(b / "axis.csv").frequency_hz.to_numpy()
    for page in [0, 1]:
        fig, axes = sheet(
            f"15{['a', 'b'][page]}   /   Matched target responses",
            "Targets selected on the GNN-01 loss baseline, seed 44. Each column uses its own GNN-01-selected checkpoint for the same target.",
            3,
            4,
            w=17,
            h=11.5,
            legend=False,
        )
        fig.subplots_adjust(wspace=0.36, hspace=0.72, bottom=0.095, top=0.84)
        for row, (label, score) in enumerate(cases[page * 3 : page * 3 + 3]):
            i = score.drop(taken).idxmin()
            taken.append(i)
            sample = anchor.iloc[i]
            truth = curves(b, "shared", "target")[i]
            for j, v in enumerate(V):
                f = data[
                    (data.seed == 44) & (data.variant == v) & (data.uid == sample.uid)
                ]
                epoch = int(f.epoch.iloc[0])
                key = f"O2_{v}_R2_s44_{epoch}"
                a = axes[row, j]
                if j == 0:
                    a.text(
                        0,
                        1.25,
                        label
                        + "   /   "
                        + sample.sample_id
                        + "   ·   "
                        + sample.difficulty,
                        transform=a.transAxes,
                        fontsize=11,
                        weight="bold",
                    )
                a.plot(hz / 1e9, truth, color=ink, lw=2.5)
                for p, col, ls in zip(P, cp, ["--", "-.", ":"]):
                    y = curves(b, key, p)[i]
                    a.plot(hz / 1e9, y, ls=ls, lw=1.45, color=col)
                    case_rows.append(
                        dict(
                            case=label,
                            uid=sample.uid,
                            sample_id=sample.sample_id,
                            anchor="F1_s44",
                            variant=v,
                            seed=44,
                            epoch=epoch,
                            curve_key=key,
                            curve_row=i,
                            proxy=p,
                            rmse=f.loc[f.proxy == p, "full"].item(),
                        )
                    )
                a.set_title(names[j] + f"   ·   epoch {epoch}", fontsize=10)
                a.set(
                    xscale="log",
                    xlabel="Frequency (GHz)",
                    ylabel="Magnitude (dB)",
                    xlim=(1e-4, 100),
                )
        fig.legend(
            [
                Line2D([], [], color=c, ls=ls, lw=2.2)
                for c, ls in zip([ink, *cp], ["-", "--", "-.", ":"])
            ],
            ["Target", *proxies],
            loc="lower center",
            ncol=4,
            bbox_to_anchor=(0.5, 0.01),
        )
        emit(fig, "15" + ["a", "b"][page] + "_cases")
    write(b / "cases.csv", case_rows)
    write(
        b / "figure_data.csv",
        [
            dict(
                figure=p.stem,
                data=next(
                    v
                    for k, v in {
                        "01": "histories/*.csv",
                        "02": "histories/*.csv",
                        "03": "histories/*.csv",
                        "04": "histories/*.csv",
                        "05": "tables/cross.csv",
                        "06": "tables/per_uid.csv.gz",
                        "07": "tables/per_uid.csv.gz",
                        "08": "tables/per_uid.csv.gz",
                        "09": "tables/success.csv",
                        "10": "tables/cross.csv",
                        "11": "tables/cross.csv",
                        "12": "histories/*.csv",
                        "13": "gradients.csv",
                        "14": "tables/frequency.csv.gz",
                        "15": "cases.csv + axis.csv + curves.csv + decoder.csv + curves/*.bin.gz",
                    }.items()
                    if p.stem.startswith(k)
                ),
            )
            for p in sorted(figdir.glob("*.png"))
        ],
    )
    print("Rendered", len(list(figdir.glob("*.png"))), "figure pairs")


if __name__ == "__main__":
    plot(Path(__file__).resolve().parent)
