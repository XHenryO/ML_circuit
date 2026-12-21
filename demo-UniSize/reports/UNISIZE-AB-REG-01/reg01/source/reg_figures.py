"""Render from the public tables. Each marker is a measured value."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from reg_stats import SEEDS, VAR, csv

COLORS = ["#263d57", "#008976", "#e47930", "#8657a5", "#bb3e59", "#3186c6", "#827922"]
LABELS = [
    "R0 · Baseline",
    "R1 · Dropout .1",
    "R2 · Dropout .2",
    "R3 · AdamW 1e−4",
    "R4 · AdamW 1e−3",
    "R5 · 128",
    "R6 · 128 + .1",
]
PARAM = "Original parameter Z-MSE"
FREQ = "Full-band RMSE (dB)"
CORE = "10–40 GHz RMSE (dB)"
NAVY = "#18324b"
TEAL = "#008776"
ORANGE = "#cb602e"


def sheet(rows, cols, title, desc, wide=13, high=8):
    fig, axes = plt.subplots(rows, cols, figsize=(wide, high), squeeze=False)
    fig.subplots_adjust(
        left=0.075,
        right=0.973,
        top=1 - 1.23 / high,
        bottom=0.78 / high,
        hspace=0.54,
        wspace=0.34,
    )
    fig.text(0.075, 1 - 0.43 / high, title, fontsize=17, weight="bold", color=NAVY)
    fig.text(0.075, 1 - 0.78 / high, desc, fontsize=10, color="#486076")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    return fig, axes.flatten()


def save(fig, path):
    for ext in ["png", "svg"]:
        fig.savefig(
            path.with_suffix("." + ext), dpi=190, bbox_inches="tight", pad_inches=0.17
        )
    plt.close(fig)


def dot(ax, x, title, ylabel):
    m = x.mean(1)
    ax.errorbar(
        VAR, m, yerr=x.std(1, ddof=1), fmt="none", ecolor="#6f8394", capsize=4, lw=1
    )
    for i, (color, v) in enumerate(zip(COLORS, x)):
        ax.scatter(i + np.linspace(-0.13, 0.13, 3), v, c=color, s=20, alpha=0.55)
        ax.scatter(
            i, m[i], c=color, s=52, marker="D", edgecolor="white", lw=0.7, zorder=5
        )
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def render(base):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#b2c2cd",
            "svg.fonttype": "none",
        }
    )
    dest = base / "figures"
    dest.mkdir(exist_ok=True)

    def read(name):
        return csv(base / "tables" / (name + ".csv"))

    data = csv(base / "summary_by_seed.csv").sort_values(["variant", "seed"])
    history = [[csv(base / "histories" / f"{v}_s{s}.csv") for s in SEEDS] for v in VAR]

    def series(k):
        return np.array([[h[k].to_numpy() for h in runs] for runs in history])

    def grid(k):
        return data[k].to_numpy().reshape(7, 3)

    epochs = np.arange(1, 301)
    for no, (metric, unit) in enumerate(
        [("original_z_mse", PARAM), ("full_frequency_rmse", FREQ)], 1
    ):
        fig, axes = sheet(
            4,
            2,
            f"0{no}    /    CTLE-RC     •     " + unit,
            "Mean ± one sample SD over seeds 44, 45 and 46. Markers locate the minimum of the mean validation curve.",
            13,
            12.8,
        )
        tr, val = [series(p + metric) for p in ["train_eval_", "val_"]]
        low = min(tr.min(), val.min())
        high = max(tr.max(), val.max())
        for i, ax in enumerate(axes[:7]):
            for x, col, name in [
                (tr[i], TEAL, "Train · fixed"),
                (val[i], ORANGE, "Validation"),
            ]:
                mu = x.mean(0)
                sd = x.std(0, ddof=1)
                ax.fill_between(epochs, mu - sd, mu + sd, color=col, alpha=0.14)
                ax.plot(epochs, mu, c=col, lw=1.12, label=name)
            k = mu.argmin()
            ax.scatter(k + 1, mu[k], s=45, c=NAVY, marker="*", zorder=5)
            ax.set_title(f"{LABELS[i]}    /    {mu[k]:.4f} at epoch {k + 1}")
            ax.set(
                xlabel="Epoch",
                ylabel="Z-MSE" if no == 1 else "RMSE (dB)",
                xlim=(0, 300),
                ylim=(max(0, low - 0.04), high * 1.04),
            )
        axes[-1].axis("off")
        axes[-1].legend(
            *axes[0].get_legend_handles_labels(), frameon=False, loc="upper left"
        )
        axes[-1].text(
            0.02,
            0.51,
            "Train: 4,000 UIDs after each epoch\nValidation: 500 fixed UIDs\nDropout disabled in both views\nModel selection uses each seed’s own minimum.",
            va="top",
            linespacing=1.55,
        )
        save(fig, dest / f"0{no}_train_validation")
    for length in [300, 100]:
        fig, axes = sheet(
            3,
            1,
            f"03    /    Validation by variant     •     first {length} epochs",
            "Three-seed mean, unsmoothed. R3 is dashed to expose overlap with R0.",
            13,
            10,
        )
        for ax, (metric, label) in zip(
            axes,
            [("z_mse", PARAM), ("candidate_mean", FREQ), ("candidate_core_mean", CORE)],
        ):
            vals = series(metric).mean(1)
            for i, y in enumerate(vals):
                ax.plot(
                    epochs[:length],
                    y[:length],
                    label=VAR[i],
                    color=COLORS[i],
                    ls="--" if i == 3 else "-",
                    lw=1.3,
                )
            ax.set(xlim=(1, length), xlabel="Epoch", ylabel=label)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="lower center",
            ncol=7,
            frameon=False,
        )
        save(fig, dest / f"03_validation_{length}")
    fig, axes = sheet(
        2,
        1,
        "04    /    Generalization gap",
        "Validation minus fixed-weight training error, averaged across three seeds. Zero marks equal errors.",
    )
    for ax, (col, unit) in zip(
        axes, [("parameter", "Z-MSE gap"), ("frequency", "RMSE gap (dB)")]
    ):
        for i, v in enumerate(series(col + "_generalization_gap").mean(1)):
            ax.plot(
                epochs,
                v,
                color=COLORS[i],
                label=VAR[i],
                ls="--" if i == 3 else "-",
                lw=1.4,
            )
        ax.axhline(0, c=NAVY, lw=0.8, alpha=0.5)
        ax.set(xlabel="Epoch", ylabel=unit, xlim=(1, 300))
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=7, frameon=False
    )
    save(fig, dest / "04_gap")
    fig, axes = sheet(
        2,
        1,
        "05    /    Best, final and tail validation errors",
        "Dots are individual seeds. Diamonds show means and bars show one sample SD.",
    )
    for ax, (tag, label) in zip(axes, [("freq", FREQ), ("param", PARAM)]):
        for j, (suffix, text, color) in enumerate(
            [
                ("best", "Best", TEAL),
                ("last", "Epoch 300", ORANGE),
                ("tail20", "Final 20", NAVY),
            ]
        ):
            y = grid(tag + "_" + suffix)
            x = np.arange(7) + (j - 1) * 0.23
            ax.errorbar(
                x,
                y.mean(1),
                yerr=y.std(1, ddof=1),
                fmt="D",
                c=color,
                capsize=3,
                label=text,
            )
            ax.scatter(
                (x[:, None] + np.array([-0.05, 0, 0.05])).ravel(),
                y.ravel(),
                c=color,
                s=16,
                alpha=0.55,
            )
        ax.set_xticks(np.arange(7), VAR)
        ax.set_ylabel(label)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    save(fig, dest / "05_tail")
    fig, axes = sheet(
        3,
        2,
        "06    /    Capacity and cost",
        "Diamonds show means, bars show one sample SD and small dots are seeds. Times include evaluation and checkpointing.",
        13,
        10,
    )
    for ax, (metric, name, unit) in zip(
        axes,
        [
            ("parameters", "Capacity", "Trainable weights"),
            ("seconds", "Elapsed time", "Seconds"),
            ("freq_best", "Best frequency", "dB"),
            ("param_best", "Best parameters", "Z-MSE"),
            ("freq_gap300", "Final frequency gap", "dB"),
            ("param_gap300", "Final parameter gap", "Z-MSE"),
        ],
    ):
        dot(ax, grid(metric), name, unit)
    save(fig, dest / "06_capacity")
    success = read("success_rates").query("group=='Full' and checkpoint=='best_freq'")
    fig, axes = sheet(
        3,
        3,
        "07    /    Success rates at the frequency checkpoint",
        "500 UIDs per seed. Diamonds show means, bars show one SD and dots show individual seeds.",
        13,
        10,
    )
    for ax, (band, threshold) in zip(
        axes, [(b, q) for b in ["full", "core", "both"] for q in [0.25, 0.5, 1]]
    ):
        z = success[
            (success.band == band) & (success.threshold == threshold)
        ].sort_values(["variant", "seed"])
        dot(
            ax,
            z.pct.to_numpy().reshape(7, 3),
            f"{band.title()}  ≤  {threshold:g} dB",
            "Success (%)",
        )
        ax.set_ylim(0, 103)
    save(fig, dest / "07_success")

    per = csv(base / "tables/per_uid_metrics.csv.gz").query("checkpoint=='best_freq'")
    fig, axes = sheet(
        3,
        2,
        "08    /    Distribution of full-band prediction errors",
        "One value per UID, averaged across seeds. Boxes show IQR and median. ECDF uses the same UIDs.",
        13,
        10,
    )
    for i, label in enumerate(["Full", "Regular", "Difficult"]):
        v = per if label == "Full" else per[per.difficulty == label]
        y = v.groupby(["variant", "uid"]).candidate.mean().unstack().loc[VAR].to_numpy()
        left, right = axes[2 * i : 2 * i + 2]
        boxes = left.boxplot(
            y.T,
            patch_artist=True,
            flierprops=dict(markersize=2.3),
            medianprops=dict(color=NAVY, lw=1.5),
        )
        for patch, c in zip(boxes["boxes"], COLORS):
            patch.set(facecolor=c, alpha=0.5)
        left.set_xticks(range(1, 8), VAR)
        left.set_title(f"{label}   /   n = {y.shape[1]}")
        left.set_ylabel("RMSE (dB)")
        for j, line in enumerate(y):
            right.step(
                np.sort(line),
                np.arange(1, len(line) + 1) / len(line),
                where="post",
                color=COLORS[j],
                label=VAR[j],
                ls="--" if j == 3 else "-",
            )
        right.set(xlabel="RMSE (dB)", ylabel="Cumulative share")
        right.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(
        *axes[1].get_legend_handles_labels(), loc="lower center", ncol=7, frameon=False
    )
    save(fig, dest / "08_distribution")
    dev = read("parameter_metrics").query("group=='Full' and checkpoint=='best_param'")
    fig, axes = sheet(
        1,
        3,
        "09    /    Device recovery at the parameter checkpoint",
        "Validation mean over three seeds. Highlighted rows are RLF and CLF. Each panel has its own color scale.",
        16,
        6.5,
    )
    for ax, (k, title) in zip(
        axes,
        [
            ("r2", "R²"),
            ("median_rel_pct", "Median absolute relative error (%)"),
            ("contribution_pct", "Share of squared Z error (%)"),
        ],
    ):
        z = dev.pivot_table(index="parameter", columns="variant", values=k).loc[
            dev.parameter.unique(), VAR
        ]
        ax.grid(False)
        m = ax.imshow(z.to_numpy(), cmap="Blues", aspect="auto")
        ax.set_xticks(range(7), VAR)
        ax.set_yticks(range(8), z.index, fontsize=8)
        for tick in ax.get_yticklabels()[-2:]:
            tick.set_color(ORANGE)
            tick.set_weight("bold")
        for (i, j), v in np.ndenumerate(z.to_numpy()):
            ax.text(
                j,
                i,
                format(v, ".3f" if k == "r2" else ".1f"),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if m.norm(v) > 0.56 else NAVY,
            )
        ax.set_title(title)
    fig.subplots_adjust(wspace=0.47)
    save(fig, dest / "09_devices")
    case = read("case_curves")
    comp = next(v for v in case.variant.unique() if v != "R0")
    fig, axes = sheet(
        3,
        2,
        "10    /    Representative CTLE-RC responses",
        "Best-frequency checkpoints. Bold lines show means, thin lines individual seeds. Shading marks 10–40 GHz.",
        13,
        10,
    )
    for ax, (key, part) in zip(axes, case.groupby("case", sort=False)):
        x = part.frequency.iloc[:200].to_numpy() / 1e9
        ax.axvspan(10, 40, color=TEAL, alpha=0.07)
        ax.semilogx(x, part.target.iloc[:200], c=NAVY, label="Target", lw=2)
        ax.plot(
            x,
            part.reference.iloc[:200],
            c="#796395",
            ls=":",
            label="GNN at true devices",
        )
        for variant, color in [("R0", ORANGE), (comp, TEAL)]:
            y = part[part.variant == variant].candidate.to_numpy().reshape(3, -1)
            ax.plot(x, y.T, c=color, lw=0.6, alpha=0.4)
            ax.plot(x, y.mean(0), c=color, lw=1.5, label=variant)
        ax.set_title(key.title() + "   /   " + part.uid.iloc[0].split("|")[-1])
        ax.set(xlabel="Frequency (GHz)", ylabel="Magnitude (dB)", xlim=(x[0], x[-1]))
    axes[-1].axis("off")
    axes[-1].legend(
        *axes[0].get_legend_handles_labels(), loc="center left", frameon=False
    )
    save(fig, dest / "10_cases")
