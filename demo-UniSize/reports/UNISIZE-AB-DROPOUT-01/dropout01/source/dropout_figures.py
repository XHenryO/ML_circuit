"""Fifteen high-resolution figures and their exact inputs."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from dropout_stats import RATES, VAR, csv, write

X = np.array(list(RATES.values()))
labels = [f"{v} · {p:g}" for v, p in RATES.items()]
colors = ["#344963", "#798da6", "#138576", "#cf6b28", "#93475e", "#4758bb", "#7b781e"]
teal, orange, navy = "#057975", "#c25a24", "#17344a"
seeds = [44, 45, 46]
markers = ["o", "s", "^"]


def sheet(n, title, subtitle, rows=1, cols=1, w=12, h=5.6, share=False):
    fig, axes = plt.subplots(rows, cols, figsize=(w, h), squeeze=False, sharey=share)
    fig.subplots_adjust(
        top=1 - 1.15 / h,
        left=0.085,
        right=0.97,
        bottom=1.02 / h,
        hspace=0.59,
        wspace=0.32,
    )
    fig.text(
        0.085, 1 - 0.38 / h, f"{n:02}    /    " + title, weight="bold", fontsize=16
    )
    fig.text(0.085, 1 - 0.73 / h, subtitle, color="#496578", fontsize=10)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.6, color="#dce4eb")
        ax.yaxis.set_major_locator(MaxNLocator(6))
    return fig, axes.ravel()


def legend(fig, handles, cols=7):
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.515, 0.009),
        ncol=cols,
        frameon=False,
        fontsize=9,
    )


def seeds_key():
    return [
        Line2D([], [], ls="", marker=m, color=navy, ms=5, label=f"Seed {s}")
        for m, s in zip(markers, seeds)
    ] + [Line2D([], [], color=teal, marker="D", label="Mean ± sample SD")]


def compare(ax, d, col, title, ylabel):
    y = d.pivot(index="variant", columns="seed", values=col).loc[VAR, seeds].to_numpy()
    mu = y.mean(1)
    for k, m in enumerate(markers):
        ax.scatter(
            X,
            y[:, k],
            marker=m,
            s=23,
            facecolors="none",
            edgecolors=navy,
            lw=1.1,
            alpha=0.82,
            zorder=4,
        )
    ax.errorbar(
        X,
        mu,
        yerr=y.std(1, ddof=1),
        fmt="D-",
        color=teal,
        ms=4,
        capsize=4,
        lw=1.5,
        elinewidth=1.15,
        zorder=3,
    )
    ax.set_xticks(X, [".003", ".10", ".20", ".25", ".30", ".40", ".50"])
    ax.set(xlim=(-0.02, 0.52), xlabel="Dropout probability", ylabel=ylabel)
    ax.set_title(title, pad=9)
    ax.margins(y=0.13)


def emit(fig, base, name, frame):
    dest = base / "figures"
    fig.savefig(dest / (name + ".png"), dpi=205, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    write(dest / "data" / (name + ".csv"), frame)


def small_panels(n, title, desc):
    fig, axes = sheet(n, title, desc, 4, 2, 13, 13, True)
    axes[-1].axis("off")
    return fig, axes


def render(base):
    (base / "figures/data").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b4c4d0",
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "axes.titlecolor": navy,
            "axes.titlelocation": "left",
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": "#325067",
            "ytick.color": "#325067",
        }
    )
    s = csv(base / "summary_by_seed.csv")

    def table(name):
        return csv(base / "tables" / (name + ".csv"))

    for n, name, metric, unit, caption in [
        (1, "frequency", "freq_best", "RMSE (dB)", "Best full-band validation error"),
        (2, "parameters", "param_best", "Original Z-MSE", "Best parameter recovery"),
    ]:
        fig, axes = sheet(
            n,
            caption,
            "Three independent starts at each probability. D0 is the previous R2. Lower is better.",
            w=10,
            h=5.5,
        )
        ax = axes[0]
        compare(ax, s, metric, "", unit)
        for x, v in zip(X, VAR):
            ax.text(
                x,
                0.97,
                v,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                color=navy,
                weight="bold",
            )
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.11)
        legend(fig, seeds_key())
        emit(
            fig, base, f"{n:02}_best_" + name, s[["variant", "dropout", "seed", metric]]
        )
    for n, name, title, suffix in [
        (3, "gap", "Final generalization gap", "gap300"),
        (4, "rebound", "Relative validation rebound", "pct_rebound"),
        (5, "epoch", "When does validation error reach its minimum?", "epoch"),
    ]:
        fig, axes = sheet(
            n,
            title,
            "Validation minus fixed training error at epoch 300."
            if n == 3
            else "Each objective is evaluated against its own minimum.",
            1,
            2,
            w=13,
        )
        fields = []
        for ax, tag, label, unit in zip(
            axes,
            ["freq", "param"],
            ["Full-band prediction", "Parameter recovery"],
            ["Gap (dB)", "Gap (Z-MSE)"],
        ):
            fields.append(tag + "_" + suffix)
            compare(
                ax,
                s,
                fields[-1],
                label,
                unit if n == 3 else "Rebound (%)" if n == 4 else "Epoch",
            )
        legend(fig, seeds_key())
        emit(fig, base, f"{n:02}_" + name, s[["variant", "dropout", "seed", *fields]])
    success = (
        table("success_rates").query("group=='Full' and checkpoint=='best_freq'").copy()
    )
    success["dropout"] = success.variant.map(RATES)
    fig, axes = sheet(
        6,
        "Candidate success rates",
        "500 validation UIDs per seed. Simultaneous success requires passing both thresholds.",
        3,
        3,
        w=15,
        h=11.3,
    )
    for ax, (band, th) in zip(
        axes, [(b, q) for b in ["full", "core", "both"] for q in [0.25, 0.5, 1]]
    ):
        z = success[(success.band == band) & (success.threshold == th)]
        compare(ax, z, "pct", f"{band.title()} ≤ {th:g} dB", "Success (%)")
    legend(fig, seeds_key())
    emit(fig, base, "06_success", success)
    bound = table("boundary_metrics").query("group=='Full'").copy()
    bound["dropout"] = bound.variant.map(RATES)
    bound["raw_pct"] = bound.outside_uid * 100
    bound["joint_pct"] = bound.joint_out * 100
    fig, axes = sheet(
        7,
        "Parameter legality",
        "Percentage of UIDs with at least one violation. Grid correction is accounted for separately.",
        2,
        3,
        15,
        8.6,
    )
    for ax, (metric, title, key) in zip(
        axes,
        [
            (m, t, k)
            for m, t in [("raw_pct", "Envelope"), ("joint_pct", "Joint domain")]
            for k in ["best_param", "best_freq", "last"]
        ],
    ):
        compare(
            ax, bound[bound.checkpoint == key], metric, title + " · " + key, "UIDs (%)"
        )
    legend(fig, seeds_key())
    emit(fig, base, "07_bounds", bound)
    h = table("trajectory")
    for n, metric, tr, unit in [
        (8, "candidate_mean", "train_eval_full_frequency_rmse", "Full RMSE (dB)"),
        (9, "z_mse", "train_eval_original_z_mse", "Original Z-MSE"),
    ]:
        fig, axes = small_panels(
            n,
            unit + "     /     fixed train and validation errors",
            "Bold lines are means, bands are ±1 sample SD. Thin lines show the three seeds, without smoothing.",
        )
        for i, v in enumerate(VAR):
            ax = axes[i]
            for col, color, txt in [
                (tr, teal, "Train"),
                (metric, orange, "Validation"),
            ]:
                a = h[h.variant == v].pivot(index="epoch", columns="seed", values=col)
                y = a.mean(axis=1).to_numpy()
                sd = a.std(axis=1).to_numpy()
                ax.fill_between(a.index, y - sd, y + sd, color=color, alpha=0.16, lw=0)
                ax.plot(a.index, a, color=color, lw=0.4, alpha=0.32)
                ax.plot(a.index, y, color=color, lw=1.3, label=txt)
            k = y.argmin()
            ax.scatter(k + 1, y[k], marker="*", color=navy, s=52, zorder=4)
            ax.set_title(f"{labels[i]}    /    {y[k]:.4f} at epoch {k + 1}")
            ax.set(xlim=(1, 300), xlabel="Epoch", ylabel=unit)
        axes[7].legend(
            *axes[0].get_legend_handles_labels(), frameon=False, loc="upper left"
        )
        axes[7].text(
            0.03,
            0.56,
            "Star: minimum of the mean curve\nTrain: 4,000 UIDs, dropout disabled\nValidation: 500 UIDs, same weights\nSelection uses each individual seed.",
            transform=axes[7].transAxes,
            va="top",
            linespacing=1.7,
        )
        emit(
            fig,
            base,
            f"{n:02}_learning",
            h[["variant", "dropout", "seed", "epoch", metric, tr]],
        )
    fig, axes = sheet(
        10,
        "Validation trajectories",
        "Mean over the same three seeds. Individual runs and spread are shown in Figures 08 and 09.",
        3,
        1,
        13,
        10,
    )
    for ax, metric, unit in zip(
        axes,
        ["candidate_mean", "candidate_core_mean", "z_mse"],
        ["Full RMSE (dB)", "Core RMSE (dB)", "Original Z-MSE"],
    ):
        for v, c, label in zip(VAR, colors, labels):
            y = h[h.variant == v].groupby("epoch")[metric].mean()
            ax.plot(y.index, y, lw=1.3, label=label, color=c)
        ax.set(xlim=(1, 300), xlabel="Epoch", ylabel=unit)
    legend(fig, axes[0].get_legend_handles_labels()[0])
    emit(fig, base, "10_validation", h)
    fig, axes = small_panels(
        11,
        "Parameter error versus frequency error",
        "Mean trajectory of 3 seeds with color indicating epoch. Pale gray paths show the individual seeds.",
    )
    for i, v in enumerate(VAR):
        ax = axes[i]
        g = h[h.variant == v]
        for _, a in g.groupby("seed"):
            ax.plot(a.z_mse, a.candidate_mean, lw=0.45, c="#9eabba", alpha=0.4)
        mean = g.groupby("epoch")[["z_mse", "candidate_mean"]].mean()
        ax.plot(mean.z_mse, mean.candidate_mean, lw=0.65, c=navy, alpha=0.5)
        points = ax.scatter(
            mean.z_mse, mean.candidate_mean, c=mean.index, cmap="viridis", s=9
        )
        ax.set(xlabel="Original Z-MSE", ylabel="Full RMSE (dB)")
        ax.set_title(labels[i])
    fig.colorbar(
        points,
        cax=axes[7].inset_axes([0.05, 0.53, 0.87, 0.12]),
        orientation="horizontal",
        label="Epoch",
    )
    emit(fig, base, "11_trajectory", h)
    front = h[h.pareto].copy()
    fig, axes = small_panels(
        12,
        "Nondominated validation checkpoints",
        "Each point is one observed epoch. Lower left is preferred. Lines join points in order of increasing Z-MSE.",
    )
    for i, v in enumerate(VAR):
        ax = axes[i]
        for seed, c, m in zip(seeds, [navy, teal, orange], markers):
            z = front[(front.variant == v) & (front.seed == seed)].sort_values("z_mse")
            ax.plot(
                z.z_mse,
                z.candidate_mean,
                color=c,
                marker=m,
                ms=3,
                lw=1,
                label=f"Seed {seed}",
            )
        ax.set(xlabel="Original Z-MSE", ylabel="Full RMSE (dB)")
        ax.set_title(labels[i])
    axes[7].legend(
        *axes[0].get_legend_handles_labels(), loc="center left", frameon=False
    )
    emit(fig, base, "12_pareto", front)

    per = csv(base / "tables/per_uid_metrics.csv.gz").query("checkpoint=='best_freq'")
    fig, axes = sheet(
        13,
        "Validation error distributions",
        "ECDF of per-UID full-band RMSE. Thin lines show individual seeds, thick lines the per-UID seed average.",
        3,
        1,
        12,
        10,
    )
    for label, ax in zip(["Full", "Regular", "Difficult"], axes):
        z = per if label == "Full" else per[per.difficulty == label]
        for v, c, lab in zip(VAR, colors, labels):
            sub = z[z.variant == v].pivot(
                index="uid", columns="seed", values="candidate"
            )
            n = len(sub)
            for y in sub.to_numpy().T:
                ax.step(
                    np.sort(y),
                    np.arange(1, n + 1) / n,
                    where="post",
                    color=c,
                    lw=0.45,
                    alpha=0.27,
                )
            ax.step(
                np.sort(sub.mean(1)),
                np.arange(1, n + 1) / n,
                where="post",
                color=c,
                lw=1.4,
                label=lab,
            )
        ax.set(
            xlabel="RMSE (dB)",
            ylabel="Cumulative share",
            xlim=(0, per.candidate.max() * 1.01),
        )
        ax.set_title(f"{label}    /    {n} UIDs")
    legend(fig, axes[0].get_legend_handles_labels()[0])
    emit(
        fig,
        base,
        "13_distributions",
        per[["variant", "seed", "uid", "difficulty", "candidate"]],
    )
    devices = (
        table("parameter_metrics")
        .query("group=='Full' and checkpoint=='best_param'")
        .copy()
    )
    devices["dropout"] = devices.variant.map(RATES)
    fig, axes = sheet(
        14,
        "Recovery by device",
        "Parameter-selected weights. Each panel shows the three seeds, mean, and one sample SD. Vertical scales vary by device.",
        4,
        4,
        19,
        14,
    )
    for j, name in enumerate(devices.parameter.unique()):
        for k, (metric, unit) in enumerate(
            [("r2", "R²"), ("contribution_pct", "Z error share (%)")]
        ):
            ax = axes[2 * j + k]
            compare(
                ax,
                devices[devices.parameter == name],
                metric,
                name + "  /  " + unit,
                unit,
            )
            if j >= 6:
                ax.set_facecolor("#fff7ea")
    legend(fig, seeds_key())
    emit(fig, base, "14_devices", devices)
    trade = table("tradeoff_checkpoints")
    fig, axes = sheet(
        15,
        "Validation trade-offs",
        "Means with one sample SD and individual seed points. A/B cap parameter error, C/D cap frequency error (+5% / +10%).",
        4,
        2,
        14,
        13,
    )
    for i, v in enumerate(VAR):
        ax = axes[i]
        for j, k in enumerate(["best_param", "best_freq", "last", "A", "B", "C", "D"]):
            z = trade[(trade.variant == v) & (trade.rule == k)]
            ax.scatter(z.z_mse, z.frequency, color=colors[j], alpha=0.55, s=15)
            ax.errorbar(
                z.z_mse.mean(),
                z.frequency.mean(),
                xerr=z.z_mse.std(),
                yerr=z.frequency.std(),
                color=colors[j],
                fmt="D",
                ms=5,
                capsize=2,
                elinewidth=1,
                label=k,
            )
        ax.set(xlabel="Original Z-MSE", ylabel="Full RMSE (dB)")
        ax.set_title(labels[i])
    axes[7].axis("off")
    axes[7].legend(
        *axes[0].get_legend_handles_labels(), loc="center left", ncol=2, frameon=False
    )
    emit(fig, base, "15_tradeoffs", trade)


if __name__ == "__main__":
    render(Path(__file__).resolve().parent)
