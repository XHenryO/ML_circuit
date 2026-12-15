"""Plot only measured values, alongside machine-readable tables."""

from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@contextmanager
def chart(root, name, title, ylabel, xlabel="", size=(8, 4.6)):
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    try:
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        yield ax
        fig.savefig(folder / f"{name}.png", dpi=180)
    finally:
        plt.close(fig)


def history_plots(root, history, kind):
    for key in ["loss", "accuracy"] if kind == "mlp" else ["loss"]:
        label = (
            "Accuracy"
            if key == "accuracy"
            else ("Cross entropy" if kind == "mlp" else "Masked MSE")
        )
        with chart(root, key, "Training and validation", label, "Epoch") as ax:
            for split in ("train", "val"):
                ax.plot(history.epoch, history[f"{split}_{key}"], label=split)
            ax.legend()


def classification_plots(out, scores, classes, groups, matrices):
    for name, cm in matrices.items():
        normalized = name.endswith("normalized")
        with chart(
            out,
            name,
            "Row fractions" if normalized else "Sample counts",
            "True topology",
            "Predicted topology",
            (6.6, 5.4),
        ) as ax:
            ax.grid(False)
            high = 1.0 if normalized else cm.to_numpy().max()
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=high)
            ax.set_xticks(range(len(cm)), cm.columns)
            ax.set_yticks(range(len(cm)), cm.index)
            for i, j in np.ndindex(cm.shape):
                v = cm.iloc[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.1%}" if normalized else str(v),
                    ha="center",
                    va="center",
                    color="white" if v > high * 0.5 else "black",
                )
    with chart(out, "topology", "Classification by topology", "Score") as ax:
        classes[["precision", "recall", "f1"]].plot.bar(ax=ax, rot=0, ylim=(0, 1.08))
    with chart(out, "top_k", "Candidate coverage", "Accuracy") as ax:
        ax.bar(["Top 1", "Top 2", "Top 3"], [scores[f"top_{i}"] for i in (1, 2, 3)])
        ax.set_ylim(0, 1.04)
    op = groups[groups.group == "numeric_op_pass"].set_index("value")
    with chart(out, "op", "Numeric OP subsets", "Score") as ax:
        op[["top_1", "macro_f1"]].plot.bar(ax=ax, rot=0, ylim=(0, 1.05), xlabel="Numeric OP pass")


def regression_plots(out, samples, frequency, bands, hz, true, predicted):
    for key in ("topology", "sampling_group"):
        blocks = list(samples.groupby(key, sort=True))
        with chart(
            out, key, "Sample RMSE distributions", key, "RMSE (dB)", (9, max(4, 0.46 * len(blocks)))
        ) as ax:
            ax.boxplot(
                [g.rmse_db for _, g in blocks],
                orientation="horizontal",
                tick_labels=[f"{name} (n={len(g)})" for name, g in blocks],
            )
    with chart(
        out, "frequency", "Error on the selected grid", "RMSE (dB)", "Frequency (GHz)"
    ) as ax:
        ax.semilogx(frequency.frequency_hz / 1e9, frequency.rmse_db)
    with chart(out, "bands", "Band error", "RMSE (dB)", "Frequency band (GHz)") as ax:
        ax.bar(bands.band, bands.rmse_db)
    for key, label in [
        ("peaking_db", "Peaking (dB)"),
        ("peak_gain_db", "Peak gain (dB)"),
        ("peak_frequency_ghz", "Peak frequency (GHz)"),
    ]:
        with chart(
            out,
            key,
            "True and predicted values on the selected grid",
            "Predicted " + label,
            "True " + label,
        ) as ax:
            x, y = samples["true_" + key], samples["pred_" + key]
            for region, g in samples.groupby("true_peak_location"):
                ax.scatter(x.loc[g.index], y.loc[g.index], s=9, alpha=0.5, label=region)
            limits = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(limits, limits, color="black", ls="--", lw=1)
            ax.legend()
    chosen = []
    for key in ("topology", "sampling_group"):
        for name, g in samples.groupby(key, sort=True):
            order = g.sort_values(["rmse_db", "uid"])
            for level, i in (("low", 0), ("median", (len(g) - 1) // 2), ("highest", -1)):
                row = order.iloc[i]
                j = int(row.prediction_row)
                chosen.append(
                    dict(
                        group=key,
                        value=name,
                        level=level,
                        uid=row.uid,
                        prediction_row=j,
                        rmse_db=row.rmse_db,
                        figure=f"sample_{j}.png",
                    )
                )
    selected = pd.DataFrame(chosen)
    selected.to_csv(out / "representatives.csv", index=False)
    for j in selected.prediction_row.unique():
        row = samples.iloc[j]
        title = f"{row.topology} · {row.sample_id} · RMSE {row.rmse_db:.3f} dB"
        with chart(out, f"sample_{j}", title, "Magnitude (dB)", "Frequency (GHz)") as ax:
            ax.semilogx(hz / 1e9, true[j], label="True", lw=2.2)
            ax.semilogx(hz / 1e9, predicted[j], "--", label="Predicted")
            ax.legend()


def curve_plot(root, results, key):
    summary = results.groupby("per_topology")[key].agg(["count", "mean", "std"])
    summary.to_csv(root / "curve_summary.csv")
    with chart(
        root, "learning_curve", "Validation at the best epoch", key, "Training samples per topology"
    ) as ax:
        for _, g in results.groupby(["subset_seed", "training_seed"]):
            ax.plot(g.per_topology, g[key], alpha=0.35, color="slategray")
        ax.plot(summary.index, summary["mean"], "o-", label="Mean across runs")
        ax.legend()
