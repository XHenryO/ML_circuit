import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.io_tools import read


def finish(fig, path, title):
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def label(block):
    return f"{block.identity['version']} | {block.topology} | " + (
        "SMOKE" if block.identity["smoke"] else "UniSize-Net"
    )


def training(run, history, block):
    out = run / "figures"
    out.mkdir()
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, k in zip(axes, ["mse", "rmse", "lr"], strict=True):
        for col in [k] if k == "lr" else ["train_" + k, "val_" + k]:
            ax.plot(df.epoch, df[col], label=col)
        ax.set(xlabel="Epoch", ylabel=k.upper())
        ax.legend()
    finish(
        fig,
        out / "training.png",
        f"{label(block)} | train {block.stats['n']} / val {len(block.sets['val'])}",
    )


def recovery(out, block, y, p, re, scores):
    n = len(block.names)
    title = (
        f"{label(block)} | {scores['split']} n={len(y)} | {scores['sha256'][:10]} | raw"
    )
    fig, axes = plt.subplots(n, 3, figsize=(11, 2.55 * n))
    for j, (a, b, c) in enumerate(axes):
        name = block.names[j]
        unit = block.stats["units"][j]
        a.scatter(y[:, j], p[:, j], s=5, alpha=0.45)
        ends = [y[:, j].min(), y[:, j].max()]
        a.plot(ends, ends, color="#ca5935", lw=1)
        a.set(xlabel=f"True {name} ({unit})", ylabel=f"Predicted ({unit})")
        r = np.sort(re[np.isfinite(re[:, j]), j]) * 100
        b.hist(r, bins=30, color="#217c77")
        b.set(xlabel="Relative error (%)", ylabel="Count")
        if len(r):
            c.step(r, np.arange(1, len(r) + 1) / len(r), where="post")
        c.set(xlabel="Relative error (%)", ylabel="CDF")
    finish(fig, out / "recovery.png", title)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(
        block.names,
        [
            v["r2"] if v["r2"] is not None else np.nan
            for v in scores["physical"].values()
        ],
    )
    ax.set_xlabel("R²")
    finish(fig, out / "r2.png", title)


def comparison(out, runs):
    rows = []
    for t, run in runs.items():
        s = read(run / "summary.json")
        for split in ("val", "test"):
            if split in s:
                rows.append(dict(topology=t, split=split, run=run.name, **s[split]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)
    ident = read(next(iter(runs.values())) / "identity.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["rmse", "r2"], strict=True):
        df.pivot(index="topology", columns="split", values=key).plot.bar(ax=ax, rot=15)
        ax.set_ylabel("Normalized " + key.upper())
    finish(
        fig,
        out / "comparison.png",
        f"{ident['config']['experiment']} | {ident['version']} | n={df.n.iloc[0]} per split/topology | smoke={ident['smoke']}",
    )
