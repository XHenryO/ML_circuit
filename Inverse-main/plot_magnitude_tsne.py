"""Plot FALCON-style t-SNE for the magnitude responses in t-sne-data.

Run with Python, NumPy, Matplotlib and scikit-learn >= 1.5.
"""

import csv
from pathlib import Path
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


ROOT = Path(__file__).resolve().parent
COLORS = {"ctle": "#0072B2", "indi": "#D55E00", "multi": "#009E73"}


def load_responses(directory):
    samples = []
    for path in directory.glob("*.csv"):
        match = re.fullmatch(r"(ctle|indi|multi)(\d+)", path.stem)
        if match:
            samples.append((match[1], int(match[2]), path))
    samples.sort()
    if {label for label, _, _ in samples} != set(COLORS):
        raise ValueError(f"Expected ctle, indi and multi response files in {directory}")

    grid = None
    curves, labels = [], []
    for label, _, path in samples:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            column = "H_db" if label == "multi" else "magnitude_db"
            values = np.array([(float(r["frequency_hz"]), float(r[column])) for r in rows])
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"Empty or non-finite response in {path.name}")
        frequency, magnitude = values.T
        if grid is None:
            grid = frequency
        if (frequency.shape != grid.shape or np.any(np.diff(frequency) <= 0)
                or not np.allclose(frequency, grid, rtol=1e-6, atol=0)):
            raise ValueError(f"Frequency grid mismatch in {path.name}")
        curves.append(magnitude)
        labels.append(label)

    # Match the seeded sample shuffle in FALCON's plot_tsne.
    order = list(range(len(curves)))
    random.Random(42).shuffle(order)
    return np.array(curves)[order], np.array(labels)[order], grid


def main():
    curves, labels, grid = load_responses(ROOT / "t-sne-data")
    embedding = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42,
                     init="pca", learning_rate="auto").fit_transform(curves)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for label, color in COLORS.items():
        points = embedding[labels == label]
        ax.scatter(*points.T, s=21, color=color, alpha=0.85, linewidths=0,
                   label=f"{label} ({len(points)})")
    ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", aspect="equal")
    ax.set_title("t-SNE of magnitude responses", loc="left", fontsize=16, pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Circuit class", loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    output = ROOT / "magnitude_tsne.png"
    fig.savefig(output, dpi=400)
    plt.close(fig)
    print(f"{len(curves)} responses x {len(grid)} frequencies "
          f"({grid[0]:g} to {grid[-1]:g} Hz) -> {output}")


if __name__ == "__main__":
    main()
