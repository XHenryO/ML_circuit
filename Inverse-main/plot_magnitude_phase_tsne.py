"""Compare magnitude-only and magnitude-plus-phase features on the same responses.

Run: python plot_magnitude_phase_tsne.py
Dependencies: NumPy, Matplotlib and scikit-learn >= 1.5.
"""

import csv
import random

import numpy as np
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from plot_magnitude_tsne import COLORS, ROOT, plt


def load_features(directory):
    files = []
    for label in COLORS:
        paths = [p for p in directory.glob(f"{label}*.csv")
                 if p.stem[len(label):].isdigit()]
        if not paths:
            raise ValueError(f"No {label} responses in {directory}")
        files.extend((label, path) for path in sorted(paths, key=lambda p: int(p.stem[len(label):])))
    random.Random(42).shuffle(files)

    magnitudes, phases, labels = [], [], []
    grid = None
    for label, path in files:
        key = "H_db" if label == "multi" else "magnitude_db"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            data = np.array([[float(row[k]) for k in ("frequency_hz", key, "H_real", "H_imag")]
                             for row in csv.DictReader(stream)])
        if not data.size or not np.isfinite(data).all():
            raise ValueError(f"Empty or non-finite data in {path.name}")
        freq, mag, real, imag = data.T
        if grid is None:
            grid = freq
        if (freq.shape != grid.shape or np.any(np.diff(freq) <= 0)
                or not np.allclose(freq, grid, rtol=1e-6, atol=0)):
            raise ValueError(f"Inconsistent frequency grid in {path.name}")
        amplitude = np.hypot(real, imag)
        if (amplitude == 0).any():
            raise ValueError(f"Undefined phase at zero amplitude in {path.name}")
        # Unit phasors encode cos(phi), sin(phi) without a jump at +/-180 degrees.
        phases.append(np.r_[real / amplitude, imag / amplitude])
        magnitudes.append(mag)
        labels.append(label)
    # The original balanced cohort predates the additional CTLE holdout batches.
    original = np.array([int(path.stem[len(label):]) <= 200 for label, path in files])
    return np.array(magnitudes), np.array(phases), np.array(labels), original


def phase_weight(magnitude, phase):
    """Equalize each block's mean squared distance between responses."""
    mag_spread = magnitude.var(axis=0).sum()
    phase_spread = phase.var(axis=0).sum()
    if min(mag_spread, phase_spread) <= 0:
        raise ValueError("Both feature blocks need between-sample variation")
    return np.sqrt(mag_spread / phase_spread)


def cross_validate(mag, phase, labels):
    correct = np.zeros((2, len(labels)), dtype=bool)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(mag, labels):
        weight = phase_weight(mag[train], phase[train])
        joint = np.column_stack((mag, weight * phase))
        for i, features in enumerate((mag, joint)):
            model = KNeighborsClassifier(n_neighbors=5)
            model.fit(features[train], labels[train])
            correct[i, test] = model.predict(features[test]) == labels[test]
    return correct


def main():
    mag, phase, labels, original = load_features(ROOT / "t-sne-data")
    correct = cross_validate(mag[original], phase[original], labels[original])
    joint = np.column_stack((mag, phase_weight(mag, phase) * phase))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    for ax, features, name, hits in zip(axes, (mag, joint),
                                        ("Magnitude only", "Magnitude + phase"), correct):
        xy = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42,
                  init="pca", learning_rate="auto").fit_transform(features)
        for label, color in COLORS.items():
            mask = labels == label
            ax.scatter(*xy[mask].T, s=17, alpha=0.85, linewidths=0, color=color,
                       label=f"{label} ({mask.sum()})")
        ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", aspect="equal")
        ax.set_title(name, fontsize=14)
        ax.spines[["top", "right"]].set_visible(False)
        print(f"{name}: {hits.sum()}/{len(hits)} correct on original cohort")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=len(COLORS), frameon=False)
    output = ROOT / "magnitude_phase_tsne.png"
    fig.savefig(output, dpi=400)
    plt.close(fig)
    print(f"Newly correct: {(~correct[0] & correct[1]).sum()}, "
          f"newly incorrect: {(correct[0] & ~correct[1]).sum()}")
    print(output)


if __name__ == "__main__":
    main()
