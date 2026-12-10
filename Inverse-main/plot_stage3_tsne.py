"""Compare Stage 3 magnitude-only and magnitude-plus-phase t-SNE.
Run from Inverse-main: python plot_stage3_tsne.py
Requires numpy, matplotlib, scikit-learn >= 1.5.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save PNGs without opening a blocking GUI window.
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "setup"
OUTPUT = ROOT / "stage3_tsne"
SEED = 42
N_SAMPLES = 500
N_FREQ = 1201

# Stage 3 batch paths verified in XHenryO/ML_circuit/Inverse-main.
DATASETS = {
    "SD-CTLE": "SD-CTLE/joint500_v03_g6th_4zh/CTLE_Dataset/01_SD_CTLE",
    "Inductive Peaking": "Ind/stage3_lhs_v03_isyirp2s/CTLE_Dataset/02_CTLE_IND",
    "Multi-path": "Multi-path/lhs_v03_o2rdd1xd/CTLE_Dataset/03_CTLE_MULTI_PATH",
    "Additional RC": "add_rc/lhs500_v03_urc2h5t2/CTLE_Dataset/04_CTLE_ADD_RC",
}
COLORS = {
    "SD-CTLE": "tab:blue",
    "Inductive Peaking": "tab:orange",
    "Multi-path": "tab:green",
    "Additional RC": "tab:red",
}


def load_features():
    magnitudes, phases, labels = [], [], []
    grid = None

    for label, relative_path in DATASETS.items():
        folder = DATA / relative_path
        freq = np.load(folder.parent / "frequency.npy", allow_pickle=False)
        with np.load(folder / "ac_response.npz", allow_pickle=False) as archive:
            real = archive["H_real"]
            imag = archive["H_imag"]
            ids = archive["sample_ids"]

        # Stop rather than silently use old, missing or inconsistent samples.
        if (freq.shape != (N_FREQ,) or not np.isfinite(freq).all()
                or not np.allclose(freq, np.logspace(5, 11, N_FREQ), rtol=1e-6, atol=0)):
            raise ValueError(f"Unexpected frequency grid: {label}")
        if grid is None:
            grid = freq
        elif not np.allclose(freq, grid, rtol=1e-6, atol=0):
            raise ValueError(f"Inconsistent frequency grid: {label}")

        expected = (N_SAMPLES, N_FREQ)
        if real.shape != expected or imag.shape != expected:
            raise ValueError(f"{label}: expected {expected}, got {real.shape}, {imag.shape}")
        if ids.shape != (N_SAMPLES,) or len(np.unique(ids)) != N_SAMPLES:
            raise ValueError(f"Missing or duplicate sample IDs: {label}")
        if not (np.isfinite(real).all() and np.isfinite(imag).all()):
            raise ValueError(f"Non-finite AC response: {label}")

        amplitude = np.hypot(real, imag)
        if np.any(amplitude <= 0) or not np.isfinite(amplitude).all():
            raise ValueError(f"Zero or invalid amplitude (phase undefined): {label}")

        # Magnitude in dB; phase represented by unit phasors.
        mag = 20 * np.log10(amplitude)
        phase = np.concatenate((real / amplitude, imag / amplitude), axis=1)
        magnitudes.append(mag)
        phases.append(phase)
        labels.extend([label] * N_SAMPLES)
        print(f"Loaded {label}: {len(ids)} samples, {len(freq)} frequencies", flush=True)

    mag = np.concatenate(magnitudes, axis=0)
    phase = np.concatenate(phases, axis=0)
    labels = np.asarray(labels)
    # Shuffle once so both t-SNE runs use the identical sample order.
    order = np.random.default_rng(SEED).permutation(len(labels))
    return mag[order], phase[order], labels[order]


def phase_weight(mag, phase):
    """Equalize the two feature blocks' mean squared pairwise distances."""
    mag_spread = mag.var(axis=0).sum()
    phase_spread = phase.var(axis=0).sum()
    if min(mag_spread, phase_spread) <= 0:
        raise ValueError("Both feature blocks need between-sample variation")
    return np.sqrt(mag_spread / phase_spread)


def plot_tsne(features, labels, title, filename):
    print(f"\nRunning {title}: {features.shape}", flush=True)
    xy = TSNE(
        n_components=2,
        perplexity=30,
        max_iter=1000,
        random_state=SEED,
        init="pca",
        learning_rate="auto",
        verbose=2,
    ).fit_transform(features)

    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    # Plot all points in shuffled order so one topology is not always on top.
    point_colors = [COLORS[label] for label in labels]
    ax.scatter(xy[:, 0], xy[:, 1], c=point_colors, s=17,
               alpha=0.8, linewidths=0)
    for label, color in COLORS.items():
        ax.scatter([], [], color=color, s=25,
                   label=f"{label} ({np.sum(labels == label)})")
    ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", aspect="equal")
    ax.set_title(title, fontsize=15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=False)
    fig.savefig(OUTPUT / filename, dpi=400)
    plt.close(fig)
    print(f"Saved: {OUTPUT / filename}", flush=True)


def main():
    mag, phase, labels = load_features()
    weight = phase_weight(mag, phase)
    joint = np.concatenate((mag, weight * phase), axis=1)
    print(f"Total samples: {len(labels)}; phase weight: {weight:.6g}", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_tsne(mag, labels, "Magnitude only", "magnitude_tsne.png")
    plot_tsne(joint, labels, "Magnitude + phase", "magnitude_phase_tsne.png")
    print("\nBoth t-SNE plots completed.", flush=True)


if __name__ == "__main__":
    main()
