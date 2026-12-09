"""Stage 3A and combined Stage 3A + 3B: four t-SNE figures.
Place in Inverse-main and run: python plot_stage3ab_tsne.py
Dependencies: numpy, matplotlib, scikit-learn >= 1.5.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent
SETUP = ROOT / 'dataset' / 'setup'
OUTPUT = ROOT / 'dataset' / 'stage3ab_tsne'
COLORS = {'SD-CTLE': 'tab:blue', 'Inductive': 'tab:orange',
          'Add-RC': 'tab:red', 'Multi-path': 'tab:green'}
# Exact batch paths relative to dataset/setup. No implicit discovery of old runs.
STAGE3A_BATCHES = {
    'SD-CTLE': 'SD-CTLE/joint500_v03_g6th_4zh',
    'Inductive': 'Ind/stage3_lhs_v03_isyirp2s',
    'Add-RC': 'add_rc/lhs500_v03_urc2h5t2',
    'Multi-path': 'Multi-path/lhs_v03_o2rdd1xd',
}
STAGE3B_BATCHES = {
    'SD-CTLE': 'SD-CTLE/stage3b_both_v03_tohupl03',
    'Inductive': [
        'Ind/stage3b_step1_v03_900xbd0z',
        'Ind/stage3b_step2_v03_d458xwdq',
        'Ind/stage3b_step3_v03_1b6gh469',
    ],
    'Add-RC': 'add_rc/stage3b592_v03_3bb9c0ku',
    'Multi-path': 'Multi-path/followup/lhs_v03_04pspk_w',
}
TOPOLOGY_DIRS = {
    'SD-CTLE': '01_SD_CTLE',
    'Inductive': '02_CTLE_IND',
    'Add-RC': '04_CTLE_ADD_RC',
    'Multi-path': '03_CTLE_MULTI_PATH',
}


def find_data(label, batches):
    override = batches[label]
    paths = [override] if isinstance(override, str) else override
    files = []
    for relative in paths:
        batch = SETUP / relative
        # Require one NPZ in the canonical CTLE_Dataset, not raw CTLE_Work.
        folder = batch / 'CTLE_Dataset'
        matches = sorted(folder.rglob('ac_response.npz'))
        if len(matches) != 1:
            raise RuntimeError(f'{label}: expected one AC file in {folder}, '
                               f'found {len(matches)}: {matches}\n'
                               'Check STAGE3A_BATCHES / STAGE3B_BATCHES paths.')
        expected = folder / TOPOLOGY_DIRS[label] / 'ac_response.npz'
        if matches[0] != expected:
            raise RuntimeError(f'{label}: unexpected topology path: {matches[0]} '
                               f'(expected {expected})')
        files.append(matches[0])
    return files


def validate_batch_paths():
    seen = set()
    for stage, batches in [('Stage 3A', STAGE3A_BATCHES),
                           ('Stage 3B', STAGE3B_BATCHES)]:
        for label in COLORS:
            for path in find_data(label, batches):
                resolved = path.resolve()
                if resolved in seen:
                    raise RuntimeError(f'Duplicate source across batches: {stage} {path}')
                seen.add(resolved)


def load_features(stage, batches):
    print(f"\n===== {stage} =====", flush=True)
    magnitudes, phases, labels = [], [], []
    grid = np.logspace(5, 11, 1201)
    for label in COLORS:
        paths = find_data(label, batches)
        total, used = 0, 0
        for path in paths:
            # The new scan stores the shared grid at CTLE_Dataset/frequency.npy.
            # Accept a topology-local grid too, if that layout is used by a batch.
            freq_path = path.parent.parent / 'frequency.npy'
            if not freq_path.is_file():
                freq_path = path.parent / 'frequency.npy'
            if not freq_path.is_file():
                raise FileNotFoundError(
                    f'{label}: frequency.npy missing in {path.parent.parent} and {path.parent}'
                )
            freq = np.load(freq_path, allow_pickle=False)
            if freq.shape != grid.shape or not np.allclose(freq, grid, rtol=1e-6, atol=0):
                raise ValueError(f'{label}: inconsistent frequency grid: {path}')
            with np.load(path, allow_pickle=False) as data:
                real = np.asarray(data['H_real'], dtype=np.float64)
                imag = np.asarray(data['H_imag'], dtype=np.float64)
                if real.ndim != 2 or real.shape != imag.shape or real.shape[1] != grid.size:
                    raise ValueError(f'{label}: unexpected response shape {real.shape}, {imag.shape}')
                if 'sample_ids' in data.files:
                    ids = data['sample_ids']
                    if ids.ndim != 1 or len(ids) != len(real) or len(np.unique(ids)) != len(ids):
                        raise ValueError(f'{label}: invalid or duplicate sample_ids')
                else:
                    ids = np.arange(len(real))
            amp = np.hypot(real, imag)
            valid = (np.isfinite(real) & np.isfinite(imag) & np.isfinite(amp)
                     & (amp > 0)).all(axis=1)
            print(f'\n{label}: {path.relative_to(ROOT)}')
            print(f'  Total: {len(real)} | Used: {valid.sum()} | Invalid AC: {(~valid).sum()}')
            if not valid.all():
                print('  Excluded sample IDs:', ids[~valid].tolist())
            total += len(real)
            used += int(valid.sum())
            if not valid.any():
                print(f'  Warning: no usable AC responses in this batch')
                continue
            amp, real, imag = amp[valid], real[valid], imag[valid]
            magnitudes.append(20 * np.log10(amp))
            # Same unit-phasor encoding as the previous script; avoids phase wrapping.
            phases.append(np.column_stack((real / amp, imag / amp)))
            labels.extend([label] * len(amp))
        print(f'{label} combined: {len(paths)} batch(es) | Total: {total} | '
              f'Used: {used} | Invalid AC: {total - used}')
        if used == 0:
            raise ValueError(f'{label}: no usable AC responses across its batches')
    mag = np.concatenate(magnitudes)
    phase = np.concatenate(phases)
    labels = np.asarray(labels)
    return mag, phase, labels


def phase_weight(magnitude, phase):
    mag_spread = magnitude.var(axis=0).sum()
    phase_spread = phase.var(axis=0).sum()
    if min(mag_spread, phase_spread) <= 0:
        raise ValueError('Both feature blocks need between-sample variation')
    return np.sqrt(mag_spread / phase_spread)


def draw(features, labels, title, filename):
    print(f'\nRunning {title} on {len(labels)} samples...', flush=True)
    xy = TSNE(n_components=2, perplexity=30, max_iter=1000,
              random_state=42, init='pca', learning_rate='auto',
              verbose=1).fit_transform(features)
    fig, ax = plt.subplots(figsize=(10, 7), layout='constrained')
    for label, color in COLORS.items():
        mask = labels == label
        ax.scatter(*xy[mask].T, s=17, alpha=0.85, linewidths=0,
                   color=color, label=f'{label} ({mask.sum()})')
    ax.set(xlabel='t-SNE 1', ylabel='t-SNE 2', aspect='equal')
    ax.set_title(title, fontsize=16)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(title='Circuit topology', loc='upper left',
              bbox_to_anchor=(1.02, 1), frameon=False)
    output = OUTPUT / filename
    fig.savefig(output, dpi=400)
    plt.close(fig)
    print(f'Saved: {output}', flush=True)


def plot_dataset(mag, phase, labels, title, prefix):
    if len(labels) <= 30:
        raise ValueError('t-SNE perplexity=30 requires more than 30 samples')
    # Same sample order for both feature variants, without subsampling.
    order = np.random.default_rng(42).permutation(len(labels))
    mag, phase, labels = mag[order], phase[order], labels[order]
    # Recompute the same variance-balancing formula for each dataset.
    weight = phase_weight(mag, phase)
    joint = np.column_stack((mag, weight * phase))
    print(f'\n{title}: Total samples: {len(labels)} | Phase weight: {weight:.6g}')
    print(f'Magnitude: {mag.shape} | Magnitude + phase: {joint.shape}')
    draw(mag, labels, f'{title}: t-SNE of magnitude responses',
         f'{prefix}_magnitude_tsne.png')
    draw(joint, labels, f'{title}: t-SNE of magnitude + phase responses',
         f'{prefix}_magnitude_phase_tsne.png')


def main():
    if not SETUP.is_dir():
        raise FileNotFoundError(f'{SETUP} not found. Place this script in Inverse-main.')
    validate_batch_paths()
    a = load_features('Stage 3A', STAGE3A_BATCHES)
    b = load_features('Stage 3B', STAGE3B_BATCHES)
    print('\n===== Sample summary (valid AC only) =====')
    print(f'{"Topology":<14} {"Stage 3A":>10} {"Stage 3B":>10} {"Combined":>10}')
    for label in COLORS:
        na, nb = (a[2] == label).sum(), (b[2] == label).sum()
        print(f'{label:<14} {na:>10} {nb:>10} {na+nb:>10}')
    print(f'{"Total":<14} {len(a[2]):>10} {len(b[2]):>10} {len(a[2])+len(b[2]):>10}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_dataset(*a, 'Stage 3A', 'stage3a')
    # Concatenate original feature matrices, NOT separate t-SNE coordinates.
    combined = tuple(np.concatenate((x, y), axis=0) for x, y in zip(a, b))
    plot_dataset(*combined, 'Stage 3A + 3B', 'stage3ab')


if __name__ == '__main__':
    main()
