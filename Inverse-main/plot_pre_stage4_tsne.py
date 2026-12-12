"""Combined Stage 3A + Stage 3B + final pre-Stage-4 scans: two t-SNE figures.
Place in Inverse-main and run: python plot_pre_stage4_tsne.py
Dependencies: numpy, matplotlib, scikit-learn >= 1.5.
Based on plot_stage3ab_tsne.py; same features, phase weighting and t-SNE settings.
"""
from pathlib import Path
import inspect
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent
SETUP = ROOT / 'dataset' / 'setup'
OUTPUT = ROOT / 'dataset' / 'pre_stage4_tsne'
COLORS = {'SD-CTLE': 'tab:blue', 'Inductive': 'tab:orange',
          'Add-RC': 'tab:red', 'Multi-path': 'tab:green'}
# Explicit paths verified against GitHub. No implicit discovery of old runs.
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
PRE_STAGE4_BATCHES = {
    'SD-CTLE': 'SD-CTLE/rl_cs_pre_stage4_v03_3wd8j1bw',
    'Inductive': 'Ind/pre_stage4_small_ind_v03_zpkbgh3b',
    'Add-RC': 'add_rc/cs_clf52_v03_jh7icnpx',
    'Multi-path': 'Multi-path/pre_stage4_highfreq/lhs_v03_rm0pgax0',
}
TOPOLOGY_DIRS = {
    'SD-CTLE': '01_SD_CTLE',
    'Inductive': '02_CTLE_IND',
    'Add-RC': '04_CTLE_ADD_RC',
    'Multi-path': '03_CTLE_MULTI_PATH',
}
# Expected counts, not assumptions about actual AC success.
EXPECTED = {
    'Stage 3A': dict.fromkeys(COLORS, 500),
    'Stage 3B': {'SD-CTLE': 445, 'Inductive': 592, 'Add-RC': 592, 'Multi-path': 788},
    'Pre-Stage 4': {'SD-CTLE': 62, 'Inductive': 73, 'Add-RC': 52, 'Multi-path': 100},
}
STAGES = [('Stage 3A', STAGE3A_BATCHES), ('Stage 3B', STAGE3B_BATCHES),
          ('Pre-Stage 4', PRE_STAGE4_BATCHES)]


def find_data(label, batches):
    override = batches[label]
    paths = [override] if isinstance(override, str) else override
    files = []
    for relative in paths:
        folder = SETUP / relative / 'CTLE_Dataset'
        expected = folder / TOPOLOGY_DIRS[label] / 'ac_response.npz'
        matches = sorted(folder.rglob('ac_response.npz'))
        if len(matches) != 1 or matches[0] != expected:
            raise RuntimeError(f'{label}: expected exactly {expected}; found {matches}. '
                               'Check that the complete latest batch is downloaded.')
        files.append(expected)
    return files


def validate_batch_paths():
    seen = set()
    for stage, batches in STAGES:
        for label in COLORS:
            for path in find_data(label, batches):
                resolved = path.resolve()
                if resolved in seen:
                    raise RuntimeError(f'Duplicate source across batches: {stage} {path}')
                seen.add(resolved)


def load_features(stage, batches):
    print(f'\n===== {stage} =====', flush=True)
    magnitudes, phases, labels = [], [], []
    grid = np.logspace(5, 11, 1201)
    for label in COLORS:
        paths = find_data(label, batches)
        total, used = 0, 0
        for path in paths:
            freq_path = path.parent.parent / 'frequency.npy'
            if not freq_path.is_file():
                freq_path = path.parent / 'frequency.npy'
            if not freq_path.is_file():
                raise FileNotFoundError(f'{label}: frequency.npy missing near {path}')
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
                        raise ValueError(f'{label}: invalid or duplicate sample_ids in {path}')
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
                print('  Warning: no usable AC responses in this batch')
                continue
            amp, real, imag = amp[valid], real[valid], imag[valid]
            magnitudes.append(20 * np.log10(amp))
            # Unit phasor: cos(phi), sin(phi), avoiding phase wrap discontinuities.
            phases.append(np.column_stack((real / amp, imag / amp)))
            labels.extend([label] * len(amp))
        print(f'{label} combined: {len(paths)} batch(es) | Total: {total} | '
              f'Used: {used} | Invalid AC: {total - used}')
        expected = EXPECTED[stage][label]
        if used != expected:
            print(f'  Warning: {stage} {label}: expected {expected} valid rows; '
                  f'found {used}. Using actual valid rows, not the expected count.')
        if used == 0:
            raise ValueError(f'{label}: no usable AC responses across its {stage} batches')
    return np.concatenate(magnitudes), np.concatenate(phases), np.asarray(labels)


def phase_weight(magnitude, phase):
    mag_spread = magnitude.var(axis=0).sum()
    phase_spread = phase.var(axis=0).sum()
    if min(mag_spread, phase_spread) <= 0:
        raise ValueError('Both feature blocks need between-sample variation')
    return np.sqrt(mag_spread / phase_spread)


def draw(features, labels, title, filename):
    print(f'\nRunning {title} on {len(labels)} samples...', flush=True)
    # max_iter renamed from n_iter in sklearn 1.5; keep the same value.
    iter_key = 'max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter'
    xy = TSNE(n_components=2, perplexity=30,
              random_state=42, init='pca', learning_rate='auto',
              verbose=1, **{iter_key: 1000}).fit_transform(features)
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


def plot_dataset(mag, phase, labels):
    if len(labels) <= 30:
        raise ValueError('t-SNE perplexity=30 requires more than 30 samples')
    # Identical sample order in both plots. No subsampling or per-topology scaling.
    order = np.random.default_rng(42).permutation(len(labels))
    mag, phase, labels = mag[order], phase[order], labels[order]
    weight = phase_weight(mag, phase)
    joint = np.column_stack((mag, weight * phase))
    print(f'\nCombined dataset: {len(labels)} samples | Phase weight: {weight:.6g}')
    print(f'Magnitude: {mag.shape} | Magnitude + phase: {joint.shape}')
    draw(mag, labels, 'Pre-Stage 4: t-SNE of magnitude responses',
         'pre_stage4_magnitude_tsne.png')
    draw(joint, labels, 'Pre-Stage 4: t-SNE of magnitude + phase responses',
         'pre_stage4_magnitude_phase_tsne.png')


def main():
    if not SETUP.is_dir():
        raise FileNotFoundError(f'{SETUP} not found. Place this script in Inverse-main.')
    validate_batch_paths()
    datasets = [load_features(stage, batches) for stage, batches in STAGES]
    print('\n===== Sample summary (valid AC only) =====')
    print(f'{"Topology":<14} {"Stage 3A":>10} {"Stage 3B":>10} {"Pre-Stage 4":>12} {"Combined":>10}')
    for label in COLORS:
        a, b, c = [int((d[2] == label).sum()) for d in datasets]
        print(f'{label:<14} {a:>10} {b:>10} {c:>12} {a+b+c:>10}')
    a, b, c = [len(d[2]) for d in datasets]
    print(f'{"Total":<14} {a:>10} {b:>10} {c:>12} {a+b+c:>10}')
    # Merge high-dimensional responses, not old 2-D embeddings.
    combined = tuple(np.concatenate(parts, axis=0) for parts in zip(*datasets))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_dataset(*combined)


if __name__ == '__main__':
    main()
