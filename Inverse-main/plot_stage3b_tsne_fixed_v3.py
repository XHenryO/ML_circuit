"""Stage 3B only: magnitude and magnitude + phase t-SNE.
Place in Inverse-main and run: python plot_stage3b_tsne_fixed_v3.py
Dependencies: numpy, matplotlib, scikit-learn >= 1.5.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent
SETUP = ROOT / 'dataset' / 'setup'
OUTPUT = ROOT / 'dataset' / 'stage3b_tsne'
COLORS = {'SD-CTLE': 'tab:blue', 'Inductive': 'tab:orange',
          'Add-RC': 'tab:red', 'Multi-path': 'tab:green'}
# Paths relative to dataset/setup. Only new scan directories are eligible.
# A topology may use one batch path or a list of explicit batch paths.
# Explicit lists include all confirmed Stage 3B steps, not old runs.
BATCH_OVERRIDE = {
    'SD-CTLE': None,
    'Inductive': [
        'Ind/stage3b_step1_v03_900xbd0z',
        'Ind/stage3b_step2_v03_d458xwdq',
        'Ind/stage3b_step3_v03_1b6gh469',
    ],
    'Add-RC': 'add_rc/stage3b592_v03_3bb9c0ku',
    'Multi-path': 'Multi-path/followup/lhs_v03_04pspk_w',
}
ALIASES = {
    'SD-CTLE': {'sdctle'},
    'Inductive': {'ind', 'indi', 'inductive', 'inductivepeaking', 'ctleind',
                  'ctleinductive', 'ctleinductivepeaking', 'ctleindpeaking'},
    'Add-RC': {'addrc', 'ctleaddrc', 'additionalrc'},
    'Multi-path': {'multipath', 'ctlemultipath', 'multi'},
}


def normalized(name):
    return ''.join(c for c in name.lower() if c.isalnum())


def find_new_data(label):
    override = BATCH_OVERRIDE[label]
    if override:
        paths = [override] if isinstance(override, str) else override
        batches = [SETUP / p for p in paths]
    else:
        roots = [p for p in SETUP.iterdir() if p.is_dir()
                 and normalized(p.name) in ALIASES[label]]
        batches = []
        for root in roots:
            batches.extend(p for p in root.iterdir()
                           if p.is_dir() and normalized(p.name).startswith('stage3b'))
            followup = root / 'followup'
            if followup.is_dir():
                if (followup / 'CTLE_Dataset').is_dir():
                    batches.append(followup)
                else:
                    batches.extend(p for p in followup.iterdir() if p.is_dir())
    # Never read CTLE_Work, old Stage 3A batches or old t-sne-data CSVs.
    # Explicit lists must be complete: do not silently skip a missing step.
    files = []
    for batch in batches:
        matches = sorted((batch / 'CTLE_Dataset').rglob('ac_response.npz'))
        if not override and not matches:
            continue
        if len(matches) != 1:
            raise RuntimeError(f'{label}: expected one AC file in {batch}, '
                               f'found {len(matches)}: {matches}')
        files.extend(matches)
    if not files or (not override and len(files) != 1):
        options = '\n'.join(str(p) for p in files) or '(no matching files)'
        raise RuntimeError(f'{label}: ambiguous or missing automatic batch selection.\n'
                           f'{options}\nSet BATCH_OVERRIDE[{label!r}] to the exact batch path(s).')
    if len(set(files)) != len(files):
        raise RuntimeError(f'{label}: duplicate batch paths in BATCH_OVERRIDE')
    return files


def load_features():
    magnitudes, phases, labels = [], [], []
    grid = np.logspace(5, 11, 1201)
    for label in COLORS:
        paths = find_new_data(label)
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
    # Same sample order for both plots, without subsampling.
    order = np.random.default_rng(42).permutation(len(labels))
    return mag[order], phase[order], labels[order]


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


def main():
    if not SETUP.is_dir():
        raise FileNotFoundError(f'{SETUP} not found. Place this script in Inverse-main.')
    mag, phase, labels = load_features()
    if len(labels) <= 30:
        raise ValueError('t-SNE perplexity=30 requires more than 30 samples')
    weight = phase_weight(mag, phase)
    joint = np.column_stack((mag, weight * phase))
    print(f'\nTotal samples: {len(labels)} | Phase weight: {weight:.6g}')
    print(f'Magnitude: {mag.shape} | Magnitude + phase: {joint.shape}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    draw(mag, labels, 'Stage 3B: t-SNE of magnitude responses', 'magnitude_tsne.png')
    draw(joint, labels, 'Stage 3B: t-SNE of magnitude + phase responses', 'magnitude_phase_tsne.png')


if __name__ == '__main__':
    main()
