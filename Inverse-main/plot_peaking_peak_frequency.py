"""CTLE Peaking vs Peak Frequency: Stage 3A, 3B, and combined.
Place in Inverse-main and run: python plot_peaking_peak_frequency.py
Dependencies: numpy, matplotlib. No simulation or source-file modification.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
SETUP = ROOT / 'dataset' / 'setup'
OUTPUT = ROOT / 'dataset' / 'peaking_peak_frequency'
COLORS = {'SD-CTLE': 'tab:blue', 'Inductive': 'tab:orange',
          'Add-RC': 'tab:red', 'Multi-path': 'tab:green'}
STAGE3A_BATCHES = {
    'SD-CTLE': ['SD-CTLE/joint500_v03_g6th_4zh'],
    'Inductive': ['Ind/stage3_lhs_v03_isyirp2s'],
    'Add-RC': ['add_rc/lhs500_v03_urc2h5t2'],
    'Multi-path': ['Multi-path/lhs_v03_o2rdd1xd'],
}
STAGE3B_BATCHES = {
    'SD-CTLE': ['SD-CTLE/stage3b_both_v03_tohupl03'],
    'Inductive': ['Ind/stage3b_step1_v03_900xbd0z',
                  'Ind/stage3b_step2_v03_d458xwdq',
                  'Ind/stage3b_step3_v03_1b6gh469'],
    'Add-RC': ['add_rc/stage3b592_v03_3bb9c0ku'],
    'Multi-path': ['Multi-path/followup/lhs_v03_04pspk_w'],
}
TOPOLOGY_DIRS = {'SD-CTLE': '01_SD_CTLE', 'Inductive': '02_CTLE_IND',
                 'Add-RC': '04_CTLE_ADD_RC', 'Multi-path': '03_CTLE_MULTI_PATH'}
GRID = np.logspace(5, 11, 1201)
THRESHOLD_DB = 3.0
SHOW_FIGURES = False  # Set True to display as well as save.


def load_all():
    records = []
    batch_stats = []
    seen = set()
    for stage, batches in [('3A', STAGE3A_BATCHES), ('3B', STAGE3B_BATCHES)]:
        for topology, rels in batches.items():
            for rel in rels:
                dataset = SETUP / rel / 'CTLE_Dataset'
                path = dataset / TOPOLOGY_DIRS[topology] / 'ac_response.npz'
                matches = sorted(dataset.rglob('ac_response.npz'))
                if matches != [path]:
                    raise RuntimeError(f'Expected exactly {path}; found {matches}')
                if path.resolve() in seen:
                    raise RuntimeError(f'Duplicate batch: {path}')
                seen.add(path.resolve())
                fp = dataset / 'frequency.npy'
                if not fp.is_file():
                    fp = path.parent / 'frequency.npy'
                freq = np.load(fp, allow_pickle=False)
                if freq.shape != GRID.shape or not np.allclose(freq, GRID, rtol=1e-6, atol=0):
                    raise ValueError(f'Inconsistent frequency grid: {fp}')
                with np.load(path, allow_pickle=False) as data:
                    re = np.asarray(data['H_real'], dtype=np.float64)
                    im = np.asarray(data['H_imag'], dtype=np.float64)
                    if re.ndim != 2 or re.shape != im.shape or re.shape[1] != freq.size:
                        raise ValueError(f'Invalid shape: {path}: {re.shape}, {im.shape}')
                    ids = data['sample_ids'] if 'sample_ids' in data.files else np.arange(len(re))
                    if ids.ndim != 1 or len(ids) != len(re) or len(np.unique(ids)) != len(ids):
                        raise ValueError(f'Invalid sample_ids: {path}')
                amp = np.hypot(re, im)
                # Match the earlier t-SNE AC validity rule. Never discard low peaking.
                valid = (np.isfinite(re) & np.isfinite(im) & np.isfinite(amp) & (amp > 0)).all(axis=1)
                rows = np.flatnonzero(valid)
                gain = 20.0 * np.log10(amp[valid])
                if len(rows):
                    k = np.argmax(gain, axis=1)  # first point in case of an exact tie
                    peak = gain[np.arange(len(rows)), k]
                    peaking = peak - gain[:, 0]
                    for j, i in enumerate(rows):
                        edge = ('lower' if k[j] == 0 else
                                'upper' if k[j] == len(freq)-1 else 'interior')
                        records.append(dict(stage=stage, topology=topology, batch=rel,
                                            sample_id=str(ids[i]), peaking_db=float(peaking[j]),
                                            peak_frequency_hz=float(freq[k[j]]),
                                            peak_frequency_ghz=float(freq[k[j]] / 1e9),
                                            low_frequency_gain_db=float(gain[j, 0]),
                                            peak_gain_db=float(peak[j]), peak_location=edge,
                                            peaking_ge_3db=bool(peaking[j] >= THRESHOLD_DB)))
                batch_stats.append(dict(stage=stage, topology=topology, batch=rel,
                                        total=len(re), valid_ac=len(rows), invalid_ac=len(re)-len(rows)))
                print(f'{stage} | {topology:12s} | {rel}: total={len(re)}, valid={len(rows)}, invalid={len(re)-len(rows)}')
    if not records:
        raise RuntimeError('No valid AC samples.')
    return records, batch_stats


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0])
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def select(records, stage, topology=None):
    return [r for r in records if (stage == '3AB' or r['stage'] == stage)
            and (topology is None or r['topology'] == topology)]


def summary(records):
    result = []
    for stage in ('3A', '3B', '3AB'):
        for topology in COLORS:
            group = select(records, stage, topology)
            strong = [r for r in group if r['peaking_ge_3db']]
            interior = [r for r in strong if r['peak_location'] == 'interior']
            def q(rows, key, percentile):
                return float(np.percentile([r[key] for r in rows], percentile)) if rows else ''
            result.append(dict(stage=stage, topology=topology, valid_ac=len(group),
                               n_peaking_ge_3db=len(strong),
                               pct_peaking_ge_3db=100*len(strong)/len(group) if group else '',
                               n_lower_edge=sum(r['peak_location']=='lower' for r in group),
                               n_upper_edge=sum(r['peak_location']=='upper' for r in group),
                               n_strong_upper_edge=sum(r['peak_location']=='upper' for r in strong),
                               n_strong_interior=len(interior),
                               peaking_median_db=q(group,'peaking_db',50),
                               peaking_max_db=max((r['peaking_db'] for r in group), default=''),
                               strong_interior_f_min_ghz=q(interior,'peak_frequency_ghz',0),
                               strong_interior_f_p05_ghz=q(interior,'peak_frequency_ghz',5),
                               strong_interior_f_median_ghz=q(interior,'peak_frequency_ghz',50),
                               strong_interior_f_p95_ghz=q(interior,'peak_frequency_ghz',95),
                               strong_interior_f_max_ghz=q(interior,'peak_frequency_ghz',100)))
    return result


def scatter(ax, group, topology, label=True):
    color = COLORS[topology]
    for location, marker in [('interior', 'o'), ('lower', 'v'), ('upper', '^')]:
        subset = [r for r in group if r['peak_location'] == location]
        if not subset:
            continue
        x = [r['peak_frequency_ghz'] for r in subset]
        y = [r['peaking_db'] for r in subset]
        if location == 'interior':
            ax.scatter(x, y, s=17, alpha=.48, color=color, linewidths=0)
        else:
            ax.scatter(x, y, s=26, alpha=.65, marker=marker, facecolors='none', edgecolors=color, linewidths=.8)
    if label:
        return Line2D([], [], linestyle='none', marker='o', color=color,
                      markersize=6, label=f'{topology} (n={len(group)})')


def style_axes(ax, ymax):
    ax.set_xscale('log')
    ax.set_xlim(GRID[0]/1e9/1.25, GRID[-1]/1e9*1.25)
    ax.set_ylim(-max(.2, .025*ymax), ymax)
    ax.axhline(THRESHOLD_DB, color='0.35', linestyle='--', linewidth=1)
    ax.grid(True, which='major', alpha=.22)
    ax.set_axisbelow(True)
    ax.set_xlabel('Peak frequency (GHz)')
    ax.set_ylabel('Peaking (dB)')


def edge_legend():
    return [Line2D([], [], linestyle='none', marker='v', markerfacecolor='none',
                   color='0.35', label='Maximum at 100 kHz'),
            Line2D([], [], linestyle='none', marker='^', markerfacecolor='none',
                   color='0.35', label='Maximum at 100 GHz'),
            Line2D([], [], linestyle='--', color='0.35', label='3 dB threshold')]


def save(fig, name):
    path = OUTPUT / name
    fig.savefig(path, dpi=350, bbox_inches='tight')
    print(f'Saved: {path}')
    if not SHOW_FIGURES:
        plt.close(fig)


def plot_overlay(records, stage, title, ymax):
    fig, ax = plt.subplots(figsize=(11, 6.8), layout='constrained')
    handles = [scatter(ax, select(records, stage, topology), topology) for topology in COLORS]
    style_axes(ax, ymax)
    ax.set_title(f'{title}: Peaking vs Peak Frequency')
    ax.legend(handles=handles + edge_legend(), loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
    save(fig, f'stage{stage.lower()}_joint_distribution.png')


def plot_panels(records, ymax):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True, layout='constrained')
    for ax, topology in zip(axes.flat, COLORS):
        group = select(records, '3AB', topology)
        scatter(ax, group, topology, label=False)
        style_axes(ax, ymax)
        strong = sum(r['peaking_ge_3db'] for r in group)
        ax.set_title(f'{topology}: n={len(group)}, >=3 dB: {strong}')
    fig.suptitle('Stage 3A + 3B: topology-specific joint distributions')
    axes.flat[0].legend(handles=edge_legend(), loc='upper left', fontsize=8, frameon=False)
    save(fig, 'stage3ab_by_topology.png')


def main():
    if not SETUP.is_dir():
        raise FileNotFoundError(f'{SETUP} not found; place script in Inverse-main.')
    records, batch_stats = load_all()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / 'sample_metrics.csv', records)
    write_csv(OUTPUT / 'batch_counts.csv', batch_stats)
    stats = summary(records)
    write_csv(OUTPUT / 'topology_summary.csv', stats)
    # Common axes ensure direct comparison; no clipping and no subsampling.
    ymax = max(3.0, max(r['peaking_db'] for r in records)) * 1.08 + .1
    for stage, title in [('3A', 'Stage 3A'), ('3B', 'Stage 3B'), ('3AB', 'Stage 3A + 3B')]:
        plot_overlay(records, stage, title, ymax)
    plot_panels(records, ymax)
    print('\nStage | Topology | Valid AC | Peaking >=3dB | Strong interior peak')
    for r in stats:
        print(f"{r['stage']:4s} | {r['topology']:12s} | {r['valid_ac']:5d} | {r['n_peaking_ge_3db']:5d} | {r['n_strong_interior']:5d}")
    print(f'\nOutput directory: {OUTPUT}')
    if SHOW_FIGURES:
        plt.show()


if __name__ == '__main__':
    main()
