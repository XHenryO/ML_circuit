"""Recompute validation metrics from saved responses; never evaluate the test split."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

DEMO = Path(__file__).resolve().parents[2]
TOPOLOGIES = ['ALL', 'SD-CTLE', 'CTLE-IND', 'CTLE-RC', 'CTLE-Path']
BANDS = [('all', 0, np.inf), ('10-40GHz', 1e10, 4e10),
         ('5-60GHz', 5e9, 6e10), ('path_100k-100m', 1e5, 1e8)]


def digest(values):
    return hashlib.sha256('\n'.join(values).encode('utf8')).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, nargs='+', required=True, help='diagnostic parent directories')
    ap.add_argument('--output', type=Path, required=True, help='new directory; must not exist')
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    records, metrics = [], []
    ref_train = ref_val = None
    for parent in args.runs:
        train = pd.read_csv(parent / 'training_uids.csv').uid.tolist()
        val = pd.read_csv(parent / 'validation_uids.csv').uid.tolist()
        if ref_train is None:
            ref_train, ref_val = train, val
        if train != ref_train or val != ref_val or set(train) & set(val):
            raise ValueError(f'UID mismatch: {parent}')
        raw = [json.loads(line) for line in (parent / 'run_records.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
        for rec in raw:
            if rec['status'] != 'COMPLETE':
                raise ValueError(f'Incomplete run: {rec}')
            run = DEMO / rec['run']
            samples = pd.read_csv(run / 'samples.csv', usecols=['split', 'uid', 'run_position'])
            for split, expected in [('train', train), ('val', val)]:
                actual = samples[samples.split.eq(split)].sort_values('run_position').uid.tolist()
                if actual != expected:
                    raise ValueError(f'{split} UID mismatch: {run}')
            pred = pd.read_csv(run / 'validation/predictions.csv', usecols=['uid', 'topology', 'prediction_row'])
            if pred.uid.tolist() != val:
                raise ValueError(f'Validation prediction order mismatch: {run}')
            with np.load(run / 'validation/responses.npz') as z:
                hz = z['frequency_hz']
                delta = z['predicted_db'] - z['true_db']
            if not np.isfinite(delta).all():
                raise ValueError(f'Nonfinite response: {run}')
            for topo in TOPOLOGIES:
                q = pred if topo == 'ALL' else pred[pred.topology.eq(topo)]
                ix = q.prediction_row.to_numpy(dtype=int)
                for band, lo, hi in BANDS:
                    if band == 'path_100k-100m' and topo != 'CTLE-Path':
                        continue
                    mask = (hz >= lo) & (hz <= hi)
                    x = delta[ix][:, mask]
                    if not x.size:
                        raise ValueError(f'Empty group: {run} {topo} {band}')
                    sample_rmse = np.sqrt(np.mean(x*x, axis=1))
                    metrics.append(dict(seed=rec['seed'], variant=rec['variant'], topology=topo,
                                        band=band, n=len(q), points=int(mask.sum()),
                                        rmse_db=float(np.sqrt(np.mean(x*x))),
                                        mae_db=float(np.abs(x).mean()),
                                        p95_sample_rmse_db=float(np.quantile(sample_rmse, .95))))
            history = pd.read_csv(run / 'training_history.csv')
            best = history[history.epoch.eq(rec['best_epoch'])].iloc[0]
            last = history.iloc[-1]
            records.append(dict(seed=rec['seed'], variant=rec['variant'], run=rec['run'],
                                best_epoch=rec['best_epoch'], completed_epochs=len(history),
                                optimizer_updates=rec['updates'], best_val_loss=float(best.val_loss),
                                first_train_loss=float(history.iloc[0].train_loss),
                                first_val_loss=float(history.iloc[0].val_loss),
                                last_val_loss=float(last.val_loss), last_lr=float(last.lr),
                                lr_changes=int((history.lr.diff() < 0).sum()),
                                train_uid_sha256=digest(train), validation_uid_sha256=digest(val),
                                device=json.loads((run / 'runtime.json').read_text(encoding='utf8'))['device']))
    runs = pd.DataFrame(records).sort_values(['seed', 'variant'])
    if runs.duplicated(['seed', 'variant']).any() or len(runs) != 6 or set(runs.seed) != {42, 43, 44}:
        raise ValueError('Expected exactly the six runs for seeds 42, 43, 44')
    m = pd.DataFrame(metrics).sort_values(['seed', 'topology', 'band', 'variant'])
    fields = ['rmse_db', 'mae_db', 'p95_sample_rmse_db']
    pairs = m.pivot(index=['seed', 'topology', 'band'], columns='variant', values=fields)
    diffs = pd.DataFrame({f'{f}_extended_minus_baseline': pairs[(f, 'extended')] - pairs[(f, 'baseline')] for f in fields}).reset_index()
    agg = diffs.groupby(['topology', 'band']).agg({c: ['mean', 'std'] for c in diffs.columns[3:]})
    agg.columns = ['_'.join(c) for c in agg.columns]
    args.output.mkdir(parents=True, exist_ok=False)
    for name, frame in [('runs', runs), ('metrics', m), ('paired_differences', diffs), ('paired_summary', agg.reset_index())]:
        frame.to_csv(args.output / f'{name}.csv', index=False)
    (args.output / 'status.json').write_text(json.dumps(dict(status='COMPLETE', runs=len(runs),
        development_test_evaluated=False, train_uid_sha256=digest(ref_train),
        validation_uid_sha256=digest(ref_val), source_directories=[str(p) for p in args.runs],
        metric_definition='RMSE and MAE over all selected sample-frequency cells; P95 of per-sample RMSE',
        source_warning='Use merged metrics and UID hashes. The original seed 42 driver recorded an incorrect path_low_100k_100m_rmse and training_uid_sha; these source fields are not used.'), indent=2), encoding='utf8')
    print(args.output)


if __name__ == '__main__':
    main()
