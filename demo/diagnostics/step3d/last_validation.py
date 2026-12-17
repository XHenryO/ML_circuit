"""Evaluate final Step 3D checkpoints on Validation only, after training."""
import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.loader import DataLoader

DEMO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEMO))
from train.baseline import make_model, provenance
from train.epochs import run_epoch
from train.inputs import read_data, curve_inputs
from prepare_dataset import ROOT
from utils.data_utils import scale
from evaluation.metrics import magnitude
from summarize_pairs import BANDS, TOPOLOGIES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='Step 3D run parents')
    p.add_argument('--output', type=Path, required=True, help='new diagnostic output directory')
    a = p.parse_args()
    base = (DEMO / 'results/gnn/GNN-01/diagnostics/step3d').resolve()
    out = a.output.resolve()
    if not out.is_relative_to(base) or out.exists():
        p.error('output must be a new directory under Step 3D diagnostics')
    if not torch.cuda.is_available():
        p.error('CUDA unavailable; no evaluation performed')
    out.mkdir(parents=True, exist_ok=False)
    try:
        records = []
        for parent in a.runs:
            for line in (parent / 'run_records.jsonl').read_text(encoding='utf8').splitlines():
                if line.strip():
                    records.append(json.loads(line))
        if len(records) != 6 or len({(r['seed'], r['variant']) for r in records}) != 6:
            raise ValueError('Expected six distinct completed runs')
        first = DEMO / records[0]['run']
        cfg = yaml.safe_load((first / 'config.yaml').read_text(encoding='utf8'))
        root, sets, scalers, meta, rows = read_data('gnn', cfg, DEMO / 'configs/gnn_01.yaml')
        curve = dict(size=4000, seed=42)
        sets, scalers, rows = curve_inputs('gnn', cfg, root, sets, rows, **curve)
        loader = DataLoader(sets['val'], batch_size=cfg['training']['batch_size'], shuffle=False)
        device = torch.device('cuda')
        metrics, audit = [], []
        for rec in records:
            run = DEMO / rec['run']
            if not run.resolve().is_relative_to(base) or rec['status'] != 'COMPLETE':
                raise ValueError(f'Invalid source: {run}')
            cfg = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf8'))
            state = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
            if state['identity'] != provenance('gnn', cfg, meta, root, rows, scalers, curve):
                raise ValueError(f'Identity mismatch: {run}')
            model = make_model('gnn', root, cfg, device)
            model.load_state_dict(state['state_dict'], strict=True)
            score, pred, _, uids = run_epoch('gnn', model, loader, device, collect=True)
            if uids != rows['val'].uid.tolist():
                raise ValueError('Validation UID order mismatch')
            with np.load(run / 'validation/responses.npz') as z:
                hz, true = z['frequency_hz'], z['true_db']
            physical = scale(pred.numpy(), scalers, inverse=True)
            delta = magnitude(physical, cfg['gnn']['mode'], len(hz)) - true
            if not np.isfinite(delta).all():
                raise ValueError('Nonfinite validation response')
            for topo in TOPOLOGIES:
                ix = np.ones(len(uids), dtype=bool) if topo == 'ALL' else rows['val'].topology.eq(topo).to_numpy()
                for band, lo, hi in BANDS:
                    if band == 'path_100k-100m' and topo != 'CTLE-Path':
                        continue
                    mask = (hz >= lo) & (hz <= hi)
                    x = delta[ix][:, mask]
                    sample_rmse = np.sqrt(np.mean(x*x, axis=1))
                    metrics.append(dict(seed=rec['seed'], variant=rec['variant'], epoch=state['epoch'],
                        topology=topo, band=band, n=len(x), points=int(mask.sum()),
                        rmse_db=float(np.sqrt(np.mean(x*x))), mae_db=float(np.abs(x).mean()),
                        p95_sample_rmse_db=float(np.quantile(sample_rmse, .95))))
            audit.append(dict(run=rec['run'], epoch=state['epoch'], validation_loss=score['loss'],
                              checkpoint=str((run / 'last.pt').relative_to(ROOT))))
            del model, state, pred
        pd.DataFrame(metrics).to_csv(out / 'metrics.csv', index=False)
        (out / 'status.json').write_text(json.dumps(dict(status='COMPLETE', device='cuda',
            development_test_evaluated=False, runs=audit), indent=2), encoding='utf8')
        print(out)
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf8')
        raise


if __name__ == '__main__':
    main()
