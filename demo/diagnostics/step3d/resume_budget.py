"""Resume an interrupted Step 3D run into a new diagnostic directory."""
import argparse
import json
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import torch
import yaml

DEMO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEMO))
from train.baseline import execute
from prepare_dataset import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='interrupted run last.pt')
    parser.add_argument('--run-id', help='new diagnostic directory name')
    parser.add_argument('--append-record-to-source', action='store_true', help='append the completed record to the source diagnostic parent for paired aggregation')
    args = parser.parse_args()
    base = (DEMO / 'results/gnn/GNN-01/diagnostics/step3d').resolve()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_relative_to(base) or checkpoint.name != 'last.pt':
        parser.error('checkpoint must be a Step 3D diagnostic last.pt')
    source = checkpoint.parent
    variant = source.parent.name
    if variant not in ('baseline', 'extended') or not (source / 'best.pt').is_file():
        parser.error('checkpoint must have a companion best.pt and baseline/extended parent')
    if not torch.cuda.is_available():
        parser.error('CUDA unavailable; resume requires CUDA')
    source_parent = source.parent.parent
    if args.append_record_to_source and not (source_parent / 'run_records.jsonl').is_file():
        parser.error('source parent has no run_records.jsonl')
    rid = args.run_id or datetime.now(timezone.utc).strftime('resume_%Y%m%dT%H%M%SZ_') + uuid4().hex[:8]
    if Path(rid).name != rid or rid in ('.', '..'):
        parser.error('run-id must be a directory name')
    parent = base / rid
    parent.mkdir(parents=True, exist_ok=False)
    try:
        for name in ('training_uids.csv', 'validation_uids.csv'):
            shutil.copyfile(source.parent.parent / name, parent / name)
        cfg = yaml.safe_load((source / 'config.yaml').read_text(encoding='utf8'))
        cfg_path = DEMO / 'configs/gnn_01.yaml'
        (parent / 'resume_source.json').write_text(json.dumps({'checkpoint': str(checkpoint.relative_to(ROOT))}, indent=2), encoding='utf8')
        run, result = execute('gnn', cfg, cfg_path, resume=checkpoint, parent=parent / variant)
        state = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
        record = dict(seed=cfg['training']['seed'], variant=variant, run=str(run.relative_to(ROOT)),
                      best_epoch=result['best_epoch'], completed_epochs=len(pd.read_csv(run / 'training_history.csv')),
                      updates=int(state['optimizer']['state'][next(iter(state['optimizer']['state']))]['step']), status='COMPLETE')
        (parent / 'run_records.jsonl').write_text(json.dumps(record) + '\n', encoding='utf8')
        if args.append_record_to_source:
            existing = [json.loads(line) for line in (source_parent / 'run_records.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
            if any(r['seed'] == record['seed'] and r['variant'] == variant for r in existing):
                raise ValueError('Source already contains this seed and variant')
            with (source_parent / 'run_records.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(record) + '\n')
        print(parent)
    except Exception:
        (parent / 'failures.jsonl').write_text(json.dumps({'traceback': traceback.format_exc()}) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()
