"""Paired validation-only GNN budget diagnostic on the frozen 4k/topology subset."""
from pathlib import Path
import argparse, copy, json, platform, sys, traceback, hashlib
from datetime import datetime, timezone
from uuid import uuid4
import numpy as np
import pandas as pd
import torch, yaml
import torch_geometric

DEMO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(DEMO))
from train.baseline import execute, settings
from train.inputs import read_data, curve_inputs
from prepare_dataset import ROOT, old

def env():
    return dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,
      cuda_available=torch.cuda.is_available(),cuda_runtime=torch.version.cuda,devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
      pyg=torch_geometric.__version__,device='cuda' if torch.cuda.is_available() else 'unavailable')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);ap.add_argument('--run-id')
    a=ap.parse_args();base_cfg=DEMO/'configs/gnn_01.yaml';e=env();rid=a.run_id or datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ_')+uuid4().hex[:8]
    parent=DEMO/'results/gnn/GNN-01/diagnostics/step3d'/rid
    if parent.exists():raise FileExistsError(parent)
    parent.mkdir(parents=True)
    (parent/'environment.json').write_text(json.dumps(e,indent=2),encoding='utf8')
    if not e['cuda_available']:
        (parent/'status.json').write_text(json.dumps(dict(status='NOT_RUN_CUDA_UNAVAILABLE',environment=e),indent=2),encoding='utf8');return
    cfg0=settings(base_cfg,'gnn')
    # Frozen data/UID preflight using the same production loader and curve subset logic.
    root,sets,scalers,meta,rows=read_data('gnn',cfg0,base_cfg)
    expected,expected_scalers,expected_rows=curve_inputs('gnn',cfg0,root,sets,rows,size=4000,seed=42)
    train_uid=expected_rows['train'].uid.tolist();val_uid=expected_rows['val'].uid.tolist()
    if len(train_uid)!=16000 or len(set(train_uid))!=16000 or len(val_uid)!=2000 or set(train_uid)&set(val_uid):raise ValueError('UID preflight failed')
    (parent/'paired_config.yaml').write_text(yaml.safe_dump(dict(baseline=cfg0,extended=dict(epochs=2000,early_stopping=28,scheduler=dict(mode='min',factor=.5,patience=6,min_lr=1e-6)),seeds=a.seeds,subset_seed=42,size_per_topology=4000,device='cuda'),sort_keys=False),encoding='utf8')
    pd.DataFrame({'uid':train_uid,'split':'train'}).to_csv(parent/'training_uids.csv',index=False)
    pd.DataFrame({'uid':val_uid,'split':'validation'}).to_csv(parent/'validation_uids.csv',index=False)
    (parent/'preflight.json').write_text(json.dumps(dict(status='PASS',data_signature=meta['signature'],train_count=len(train_uid),val_count=len(val_uid),topology_counts=expected_rows['train'].topology.value_counts().to_dict(),scaler_fit_count=[int(s.n_samples_seen_) for s in expected_scalers],subset_seed=42,development_test_loaded_for_decisions=False),indent=2),encoding='utf8')
    (parent/'baseline').mkdir();(parent/'extended').mkdir()
    completed=[]
    for seed in a.seeds:
      for variant in ['baseline','extended']:
        cfg=copy.deepcopy(cfg0);cfg['training']['seed']=seed;cfg['training']['device']='cuda'
        if variant=='extended':cfg['training'].update(epochs=2000,early_stopping=28,scheduler=dict(mode='min',factor=.5,patience=6,min_lr=1e-6))
        try:
          run,res=execute('gnn',cfg,base_cfg,curve={'size':4000,'seed':42},parent=parent/variant)
          h=pd.read_csv(run/'training_history.csv');state=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
          pred=pd.read_csv(run/'validation/predictions.csv')
          with np.load(run/'validation/responses.npz') as z:
            pi=np.flatnonzero(pred.topology.to_numpy()=='CTLE-Path');hz=z['frequency_hz'];delta=z['predicted_db'][pi]-z['true_db'][pi];low=(hz>=1e5)&(hz<=1e8);core=(hz>=1e10)&(hz<=4e10);mid=(hz>=5e9)&(hz<=6e10)
            path_bands=dict(low_100k_100m_rmse_db=float(np.sqrt(np.mean(delta[:,low]**2))),five_60ghz_rmse_db=float(np.sqrt(np.mean(delta[:,mid]**2))),ten_40ghz_rmse_db=float(np.sqrt(np.mean(delta[:,core]**2))))
          record=dict(seed=seed,variant=variant,run=str(run.relative_to(ROOT)),best_epoch=res['best_epoch'],completed_epochs=len(h),updates=int(state['optimizer']['state'][next(iter(state['optimizer']['state']))]['step']),val=res['val'],path_bands=path_bands,lr_final=float(h.lr.iloc[-1]),lr_changes=int((h.lr.diff()<0).sum()),training_uid_sha=hashlib.sha256('\n'.join(train_uid).encode()).hexdigest(),validation_uid_sha=hashlib.sha256('\n'.join(val_uid).encode()).hexdigest(),status='COMPLETE')
          completed.append(record);(parent/'run_records.jsonl').open('a',encoding='utf8').write(json.dumps(record,allow_nan=False)+'\n')
        except Exception as ex:
          failure=dict(seed=seed,variant=variant,error=repr(ex),traceback=traceback.format_exc(),status='FAILED')
          (parent/'failures.jsonl').open('a',encoding='utf8').write(json.dumps(failure)+'\n');print(failure,flush=True)
    if completed:
      pd.DataFrame(completed).to_json(parent/'run_records.json',orient='records',indent=2)
      summaries=[]
      for rec in completed:
        p=ROOT/rec['run']/'validation/predictions.csv';d=pd.read_csv(p)
        hz=np.load(ROOT/rec['run']/'validation/responses.npz')['frequency_hz']
        for topo in ['ALL','SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']:
          q=d if topo=='ALL' else d[d.topology==topo];ix=q.prediction_row.to_numpy()
          with np.load(ROOT/rec['run']/'validation/responses.npz') as z:delta=z['predicted_db'][ix]-z['true_db'][ix]
          for band,lo,hi in [('all',0,np.inf),('10-40GHz',10e9,40e9),('path_100k-100m',1e5,1e8),('5-60GHz',5e9,60e9)]:
            if band=='path_100k-100m' and topo!='CTLE-Path':continue
            mask=(hz>=lo)&(hz<=hi);x=delta[:,mask];sr=np.sqrt(np.mean(x*x,axis=1));summaries.append(dict(seed=rec['seed'],variant=rec['variant'],topology=topo,band=band,n=len(q),points=int(mask.sum()),rmse_db=float(np.sqrt(np.mean(x*x))),mae_db=float(np.abs(x).mean()),p95_sample_rmse_db=float(np.quantile(sr,.95))))
      out=pd.DataFrame(summaries);out.to_csv(parent/'metrics_by_topology_band.csv',index=False)
      piv=out.pivot_table(index=['seed','topology','band'],columns='variant',values=['rmse_db','mae_db','p95_sample_rmse_db']).reset_index();piv.columns=['_'.join(str(y) for y in x if y) for x in piv.columns];piv['extended_minus_baseline_rmse_db']=piv.rmse_db_extended-piv.rmse_db_baseline;piv.to_csv(parent/'paired_differences.csv',index=False)
      (parent/'status.json').write_text(json.dumps(dict(status='COMPLETE' if len(completed)==2*len(a.seeds) else 'PARTIAL',environment=e,completed=len(completed),requested=2*len(a.seeds),development_test_used=False),indent=2),encoding='utf8')
    print(parent,flush=True)
if __name__=='__main__':main()
