"""Step 3C: read saved experiments only; no model construction, training or inference.

Run from any directory with demo/.venv/Scripts/python.exe -B -X utf8 this_file.
Outputs only reports/step3c_learning_curve_analysis. CSVs ending _runs retain
independent run rows; other curve CSVs contain mean/std(ddof=1)/min/max/count.
GNN aggregate 'all_recorded' is descriptive across two CPU software environments.
"""
from pathlib import Path
import hashlib
import json
import math
from itertools import product
import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from scipy.spatial.distance import cdist

DEMO = Path(__file__).resolve().parents[1]
ROOT = DEMO.parent
OUT = DEMO / 'reports/step3c_learning_curve_analysis'
OUT.mkdir(parents=True, exist_ok=True)
TOP = ['SD-CTLE', 'CTLE-IND', 'CTLE-RC', 'CTLE-Path']
SIZES = [500, 1000, 2000, 3000, 4000]
BANDS = {'all': (0, np.inf), '1-60': (1, 60), '5-60': (5, 60),
         '10-40': (10, 40), '20-35': (20, 35), '35-60': (35, 60),
         '0.0001-0.1': (.0001, .1), '0.1-1': (.1, 1), '1-5': (1, 5),
         '5-10': (5, 10), '10-20': (10, 20), '20-40': (20, 40),
         '40-60': (40, 60), '60-100': (60, 100)}
USED = {}
TABLES = {}

def track(p):
    p = Path(p); s = p.stat(); USED[str(p)] = (s.st_size, s.st_mtime_ns)
    return p

def jr(p): return json.loads(track(p).read_text(encoding='utf-8-sig'))
def yr(p): return yaml.safe_load(track(p).read_text(encoding='utf-8-sig'))
def cr(p): return pd.read_csv(track(p))
def sha(p): return hashlib.sha256(track(p).read_bytes()).hexdigest()
def fp(v): return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
def save(name, rows):
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')
    TABLES[name] = d
    return d

def aggregate(name, d, keys):
    nums = [c for c in d.select_dtypes(include=np.number) if c not in keys + ['seed', 'subset_seed']]
    a = d.groupby(keys, dropna=False)[nums].agg(['mean', 'std', 'min', 'max', 'count'])
    a.columns = ['_'.join(c) for c in a.columns]
    return save(name, a.reset_index())

def reg(delta, truth=None):
    sample = np.sqrt(np.mean(delta ** 2, axis=1))
    result = dict(n=len(delta), rmse_db=float(np.sqrt(np.mean(delta ** 2))),
                  mae_db=float(np.abs(delta).mean()), max_abs_db=float(np.abs(delta).max()),
                  mean_sample_rmse_db=float(sample.mean()),
                  **{f'p{q}_db': float(np.percentile(sample, q)) for q in [50,90,95,99]},
                  **{f'frac_le_{v}': float(np.mean(sample <= v)) for v in [.1,.25,.5,1,2]})
    if truth is not None:
        den = ((truth - truth.mean(0)) ** 2).sum(0)
        r2 = np.where(den > 0, 1 - (delta ** 2).sum(0) / np.maximum(den, 1e-300), np.nan)
        result['mean_frequency_r2'] = float(np.nanmean(r2))
    return result

def classification(p):
    y = p.true_topology.to_numpy(); pred = p.predicted_topology.to_numpy()
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=TOP, average=None, zero_division=0)
    ranks = p[[f'rank_{i}' for i in range(1,5)]].to_numpy()
    return dict(n=len(p), accuracy=float(np.mean(y == pred)),
                top2=float((ranks[:,:2] == y[:,None]).any(1).mean()),
                top3=float((ranks[:,:3] == y[:,None]).any(1).mean()),
                macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
                macro_f1=float(f1.mean()), weighted_f1=float(np.average(f1,weights=support))), (precision,recall,f1,support)

def circuit(hz, a):
    ix = a.argmax(1); peak = a[np.arange(len(a)),ix]
    loc = np.where(ix == 0, 'lower_boundary', np.where(ix == len(hz)-1,'upper_boundary','interior'))
    lo = np.full(len(a),np.nan); hi=lo.copy(); log=np.log10(hz)
    for i,(row,j,target) in enumerate(zip(a,ix,peak-3)):
        left=np.flatnonzero(row[:j]<=target); right=np.flatnonzero(row[j+1:]<=target)
        if len(left):
            k=left[-1]; lo[i]=10**(log[k]+(target-row[k])/(row[k+1]-row[k])*(log[k+1]-log[k]))
        if len(right):
            k=j+1+right[0]; hi[i]=10**(log[k-1]+(target-row[k-1])/(row[k]-row[k-1])*(log[k]-log[k-1]))
    return pd.DataFrame(dict(lf_gain_db=a[:,0],peak_gain_db=peak,peaking_db=peak-a[:,0],
        peak_frequency_ghz=hz[ix]/1e9,post_3db_ghz=hi/1e9,lower_3db_ghz=lo/1e9,
        bandwidth_3db_ghz=(hi-lo)/1e9,post_3db_width_ghz=(hi-hz[ix])/1e9,peak_location=loc))

def main():
    inventory=[]; parents=[]; objects=[]; missing=[]; checks=[]; sources=[]
    for pp in sorted(DEMO.rglob('plan.yaml')):
        c=yr(pp)
        if not isinstance(c,dict) or 'curve' not in c: continue
        parent=pp.parent; kind=c['experiment'].split('-')[0].lower(); plan=c['curve']
        jobs=list(product(plan['subset_seeds'],plan['training_seeds'],plan['per_topology']))
        success=0; found=set(); files={f: (parent/f).exists() for f in ['learning_curve.csv','curve_summary.csv','topology_curve.csv','coverage_curve.csv','confusion_curve.csv','band_curve.csv','group_curve.csv','circuit_curve.csv','marginal_gain.csv','failures.jsonl']}
        for r in sorted(parent.glob('run_*')):
            complete=all((r/f).exists() for f in ['summary.json','identity.json','config.yaml','training_history.csv','samples.csv','scaler.pkl','best.pt','last.pt','validation/metrics.json','validation/predictions.csv'])
            if kind=='gnn': complete &= (r/'validation/responses.npz').exists()
            ob=dict(path=r,kind=kind,parent=parent,complete=complete)
            row=dict(model=kind,parent=str(parent.relative_to(ROOT)),run=r.name,status='complete' if complete else 'failed_or_incomplete',selected=False)
            if (r/'identity.json').exists():
                i=jr(r/'identity.json'); cfg=yr(r/'config.yaml'); env=jr(r/'runtime.json')
                ob.update(identity=i,config=cfg,runtime=env)
                row.update(size=i['curve']['size'],subset_seed=i['curve']['seed'],seed=cfg['training']['seed'],device=env['device'],torch=env['packages']['torch'],numpy=env['packages']['numpy'],epochs=cfg['training']['epochs'])
                found.add((row['subset_seed'],row['seed'],row['size'])) if complete else None
                if complete:
                    s=jr(r/'summary.json');row.update(best_epoch=s['best_epoch'],metric=s['val'].get('rmse_db',s['val'].get('accuracy'))); ob['summary']=s
                    # Runtime-only cohorts are never silently pooled with CPU runs.
                    ob['cohort']='cpu_original' if env['device']=='cpu' and env['packages']['torch']=='2.11.0' else ('cpu_updated' if env['device']=='cpu' else 'cuda_updated')
            row['cohort']=ob.get('cohort','unavailable'); ob['row']=row; objects.append(ob); inventory.append(row); success+=int(complete)
        failures=[json.loads(x) for x in track(parent/'failures.jsonl').read_text().splitlines() if x.strip()] if files['failures.jsonl'] else []
        for job in jobs:
            if job not in found: missing.append(dict(parent=parent.name,model=kind,subset_seed=job[0],seed=job[1],size=job[2],failure=next((x['error'] for x in failures if (x['subset_seed'],x['training_seed'],x['per_topology'])==job),'no completed run')))
        parents.append(dict(model=kind,parent=parent.name,planned=len(jobs),complete=success,failed_records=len(failures),missing=len(jobs)-len(found),**files))
    selected=[]
    # Prefer the most complete multi-seed plan, not the best-performing run.
    for kind in ['mlp','gnn']:
        candidates=[p for p in parents if p['model']==kind and p['complete']==p['planned']]
        chosen=max(candidates,key=lambda p:p['planned'])['parent']
        for o in objects:
            if o['kind']==kind and o['parent'].name==chosen and o['complete']:
                o['row']['selected']=True;o['row']['selection_reason']='most_complete_multi_seed_plan'; selected.append(o)
            elif o['kind']==kind:
                o['row']['selection_reason']='CUDA/software sensitivity only' if o.get('cohort')=='cuda_updated' else ('duplicate CPU combination; not independent replicate' if o['complete'] else 'failed before completion')
    save('experimental_inventory',inventory);save('parent_inventory',parents);save('missing_or_failed',missing)
    splits=cr(DEMO/'dataset/splits.csv'); sample_index=cr(DEMO/'dataset/sample_index.csv')
    full=[]; params=[]; full_hz=None
    for t in TOP:
        with np.load(track(DEMO/'dataset'/t/'ac_response.npz')) as z:
            full.append(z['magnitude_db']); full_hz=z['frequency']
            assert np.array_equal(z['sample_ids'],sample_index[sample_index.topology==t].sort_values('global_row').uid)
        params.append(cr(DEMO/'dataset'/t/'dataset.csv'))
    raw=np.concatenate(full);param=pd.concat(params,ignore_index=True).set_index('global_row',drop=False)
    indices=np.array(selected[0]['identity']['data']['indices']);physical=raw[:,indices]
    del full
    histories=[]; overall={'mlp':[],'gnn':[]}; topo={'mlp':[],'gnn':[]}; bands=[]; conf=[]; groups=[]; op=[]; circuits=[]; grid=[]; states=[]; runtime_rows=[]; frequency=[]
    saved_predictions={}; saved_arrays={}; trainsets={}; best_shape={}; selection_sources={}
    for o in selected:
        r=o['path'];i=o['identity'];cfg=o['config'];tr=cfg['training'];s=o['summary'];kind=o['kind'];row=o['row']
        key=dict(model=kind,size=row['size'],seed=row['seed'],subset_seed=row['subset_seed'],cohort=o['cohort'],run=r.name)
        rows=cr(r/'samples.csv');p=cr(r/'validation/predictions.csv');h=cr(r/'training_history.csv');sc=joblib.load(track(r/'scaler.pkl'))
        parts={sp:rows[rows.split==sp].sort_values('run_position') for sp in ['train','val','test']}
        train=parts['train'];val=parts['val'];sets={sp:set(d.uid) for sp,d in parts.items()};trainsets[(kind,row['size'],row['seed'])]=sets['train']
        mean=np.array([x.mean_[0] for x in sc]);var=np.array([x.var_[0] for x in sc]);scale=np.array([x.scale_[0] for x in sc]);values=physical[train.global_row.to_numpy()]
        best=torch.load(track(r/'best.pt'),map_location='cpu',weights_only=False);last=torch.load(track(r/'last.pt'),map_location='cpu',weights_only=False)
        steps=[float(v['step']) for v in last['optimizer']['state'].values() if 'step' in v]
        shape=fp({k:list(v.shape) for k,v in best['state_dict'].items()});best_shape.setdefault(kind,shape)
        cp_best=int(h.loc[h.val_loss.idxmin(),'epoch']);he=h.set_index('epoch').loc[cp_best];n_batch=math.ceil(len(train)/tr['batch_size'])
        check=dict(**key,train_n=len(train),validation_n=len(p),test_n=len(parts['test']),
            topology_counts_ok=all((train.topology==t).sum()==row['size'] for t in TOP),
            validation_fixed_order=p.uid.tolist()==splits[splits.split=='val'].sort_values('position').uid.tolist(),
            val_samples_match=p.uid.tolist()==val.uid.tolist(),
            no_split_overlap=not any(sets[a]&sets[b] for a,b in [('train','val'),('train','test'),('val','test')]),
            train_within_official=sets['train']<=set(splits[splits.split=='train'].uid),
            test_fixed=sets['test']==set(splits[splits.split=='test'].uid),
            scaler_fit_n_ok=all(x.n_samples_seen_==len(train) for x in sc),
            scaler_mean_max_diff=float(np.max(abs(mean-values.mean(0)))),scaler_var_max_diff=float(np.max(abs(var-values.var(0)))),
            scaler_train_only=np.allclose(mean,values.mean(0),rtol=1e-11,atol=1e-10) and np.allclose(var,values.var(0),rtol=1e-11,atol=1e-10),
            epoch_sequence_ok=h.epoch.tolist()==list(range(1,len(h)+1)),no_resume_parent=not (r/'parent.json').exists(),
            checkpoint_best_ok=cp_best==s['best_epoch']==best['epoch']==best['best_epoch'],
            checkpoint_identity_ok=best['identity']==i and last['identity']==i,
            checkpoint_companions_ok=best['scaler_file_sha']==sha(r/'scaler.pkl') and best['samples_file_sha']==sha(r/'samples.csv'),
            last_history_ok=len(last['history'])==len(h) and np.allclose(pd.DataFrame(last['history']).val_loss,h.val_loss),
            architecture_shapes_ok=shape==best_shape[kind],model_source_sha=i['sources'][f'models/{"mlp_classifier" if kind=="mlp" else "circuit_gnn"}.py'],
            split_sha_current=i['splits_csv']==sha(DEMO/'dataset/splits.csv'),
            updates_recorded_min=min(steps),updates_recorded_max=max(steps),updates_inferred=n_batch*len(h),
            updates_agree=all(v==n_batch*len(h) for v in steps),
            best_loss_matches=abs(best['best_loss']-float(h.val_loss.min()))<1e-10)
        checks.append(check)
        histories.append(dict(**key,epochs=len(h),best_epoch=cp_best,lr_last_used=h.lr.iloc[-1],lr_after_last=last['optimizer']['param_groups'][0]['lr'],lr_reductions=int((h.lr.diff()<0).sum()),
             early_stopping=len(h)<tr['epochs'],updates=n_batch*len(h),updates_source='checkpoint Adam step verified against ceil(N/batch)*epochs',best_updates=n_batch*cp_best,
             train_loss_best_online=he.train_loss,val_loss_best=he.val_loss,train_loss_last_online=h.train_loss.iloc[-1],val_loss_last=h.val_loss.iloc[-1],
             train_accuracy_best_online=he.get('train_accuracy',np.nan),train_accuracy_last_online=h.iloc[-1].get('train_accuracy',np.nan),
             val_loss_change_last20=float(h.val_loss.tail(20).mean()-h.val_loss.iloc[-40:-20].mean()) if len(h)>=40 else np.nan,
             best_in_last_10pct=cp_best>=.9*len(h),time_seconds=np.nan,time_status='not logged; file timestamps are not training duration'))
        selection_sources[kind]=i['sources']
        for src, digest in i['sources'].items():sources.append(dict(**key,file=src,recorded_sha=digest,current_sha=sha(DEMO/src),matches_current=digest==sha(DEMO/src)))
        if kind=='mlp':
            m,stats=classification(p);m.update(train_loss_best_online=he.train_loss,train_accuracy_best_online=he.train_accuracy,val_loss=he.val_loss)
            # Saved probabilities permit an independent CE check with the original batch weighting.
            probs=p[[f'p_{t}' for t in TOP]].to_numpy(); losses=-np.log(np.maximum(probs[np.arange(len(p)),p.label],1e-300))
            check['saved_loss_max_diff']=abs(np.mean([x.mean() for x in np.array_split(losses,np.arange(tr['batch_size'],len(p),tr['batch_size']))])-s['val']['loss'])
            check['metric_max_diff']=max(abs(m[k]-s['val'][{'top2':'top_2','top3':'top_3'}.get(k,k)]) for k in ['accuracy','top2','top3','macro_f1','macro_precision','macro_recall','weighted_f1'])
            cm=confusion_matrix(p.true_topology,p.predicted_topology,labels=TOP);err=len(p)-np.trace(cm)
            for a in range(4):
                part=p[p.topology==TOP[a]];sub,_=classification(part)
                topo[kind].append(dict(**key,topology=TOP[a],n=len(part),precision=stats[0][a],recall=stats[1][a],f1=stats[2][a],top2=sub['top2'],top3=sub['top3'],errors=int(len(part)-cm[a,a])))
                for b in range(4):conf.append(dict(**key,true=TOP[a],predicted=TOP[b],count=cm[a,b],rate=cm[a,b]/cm[a].sum()))
            m.update(sd_to_rc=cm[0,2],rc_to_sd=cm[2,0],sd_to_rc_rate=cm[0,2]/500,rc_to_sd_rate=cm[2,0]/500,bidirectional_rate=(cm[0,2]+cm[2,0])/1000,confusion_error_share=(cm[0,2]+cm[2,0])/err)
            saved_predictions[(kind,row['size'],row['seed'])]=p
        else:
            with np.load(track(r/'validation/responses.npz')) as z:
                truth=z['true_db'];pred=z['predicted_db'];hz=z['frequency_hz'];delta=pred-truth
                check['array_uid_order_ok']=np.array_equal(z['uid'],p.uid);check['truth_max_diff']=float(np.max(abs(truth-physical[p.global_row])))
                check['frequency_ok']=np.array_equal(hz,full_hz[indices]);check['prediction_finite']=np.isfinite(pred).all()
                check['sample_rmse_max_diff']=float(np.max(abs(np.sqrt((delta**2).mean(1))-p.rmse_db)))
                for typ in ['prediction_interpolated','truth_interpolated']:
                    inter=z[typ+'_db']; g=reg(inter-z['full_true_db'])
                    grid.append(dict(**key,grid=typ,**g))
            m=reg(delta,truth);m.update(train_loss_best_online=he.train_loss,val_loss=he.val_loss,rmse_core_db=reg(delta[:,(hz>=1e10)&(hz<=4e10)])['rmse_db'])
            check['metric_max_diff']=max(abs(m[k]-s['val'][k]) for k in ['rmse_db','mae_db','max_abs_db','mean_sample_rmse_db','mean_frequency_r2'])
            normalized=float(np.mean(((pred-truth)/scale)**2));check['normalized_mse_diff']=abs(normalized-s['val']['normalized_mse'])
            total_sse=(delta**2).sum()
            for t in TOP:
                ix=np.flatnonzero(p.topology==t);stat=reg(delta[ix]);stat['rmse_core_db']=reg(delta[ix][:,(hz>=1e10)&(hz<=4e10)])['rmse_db'];stat['sse_share']=(delta[ix]**2).sum()/total_sse
                topo[kind].append(dict(**key,topology=t,**stat))
            for t in ['ALL']+TOP:
                ix=np.arange(len(p)) if t=='ALL' else np.flatnonzero(p.topology==t)
                for band,(lo,hi) in BANDS.items():
                    mask=(hz>=lo*1e9)&(hz<=hi*1e9);sub=delta[ix][:,mask]
                    bands.append(dict(**key,topology=t,band=band,points=int(mask.sum()),first_hz=float(hz[mask][0]),last_hz=float(hz[mask][-1]),sse_share_of_topology=float((sub**2).sum()/(delta[ix]**2).sum()),**reg(sub)))
                for j in range(len(hz)):
                    frequency.append(dict(**key,topology=t,frequency_hz=hz[j],rmse_db=np.sqrt(np.mean(delta[ix,j]**2)),mae_db=np.mean(abs(delta[ix,j]))))
            ca,cb=circuit(hz,truth),circuit(hz,pred)
            circuit_diff=0.
            for field in ca.select_dtypes('number'):
                e=cb[field]-ca[field];stored=p[field+'_error'];valid=e.notna()&stored.notna()
                circuit_diff=max(circuit_diff,float(np.max(abs(e[valid]-stored[valid]))) if valid.any() else 0.)
                assert e.isna().equals(stored.isna())
            check['circuit_error_max_diff']=circuit_diff
            for gridname, cp in [('direct_200',p),('prediction_interpolated_1201',cr(r/'validation/prediction_interpolated.csv')),('truth_interpolated_1201',cr(r/'validation/truth_interpolated.csv'))]:
                assert cp.uid.tolist()==p.uid.tolist()
                for t in ['ALL']+TOP:
                    ix=np.arange(len(p)) if t=='ALL' else np.flatnonzero(p.topology==t);cc=cp.iloc[ix]
                    for col in cc.filter(regex='_error$'):
                        e=cc[col].dropna().to_numpy()
                        circuits.append(dict(**key,topology=t,grid=gridname,metric=col,n=len(e),bias=float(e.mean()) if len(e) else np.nan,mae=float(abs(e).mean()) if len(e) else np.nan,rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan))
                    if gridname=='direct_200':
                        states.append(dict(**key,topology=t,n=len(cc),true_interior=int((cc.true_peak_location=='interior').sum()),pred_interior=int((cc.pred_peak_location=='interior').sum()),true_lower=int((cc.true_peak_location=='lower_boundary').sum()),true_upper=int((cc.true_peak_location=='upper_boundary').sum()),both_crossed=int(cc.both_crossed.sum()),true_missing_cross=int(cc.true_post_3db_ghz.isna().sum()),pred_missing_cross=int(cc.pred_post_3db_ghz.isna().sum()),peak_tie_review=int(cc.peak_tie_review.sum())))
            saved_predictions[(kind,row['size'],row['seed'])]=p
            if row['seed']==42: saved_arrays[row['size']]=(hz,truth,pred)
        overall[kind].append(dict(**key,**m))
        for (t,g),part in p.groupby(['topology','sampling_group']):
            trainpart=train[(train.topology==t)&(train.sampling_group==g)]
            value=dict(**key,topology=t,sampling_group=g,train_n=len(trainpart),train_fraction=len(trainpart)/row['size'],train_op_pass=float(trainpart.numeric_op_pass.mean()),val_n=len(part),val_op_pass=float(part.numeric_op_pass.mean()),small_validation=len(part)<30)
            if kind=='gnn':value.update(reg(delta[part.index]));value['rmse_core_db']=reg(delta[part.index][:,(hz>=1e10)&(hz<=4e10)])['rmse_db'];value['rmse_5_60_db']=reg(delta[part.index][:,(hz>=5e9)&(hz<=6e10)])['rmse_db']
            else:value.update(classification(part)[0])
            groups.append(value)
        for t in ['ALL']+TOP:
            for status in [True,False]:
                part=p[(p.numeric_op_pass==status)&((p.topology==t) if t!='ALL' else True)]
                value=dict(**key,topology=t,op_pass=status,n=len(part))
                if kind=='gnn':value.update(reg(delta[part.index]));value['rmse_core_db']=reg(delta[part.index][:,(hz>=1e10)&(hz<=4e10)])['rmse_db']
                else:value.update(classification(part)[0])
                op.append(value)
        del best,last
        print('Analyzed',kind,row['size'],row['seed'],flush=True)
    for c in checks:
        k=c['model'];size=c['size'];seed=c['seed'];j=SIZES.index(size)
        c['nested']=j==0 or trainsets[(k,SIZES[j-1],seed)]<=trainsets[(k,size,seed)]
        c['same_subset_across_seeds']=trainsets[(k,size,seed)]==trainsets[(k,size,42)]
        c['mlp_gnn_same_train_uids']=trainsets[('mlp',size,seed)]==trainsets[('gnn',size,seed)]
    save('experimental_validation',checks);save('source_provenance',sources);save('training_convergence',histories)
    for kind in overall:
        d=save(kind+'_learning_curve_runs',overall[kind]);aggregate(kind+'_learning_curve',d,['model','size']);aggregate(kind+'_environment_curve',d,['model','cohort','size'])
        d=save(kind+'_topology_curve_runs',topo[kind]);aggregate(kind+'_topology_curve',d,['model','size','topology'])
    for name,rows,keys in [('gnn_band_curve',bands,['size','topology','band']),('gnn_circuit_curve',circuits,['size','topology','grid','metric']),('sampling_group_analysis',groups,['model','size','topology','sampling_group']),('op_analysis',op,['model','size','topology','op_pass']),('mlp_confusion_analysis',conf,['size','true','predicted'])]:
        d=save(name+'_runs',rows);aggregate(name,d,keys)
    save('gnn_peak_states',states);save('grid_comparison',grid);save('frequency_curve',frequency)
    # Paired changes: same subset seed and training seed, never pair unrelated repeats.
    margins=[]
    for kind in ['mlp','gnn']:
        df=TABLES[kind+'_learning_curve_runs'];tf=TABLES[kind+'_topology_curve_runs']
        for t,d in [('ALL',df)]+[(t,tf[tf.topology==t]) for t in TOP]:
            metrics=['accuracy','top2','macro_f1','bidirectional_rate','sd_to_rc_rate','rc_to_sd_rate'] if kind=='mlp' and t=='ALL' else (['recall','f1','top2'] if kind=='mlp' else ['rmse_db','mae_db','p95_db','rmse_core_db'])
            for seed in sorted(d.seed.unique()):
                dd=d[d.seed==seed].set_index('size')
                for a,b in zip(SIZES[:-1],SIZES[1:]):
                    for metric in metrics:
                        va,vb=dd.loc[a,metric],dd.loc[b,metric];up=kind=='mlp' and 'rate' not in metric;gain=(vb-va) if up else (va-vb)
                        denom=(1-va) if up and metric in ['accuracy','recall','top2'] else va
                        margins.append(dict(model=kind,topology=t,seed=seed,cohort=dd.loc[a,'cohort'],from_size=a,to_size=b,metric=metric,start=va,end=vb,gain=gain,gain_per_1000=gain*1000/(b-a),relative_reduction=gain/denom if denom else np.nan,gain_pp=gain*100 if kind=='mlp' else np.nan))
    d=save('marginal_gain_runs',margins);aggregate('marginal_gain',d,['model','topology','from_size','to_size','metric'])
    # Stability on identical validation UIDs. These are sample descriptors, not new training repeats.
    stability=[];pathrows=[];nearest=[]
    first=saved_predictions[('mlp',500,42)].set_index('uid')
    guesses_by_run={(n,seed):saved_predictions[('mlp',n,seed)].set_index('uid').predicted_topology.to_dict() for n in SIZES for seed in [42,43,44]}
    for uid,entry in first.iterrows():
        guesses=np.array([[guesses_by_run[(n,seed)][uid] for seed in [42,43,44]] for n in SIZES])
        correct=guesses==entry.topology
        stability.append(dict(uid=uid,topology=entry.topology,sampling_group=entry.sampling_group,op_pass=entry.numeric_op_pass,always_wrong_all15=not correct.any(),wrong_all_at_500=not correct[0].any(),correct_all_at_4000=correct[-1].all(),fixed_all_seeds=(not correct[0].any()) and correct[-1].all(),regressed_all_seeds=correct[0].all() and not correct[-1].any(),seed_disagreement_4000=len(set(guesses[-1]))>1,correct_runs=int(correct.sum())))
    save('mlp_sample_stability',stability)
    pathbase=saved_predictions[('gnn',4000,42)].query("topology == 'CTLE-Path'").copy()
    for n in SIZES:
        mat=np.stack([saved_predictions[('gnn',n,seed)].query("topology == 'CTLE-Path'").rmse_db.to_numpy() for seed in [42,43,44]])
        pathbase[f'rmse_mean_{n}']=mat.mean(0);pathbase[f'rmse_max_{n}']=mat.max(0);pathbase[f'rmse_min_{n}']=mat.min(0)
        pathbase[f'rank_{n}']=pd.Series(-mat.mean(0)).rank(method='min').to_numpy()
    pathbase['top25_all_sizes']=(pathbase[[f'rank_{n}' for n in SIZES]]<=25).all(axis=1)
    # Fixed log-SI parameter scales from full official training only; validation never fitted.
    design=jr(DEMO/'dataset/CTLE-Path/design.json')['order'];trainbase=param.loc[splits.query("split == 'train' and topology == 'CTLE-Path'").global_row]
    low=np.log10(trainbase[design]).min().to_numpy();span=np.log10(trainbase[design]).max().to_numpy()-low
    valpar=(np.log10(pathbase[design].to_numpy())-low)/span
    for n in [500,2000,4000]:
        uids=trainsets[('gnn',n,42)];pool=param[(param.uid.isin(uids))&(param.topology=='CTLE-Path')]
        ref=(np.log10(pool[design].to_numpy())-low)/span;dist=cdist(valpar,ref)/np.sqrt(len(design));ix=dist.argmin(1)
        pathbase[f'param_nn_distance_{n}']=dist[np.arange(len(dist)),ix];pathbase[f'param_nn_uid_{n}']=pool.uid.to_numpy()[ix]
    keep=['uid','sample_id','sampling_group','numeric_op_pass',*design,'true_lf_gain_db','true_peak_gain_db','true_peaking_db','true_peak_frequency_ghz','max_abs_hz']+[c for c in pathbase if c.startswith(('rmse_mean_','rmse_max_','rmse_min_','rank_','param_nn_'))]+['top25_all_sizes']
    save('path_sample_analysis',pathbase[keep].sort_values('rmse_mean_4000',ascending=False))
    # Lightweight cross-topology response neighbors use ONLY corresponding train pool.
    valpred=saved_predictions[('mlp',4000,42)];vsel=valpred[valpred.topology.isin(['SD-CTLE','CTLE-RC'])]
    for n in [500,4000]:
        pool=param[param.uid.isin(trainsets[('mlp',n,42)])]
        for t in ['SD-CTLE','CTLE-RC']:
            queries=vsel[vsel.topology==t];ref=pool[pool.topology==('CTLE-RC' if t=='SD-CTLE' else 'SD-CTLE')]
            dist=cdist(physical[queries.global_row],physical[ref.global_row])/np.sqrt(len(indices));ix=dist.argmin(1)
            for j,(_,q) in enumerate(queries.iterrows()):
                target=ref.iloc[ix[j]];nearest.append(dict(size=n,uid=q.uid,topology=t,correct_seed42_4000=q.correct,reference_uid=target.uid,reference_op_pass=target.numeric_op_pass,query_op_pass=q.numeric_op_pass,rmse_db=dist[j,ix[j]],max_abs_db=float(np.max(abs(physical[q.global_row]-physical[target.global_row])))))
    save('train_only_cross_topology_neighbors',nearest)
    baseline=[]
    for kind in ['mlp','gnn']:
        for sf in (DEMO/'results'/kind/(kind.upper()+'-01')).glob('run_*/summary.json'):
            r=sf.parent;s=jr(sf);i=jr(r/'identity.json');c=yr(r/'config.yaml');p=cr(r/'validation/predictions.csv');hh=cr(r/'training_history.csv');sc=joblib.load(track(r/'scaler.pkl'))
            selected_o=next(o for o in selected if o['kind']==kind and o['row']['size']==4000 and o['row']['seed']==c['training']['seed'])
            lc=selected_o['summary'];lci=selected_o['identity'];lcc=selected_o['config'];rs=cr(r/'samples.csv');lcrs=cr(selected_o['path']/'samples.csv')
            metrics=classification(p)[0] if kind=='mlp' else None
            if kind=='gnn':
                with np.load(track(r/'validation/responses.npz')) as z:metrics=reg(z['predicted_db']-z['true_db'],z['true_db'])
            baseline.append(dict(model=kind,run=r.name,seed=c['training']['seed'],val_recomputed=metrics,
              baseline_summary=s,lc_same_seed_val=lc['val'],train_uids_equal=set(rs.query("split=='train'").uid)==set(lcrs.query("split=='train'").uid),train_order_equal=rs.query("split=='train'").uid.tolist()==lcrs.query("split=='train'").uid.tolist(),validation_order_equal=p.uid.tolist()==saved_predictions[(kind,4000,c['training']['seed'])].uid.tolist(),scaler_stats_equal=i['scaler_stats_sha']==lci['scaler_stats_sha'],training_config_equal=c['training']==lcc['training'],model_equal=c['model']==lcc['model'],representation_equal=c[kind]==lcc[kind],baseline_epochs=len(hh),lc_epochs=len(cr(selected_o['path']/'training_history.csv')),best_epoch_equal=s['best_epoch']==lc['best_epoch'],model_source_equal=i['sources'][f'models/{"mlp_classifier" if kind=="mlp" else "circuit_gnn"}.py']==lci['sources'][f'models/{"mlp_classifier" if kind=="mlp" else "circuit_gnn"}.py']))
    (OUT/'baseline_comparison.json').write_text(json.dumps(baseline,ensure_ascii=False,indent=2),encoding='utf8')
    # Runtime duplicates are kept outside all main means, even if their metrics match.
    for o in objects:
        if o['complete'] and not o['row']['selected']:
            row=o['row'];match=next(x for x in selected if x['kind']==o['kind'] and x['row']['size']==row['size'] and x['row']['seed']==row['seed']);base=match['summary']['val'];cur=o['summary']['val']
            runtime_rows.append(dict(**row,reference_run=match['path'].name,metric_delta=row['metric']-match['row']['metric'],predictions_byte_equal=sha(o['path']/'validation/predictions.csv')==sha(match['path']/'validation/predictions.csv'),history_byte_equal=sha(o['path']/'training_history.csv')==sha(match['path']/'training_history.csv')))
    save('duplicate_runtime_sensitivity',runtime_rows)
    # Historical Step 1 / Step 2 calculation outputs, explicitly separate from ML validation.
    hist=ROOT/'Inverse-main/dataset/analysis/stage4ab/joint_analysis'
    hg=cr(hist/'sampling_group_evaluation.csv')
    g=TABLES['sampling_group_analysis'];g=g[(g.model=='gnn')&(g['size']==4000)]
    cols=['topology','sampling_group','n','op_pass_rate','main_hit_rate','core_hit_rate','novel_rate_same_A_mag_op','novel_rate_other_AB_mag_op','peak_gain_median','stage4b_bounds_json']
    save('stage4c_group_evidence',g.merge(hg[cols],on=['topology','sampling_group'],how='left'))
    cross=cr(hist/'cross_topology_matching.csv')
    save('historical_cross_topology',cross[(cross.dataset=='AB')&(cross.band.isin(['all','10_40']))&(cross.representation=='mag')&(cross.source!=cross.target)&(cross.mag_threshold.isin([.5,1]))])
    tc=cr(hist/'target_coverage_summary.csv');save('historical_target_coverage',tc[(tc.dataset.isin(['A','B','AB']))&(tc.group=='ALL')&(tc.peak_gain_min.isin([-np.inf,-10,-5,0]))])
    for file in ['phase_ablation_summary.csv','parameter_coverage_summary.csv','coverage_convergence_summary.csv','sampling_group_novelty.csv','stage4b_sampling_bounds.csv','traditional_metrics_summary.csv']:
        track(hist/file)
    # Compare original files' metadata after all reads: analysis never writes these locations.
    provenance=[]
    for path,(size,mtime) in USED.items():
        now=Path(path).stat();provenance.append(dict(path=path,size=size,unchanged=size==now.st_size and mtime==now.st_mtime_ns))
    save('input_provenance',provenance)
    metadata=dict(parents=parents,selected_runs=len(selected),selected_by_model={k:sum(o['kind']==k for o in selected) for k in ['mlp','gnn']},actual_complete_by_model={k:sum(o['kind']==k and o['complete'] for o in objects) for k in ['mlp','gnn']},failed=missing,all_inputs_unchanged=all(x['unchanged'] for x in provenance),runtime_caveat='GNN seed42 cpu torch2.11.0; seed43/44 cpu torch2.11.0+cu128 with changed NumPy/networkx. Aggregate n=3 is descriptive, not environment-controlled seed variance.',baseline=baseline)
    (OUT/'analysis_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf8')
    print('DONE',OUT,flush=True)

if __name__=='__main__': main()
