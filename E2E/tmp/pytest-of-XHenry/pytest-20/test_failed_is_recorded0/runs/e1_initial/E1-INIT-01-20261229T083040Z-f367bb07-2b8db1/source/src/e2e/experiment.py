"""Fit on IID only, freeze, then score explicitly identified targets."""
from pathlib import Path
import traceback
import numpy as np
import torch
from .channel import lowpass, filter_fir
from .signals import generate
from .receiver import calibrate, predict, errors
from .equalizers import geometry, windows, least_squares, zf, fit, METHODS
from .metrics import evaluate
from .checks import record, run_checks
from .store import (ROOT, STAGE, key, dataset, target, read, write, table, rows, sha, inventory,
                    atomic, get_run, new_run, reindex, utc, safe)


def case_id(c,fc,snr,pattern):
    return f"f{fc:g}s{snr:g}_{pattern}_" + key([c['rs_hz'],c['sps'],c['p_ref'],c['pulse']])[:5]


def relative(p,root):
    return p.relative_to(root).as_posix()


def locate(m,cid,seed,method):
    matches = [r for r in m['models'] if (r['case_id'],r['seed'],r['method'])==(cid,seed,method)]
    if len(matches)!=1:
        raise ValueError('need exactly one matching model')
    return matches[0]


def load_model(root, model, source_id, dataset_id, case, seed, method):
    if (model['run_id'],model['training_dataset_id'],model['case_id'],model['seed'],model['method']) != (
            source_id,dataset_id,case,seed,method):
        raise ValueError('model condition/dataset mismatch')
    p = target(root,'runs',source_id)/'cases'/safe(case)/f'seed_{seed}'/'methods'/safe(method)
    if model['weights']!=relative(p/'best_val.pt',root) or sha(p/'best_val.pt')!=model['sha256']:
        raise ValueError('checkpoint identity/checksum mismatch')
    state = torch.load(p/'best_val.pt',map_location='cpu',weights_only=True)
    if state['model_id']!=model['model_id'] or state['dataset_id']!=dataset_id:
        raise ValueError('checkpoint metadata mismatch')
    cal = read(p/'calibration.json')
    if key(cal)!=model['calibration_sha']:
        raise ValueError('calibration mismatch')
    return state['w'].numpy(),cal,read(p/'design.json')


def prepare(c,waves,fc):
    m,d,i = geometry(c)
    lp = lowpass(c['rs_hz']*c['sps'],fc*1e9)
    train,val = waves['train'],waves['val']
    x,v = windows(train,d,m),windows(val,d,m)
    ls, diag = least_squares(x,train.target)
    wz, spec = zf(lp,m,c['zf'],c['sps'])
    best,last,epoch,history = fit(x,train.target,v,val.target,i,c)
    # Fixed raw sampling for both LS and the trainable FIR, no affine fit in the objective.
    design = {}
    for method,weights,meta,raw in [('bypass',np.ones(1),{},round(c['sps']*.5)),
                                     ('zf_limited',wz,spec,d),('ls_fir',ls,diag,d),
                                     ('trainable_fir',best,{},d)]:
        yf = filter_fir(val.rx,weights)
        cal = calibrate(val,yf,c['sps'],c['calibration']['max_ui'])
        yt = filter_fir(train.rx,weights)[train.idx+raw]
        meta.update(raw_delay=raw,train_mse=float(np.mean((yt-train.target)**2)),
                    val_raw_mse=float(np.mean((yf[val.idx+raw]-val.target)**2)))
        if method in METHODS[2:]:
            meta.update(window_max_error=float(np.max(abs(x@weights-yt))))
        design[method] = (weights,cal,meta)
    final = history[-1]['train_mse']
    design['trainable_fir'][2].update(last_mse=final,ls_mse=diag['train_mse'],gap=final-diag['train_mse'],
                                      best_epoch=epoch,last_epoch=len(history)-1)
    return design,last,history


def checkpoint(root,path,m,folder,ids,did,w,last,cal,meta):
    mid = 'm'+key(ids)[:20]
    for name,taps in [('best_val',w),('last',last)]:
        with atomic(folder/(name+'.pt')) as tmp:
            torch.save(dict(model_id=mid,dataset_id=did,w=torch.from_numpy(taps.copy())),tmp)
    model = dict(**ids,model_id=mid,training_dataset_id=did,best_epoch=meta.get('best_epoch',0),
                 weights=relative(folder/'best_val.pt',root),sha256=sha(folder/'best_val.pt'),
                 calibration_sha=key(cal))
    m['models'].append(model)
    return model


def execute_case(root,path,m,c,fc,snr,seed,pattern,checks,source=None,method_only=None,expected=None):
    cid = case_id(c,fc,snr,pattern)
    base = path/'cases'/cid/f'seed_{seed}'
    waves, recipe = generate(c,fc,snr,seed,pattern)
    did = dataset(root,recipe,expected)
    ds_path = target(root,'data',did)/'manifest.json'
    m['datasets'][did] = sha(ds_path)
    info = dict(experiment_id=m['experiment_id'],run_id=m['run_id'],case_id=cid,seed=seed,
                fc_ghz=fc,snr_ref_db=snr,pattern=pattern,dataset_id=did,split='test',
                model_version=c['model_version'],version=c['version'])
    test = waves['test']
    shared = dict(**info,recipe=relative(ds_path,root),valid_ui=recipe['partitions']['test']['valid_ui'],
                  input_sha=recipe['partitions']['test']['rx_sha'])
    methods = [method_only] if method_only else METHODS
    fitting = source is None
    if fitting:
        if pattern!='iid':
            raise ValueError('IID only for training')
        design,last,hist = prepare(c,waves,fc)
    else:
        origin, source_case, source_seed = source
        shared.update(source_run_id=origin['run_id'],source_case=source_case,source_seed=source_seed)
    write(base/'shared'/'input.json',shared)
    results, anomalies = [], []
    for method in methods:
        ids = dict(**info,method=method)
        folder = base/'methods'/method
        if fitting:
            w,cal,meta = design[method]
            tail = last if method=='trainable_fir' else w
            history = hist if method=='trainable_fir' else [dict(epoch=0,stage='fixed',
                       train_mse=meta['train_mse'],val_mse=meta['val_raw_mse'],grad_norm=None,
                       lr=None,taps=w.tolist())]
            table(folder/'history.csv',history)
            write(folder/'calibration.json',cal)
            write(folder/'design.json',meta)
            model = checkpoint(root,path,m,folder,ids,did,w,tail,cal,meta)
            restored,stored_cal,_ = load_model(root,model,m['run_id'],did,cid,seed,method)
            tol = c['checks']['atol']
            proof = relative(folder/'design.json',path)
            record(checks,'T7',f'{cid}/{seed}/{method} reload',0,
                   max(float(np.max(abs(w-restored))),int(cal!=stored_cal)),len(w),tol,proof)
            if 'window_max_error' in meta:
                record(checks,'T7',f'{cid}/{seed}/{method} window',0,meta['window_max_error'],len(waves['train'].idx),tol,proof)
            if method=='trainable_fir':
                rule = c['checks']
                lim = max(rule['ls_abs'],rule['ls_rel']*meta['ls_mse'])
                passed = -rule['ls_negative_tol']<=meta['gap']<=lim
                record(checks,'T7',f'{cid}/{seed} J_last - J_LS',meta['ls_mse'],meta['last_mse'],
                       len(waves['train'].idx),lim,proof,'PASS' if passed else 'FAIL')
                z = filter_fir(test.rx,w)
                record(checks,'T7',f'{cid}/{seed} chunk',0,np.max(abs(z-filter_fir(test.rx,w,4093))),
                       len(z),tol,proof)
                before = predict(z,test.idx,cal)
                permuted = errors(test.bits^1,before)
                delta = np.max(abs(predict(filter_fir(test.rx,restored),test.idx,stored_cal)-before))
                record(checks,'T2',f'{cid}/{seed} relabel',0,delta,len(permuted),tol,proof)
        else:
            model = locate(origin,source_case,source_seed,method)
            source_data = next(q['dataset_id'] for q in origin['cases']
                               if q['case_id']==source_case and q['seed']==source_seed)
            w,cal,meta = load_model(root,model,origin['run_id'],source_data,source_case,source_seed,method)
            write(folder/'calibration.json',cal)
            write(folder/'design.json',meta)
            write(folder/'frozen.json',model)
        table(folder/'taps.csv',[dict(tap=i,value=x) for i,x in enumerate(w)])
        metrics,extreme = evaluate(c,fc,test,w,cal,meta['raw_delay'],folder)
        ids.update(model_id=model['model_id'],source_run_id=model['run_id'],
                   training_dataset_id=model['training_dataset_id'])
        row = dict(**ids,train_mse=meta['train_mse'],last_mse=meta.get('last_mse'),
                   zf_peak_gain=meta.get('max_gain'),ls_rank=meta.get('rank'),ls_condition=meta.get('condition'),
                   window_max_error=meta.get('window_max_error'),
                   j_ls=meta.get('ls_mse'),gap=meta.get('gap'),best_epoch=model['best_epoch'],**metrics)
        if pattern!='iid':
            row['offset_ui'] = c['patterns'][pattern][1]
        write(folder/'metrics.json',row)
        results.append(row)
        anomalies.append(dict(**ids,**extreme))
    ok = all(r['bits']==test.bits.size and np.isfinite([r['test_mse'],r['isi'],r['ber'],r['sinr_db']]).all()
             and r['state']!='insufficient' for r in results)
    record(checks,'T6',f'{cid}/{seed} paired finite {len(methods)}',len(methods),len(results) if ok else 0,
           test.bits.size,0,relative(base/'shared/input.json',path))
    if fitting:
        for method in METHODS[2:]:
            row = next(r for r in results if r['method']==method)
            record(checks,'T7',f'{cid}/{seed}/{method} main ISI cursor',1,
                   int(row['isi']<1),2*c['analysis']['isi_radius']+1,0,
                   relative(base/'methods'/method/'isi.csv',path))
    from .plots import eyes
    eyes(base,results,c)
    m['cases'].append(dict(**shared,methods=list(methods)))
    write(path/'manifest.json',m)
    table(path/'checks/checks.csv',checks)
    print(cid,seed,' '.join(f"{r['method']}={r['bit_errors']}/{r['bits']}" for r in results),flush=True)
    return results,anomalies
