"""Joint Stage 4ABC Development research. CPU or CUDA, read-only simulation inputs."""
import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import yaml
from threadpoolctl import threadpool_limits

from analyze_stage4c import (FB, PB, PROJECT, TOPS, historical, load_topology,
                             read, require, pscale, stat, step2, targets)
from stage4abc_joint_neighbors import (FixedStudy, MetricEngine, complete_matching,
                                      feature_arrays)


def save(root, name, rows):
    frame = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(root/'tables'/(name+'.csv'),encoding='utf-8-sig',index=False)
    return frame


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda: stream.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def load(project, smoke):
    setup = project/'dataset/setup'
    audit = read(project/'reports/stage4c_acceptance/audit_summary.json')
    c_audits = {r['topology']:r for r in audit['topologies'] if r['split']=='development'}
    j = pd.read_csv(project/'dataset/analysis/stage4ab/joint_analysis/input_audit.csv')
    ab_hash = dict(zip(j.source_path.str.replace('\\','/',regex=False),j.npz_sha))
    _, plans, _, _, bad = step2.read_stage4_configs(setup,historical)
    require(not bad, 'Historical fixed configuration differs')
    chunks, responses, params, provenance = [], [], {}, []
    axis = None
    for t in TOPS:
        print('Read and anchor',t,flush=True)
        d,hz_values,f,fields,inputs = load_topology(project,t)
        require(axis is None or np.array_equal(axis,f), 'Four topology axes differ')
        axis = f
        require(c_audits[t]['status'].startswith('PASS') and c_audits[t]['published']==4500, '4C audit gate')
        for item in inputs:
            root = project/item['data']
            key = root.relative_to(setup).as_posix()
            wanted = (ab_hash[key] if item['stage']!='4C' else
                      read(root.parent/'summary.json')['data_sha256']['ac_response.npz'])
            digests = {name:sha(root/name) for name in
                ('ac_response.npz','frequency.npy','parameters.csv','validation.csv',
                 'circuit_op.csv','sampling_manifest.csv','response_metrics.csv')}
            require(digests['ac_response.npz']==wanted,'NPZ publication anchor changed: '+key)
            if item['stage']!='4C':
                anchor = j[j.source_path.str.replace('\\','/',regex=False).eq(key)].iloc[0]
                for name in ('parameters','validation','circuit_op','sampling_manifest'):
                    require(digests[name+'.csv']==anchor[name+'_sha'],f'{key}/{name} changed')
                require(anchor.grid_sha==digests['frequency.npy'],f'{key}: grid digest changed')
            else:
                pinned = read(root.parent/'summary.json')['data_sha256']
                require(all(pinned[k]==v for k,v in digests.items()),f'{key}: 4C data digest changed')
            provenance.append(dict(topology=t,stage=item['stage'],path=item['data'],n=item['n'],sha256=digests))
        targets(d)
        d['topology'] = t
        d['uid'] = [f'{t}|{s}|{b.split("dataset/setup/",1)[-1]}|{sid}'
                    for s,b,sid in zip(d.stage,d.block,d.sample_id)]
        # Normalized coordinates are used only within each source topology.
        x = pscale(d,fields,plans[t])
        if smoke:
            rng = np.random.default_rng(103)
            ix = np.concatenate([rng.choice(np.flatnonzero(d.stage.eq(s)),min(48,n),False)
                                 for s,n in d.stage.value_counts().items()])
            ix.sort()
            d,hz_values,x = d.iloc[ix].copy(),hz_values[ix],x[ix]
        params[t] = (fields,x)
        chunks.append(d)
        responses.append(hz_values)
    d = pd.concat(chunks,ignore_index=True)
    d['i'] = np.arange(len(d))
    require(d.uid.is_unique and not d.block.str.contains('private_blind|reserve',regex=True).any(),
            'Unexpected analysis UID or source')
    # Stable design groups are used to exclude identical parameter rows in same-topology searches.
    duplicate = []
    for t in TOPS:
        fields,_ = params[t]
        p = d.loc[d.topology.eq(t),fields].to_numpy()
        duplicate.extend(f'{t}|'+','.join(format(v,'.15g') for v in row) for row in p)
    d['design_id'] = pd.factorize(np.asarray(duplicate,dtype=object))[0]
    if not smoke:
        require(len(d)==38000 and int(d.op.sum())==28477 and int((d.op&d.core_3_10).sum())==7195,
                'Stage 4C Step 1 counts disagree')
    return d,np.concatenate(responses),axis,params,provenance


def select_queries(project,d,rng,root,smoke):
    demo = project.parent/'demo'
    s = pd.read_csv(demo/'dataset/splits.csv',usecols=['uid','sample_id','stage','topology','sampling_group','split'])
    old = d[d.stage.ne('4C')].merge(s,on=['uid','sample_id','stage','topology'],how='left',validate='1:1')
    require(old.split.notna().all() and old.group.eq(old.sampling_group).all(),'Historical UID split mismatch')
    hist = old.loc[old.split.isin(['val','validation']),'i'].to_numpy(int)
    if not smoke:
        require(len(hist)==2000 and d.iloc[hist].topology.value_counts().eq(500).all(),'Validation scope changed')
    new = []
    for t,q in d[d.stage.eq('4C')].groupby('topology',sort=False):
        # Proportional stratification by sampling group with seeded remainders.
        budget = min(250,len(q)//3)
        by = q.groupby('group').size()
        raw = by*budget/len(q)
        quota = np.floor(raw).astype(int)
        quota.loc[(raw-quota).nlargest(budget-quota.sum()).index] += 1
        new.extend(i for name,g in q.groupby('group') for i in rng.choice(g.index,quota[name],False))
    qi = np.r_[hist,np.sort(new)].astype(int)
    labels = np.where(d.stage.iloc[qi].eq('4C'),'new_C','historical_validation')
    high = np.zeros(len(d),bool)
    err = np.full(len(d),np.nan)
    for t in TOPS:
        p = project/'reports/stage4c_analysis'/t/'tables/historical_validation_errors.csv'
        if p.is_file():
            v = pd.read_csv(p).merge(d[d.topology.eq(t)][['stage','sample_id','i','group']],
                        on=['stage','sample_id','group'],validate='1:1')
            require(smoke or len(v)==500,'Step 3D validation join changed')
            if len(v):
                high[v.i.to_numpy(int)] = v.high_error.to_numpy(bool)
                err[v.i.to_numpy(int)] = v.error.to_numpy(float)
    save(root,'fixed_queries',d.iloc[qi][['uid','stage','topology','group','op','core_3_10','main_ge3','high_40_60_ge3']]
         .assign(query_source=labels,historical_rmse_db=err[qi],historical_high_error=high[qi]))
    return qi,labels,high,err


METRICS = ['peak_ghz','peaking_db','lf_gain_db','peak_gain_db','gain_10ghz_db','gain_25ghz_db',
           'gain_40ghz_db','gain_50ghz_db','post_3db_ghz','power_mw']


def coverage(root,d):
    topology, cells, intersection, counts = [],[],[],[]
    power = np.array([-np.inf,0,.25,.5,.75,1,1.5,2,3,np.inf])
    gain = np.array([-np.inf,-30,-20,-15,-10,-5,0,5,10,15,np.inf])
    specs = [
        ('peak_ghz','peaking_db',FB,PB), ('peak_ghz','peak_gain_db',FB,gain),
        ('peaking_db','peak_gain_db',PB,gain), ('peak_ghz','power_mw',FB,power),
        ('peaking_db','power_mw',PB,power), ('lf_gain_db','peaking_db',gain,PB)]
    subsets = {'all':np.ones(len(d),bool),'OP':d.op.to_numpy(),'core_OP':(d.op&d.core_3_10).to_numpy(),
               'main_OP':(d.op&d.main_ge3).to_numpy(),'high_OP':(d.op&d.high_40_60_ge3).to_numpy()}
    for subset,mask in subsets.items():
        for dataset,rows in [('AB',d.stage.ne('4C')),('C',d.stage.eq('4C')),('ABC',pd.Series(True,index=d.index))]:
            by = [d[mask&rows&d.topology.eq(t)] for t in TOPS]
            for t,q in zip(TOPS,by):
                counts.append(dict(dataset=dataset,subset=subset,topology=t,n=len(q),op_n=int(q.op.sum()),
                              core_n=int(q.core_3_10.sum()),main_n=int(q.main_ge3.sum()),high_n=int(q.high_40_60_ge3.sum())))
                for k in METRICS:
                    topology.append(dict(dataset=dataset,subset=subset,topology=t,metric=k,**stat(q[k])))
            for a,b,xe,ye in specs:
                grid = []
                for q in by:
                    if a=='peak_ghz':
                        q = q[q.peak_status.eq('interior')]
                    h = np.histogram2d(q[a],q[b],bins=[xe,ye])[0].astype(int)
                    grid.append(h)
                for i,k in np.ndindex(grid[0].shape):
                    sizes = [g[i,k] for g in grid]
                    for t,n in zip(TOPS,sizes):
                        cells.append(dict(dataset=dataset,subset=subset,topology=t,x=a,y=b,ix=i,iy=k,
                            x_lo=xe[i],x_hi=xe[i+1],y_lo=ye[k],y_hi=ye[k+1],n=n))
                    for minimum in (1,5,10):
                        presence = '|'.join(t for t,n in zip(TOPS,sizes) if n>=minimum) or 'none'
                        intersection.append(dict(dataset=dataset,subset=subset,x=a,y=b,
                            min_n=minimum,membership=presence))
    cell = pd.DataFrame(cells)
    k = ['subset','topology','x','y','ix','iy','x_lo','x_hi','y_lo','y_hi']
    wide = cell.pivot(index=k,columns='dataset',values='n').reset_index()
    wide['new_cell'] = wide['AB'].eq(0)&wide['ABC'].gt(0)
    wide['densified_to_5'] = wide['AB'].between(1,4)&wide['ABC'].ge(5)
    wide['densified_to_10'] = wide['AB'].between(1,9)&wide['ABC'].ge(10)
    save(root,'coverage_comparison',wide)
    z = pd.DataFrame(intersection)
    save(root,'coverage_intersection',z.groupby([c for c in z],as_index=False).size().rename(columns={'size':'cells'}))
    save(root,'topology_summary',topology)
    save(root,'subsets',counts)
    for col in ('peak_status','post_status'):
        save(root,col+'_counts',d.groupby(['topology','stage','op',col],as_index=False).size())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path, default=PROJECT)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--chunk',type=int,default=224)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--modules',nargs='+',choices=['coverage','matching','fixed','report'],
                   default=['coverage','matching','fixed','report'])
    a = p.parse_args()
    project = a.project.resolve()
    root = (a.output or project/'reports/stage4abc_joint_analysis').resolve()
    require(root.is_relative_to(project/'reports'),'Report output must be inside Inverse-main/reports')
    require(a.chunk>0 and a.threads>0 and a.repeats>=2,'Invalid numerical budget')
    for name in ('tables','figures','logs'):
        (root/name).mkdir(parents=True,exist_ok=True)
    if a.modules==['report']:
        from stage4abc_joint_report import render
        render(root)
        return
    rng = np.random.default_rng(a.seed)
    with threadpool_limits(a.threads):
        d,H,f,params,prov = load(project,a.smoke)
        q,label,high,error = select_queries(project,d,rng,root,a.smoke)
        # Import only the existing response transform and read its public config.
        sys.path.insert(0,str(project.parent/'demo'))
        from preprocess import response_matrix
        cfg = yaml.safe_load((project.parent/'demo/configs/mlp_01.yaml').read_text(encoding='utf-8'))['mlp']
        feature,phase,mlp = feature_arrays(H,f,response_matrix,cfg)
        engine = MetricEngine(a.device,a.chunk)
        device = (torch.cuda.get_device_name(engine.device) if engine.device.type=='cuda' else platform.processor())
        meta = dict(device=str(engine.device),requested_device=a.device,hardware=device,python=platform.python_version(),
            numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
            seed=a.seed,threads=a.threads,repeats=a.repeats,chunk=a.chunk,distance_dtype='float64',
            smoke=a.smoke,n=len(d),query_n=len(q),modules=a.modules,inputs=prov,mlp=mlp)
        (root/'run_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Distance engine',engine.device,device,'rows',len(d),'fixed queries',len(q),flush=True)
        if 'coverage' in a.modules:
            coverage(root,d)
        if 'matching' in a.modules:
            complete_matching(root,d,feature,engine)
        if 'fixed' in a.modules:
            FixedStudy(root,d,feature,phase,H,f,params,q,label,high,error,engine,rng,a.repeats).run()
    if 'report' in a.modules:
        from stage4abc_joint_report import render
        render(root)


if __name__=='__main__':
    main()
