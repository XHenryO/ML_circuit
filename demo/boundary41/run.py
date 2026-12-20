"""From demo: .venv/Scripts/python -B -m boundary41.run [run_name]"""
import json, sys, time, shutil, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch, yaml
from torch.optim.optimizer import register_optimizer_step_post_hook
from inverse.inputs import Inputs, Topology, TOPS, DEMO, sha, jread
from inverse.optimizer import Search, array, predict
from inverse.step4a import CONFIG, save

OLD = DEMO/'results/inverse/STEP4A/run_20261219T145748Z'
ROOT = DEMO/'results/inverse/STEP4A_1'
REPORT = DEMO/'reports/inverse_step4a_1_boundary_analysis'
TAB = REPORT/'tables'
DIR = dict(B0='B0_reference', B1='B1_full_group', B2='B2_unified_topology')
METHODS = ['Random_GNN','NN_GNN']
HASH = 'a94700888289f2f940653f04fcef0778f1f6becb62a8d879f8bb9fc9a929cadc'
KEY = ['target_uid','topology','method','start','init_uid']
def csv(p):
    return pd.read_csv(p,float_precision='round_trip')
def table(name,rows):
    pd.DataFrame(rows).to_csv(TAB/(name+'.csv'),index=False)
def vec(s):
    return np.array(list(json.loads(s).values()))
def maxerr(x,y):
    return float(np.max(abs(x-y)))
def inside(x,b):
    return (x>=b[0]*(1-1e-11)) & (x<=b[1]*(1+1e-11))
def grid(b,steps):
    h=np.where(steps,steps,1)
    return (steps==0)|(np.ceil(b[0]/h-1e-8)<=np.floor(b[1]/h+1e-8))

class Trial(Search):
    def __init__(self,top,rows,target,b):
        super().__init__(top,[top.lookup[u] for u in rows.init_uid],target)
        saved=np.stack(rows.init_si.map(vec))
        assert np.array_equal(saved,self.initial)
        self.initial=saved
        if b=='B1':
            self.lo=torch.zeros_like(self.z0)
            self.hi=(self.span!=0).double()
        if b=='B2':
            assert (self.span>0).all(), 'Zero span needs separate scaling review'
            self.lo,self.hi=(self.span.new_tensor(e)-self.offset for e in top.ext_coords)
            self.lo/=self.span
            self.hi/=self.span
        self.responses=[]
    def forward(self,z):
        loss,db=super().forward(z)
        self.responses.append(db.detach())
        return loss,db
    def collect(self):
        # Observe the unmodified optimizer between step() and clamp_().
        raw=[]
        def record(opt,args,kwargs):
            raw.append(opt.param_groups[0]['params'][0].detach().clone())
        with register_optimizer_step_post_hook(record):
            self.run(200)
        return dict(log=self.log,grad=self.grad,raw=array(torch.stack(raw)),
                    responses=array(torch.stack(self.responses)),continuous=self.continuous,
                    quantized=self.quantized,pred=self.pred,loss=self.loss,best=self.best)

def audit_pool(t,summary,pool):
    d=t.design
    spec={p['field']:p for p in d['parameters']}
    t.base=np.array([[spec[k][s] for k in t.names] for s in ['min','max']],float)
    t.ext=t.base.copy()
    if t.name=='CTLE-RC':
        for stage,h in d['sampling'].items():
            for label,k,expected in [('low_rlf','rlf_ohm',[125,250]),('high_clf','clf_f',[8e-14,1.2e-13])]:
                v=h['groups'][label]['bounds_si'][k]
                assert ([v['lower'],v['upper']] if isinstance(v,dict) else v)==expected
        t.ext[0,t.names.index('rlf_ohm')]=125
        t.ext[1,t.names.index('clf_f')]=1.2e-13
    t.ext_coords=t.coordinates(t.ext)
    t.lookup=dict(zip(t.train.uid,t.train.index))
    assert len(t.lookup)==len(t.train)
    t.configured={}
    net=(t.inputs.root/t.name/'netlist').read_text()
    for line in net.splitlines():
        if ' nmos ' in line: assert 'nf=8 m=1' in line
    for j,k in enumerate(t.names):
        p=spec[k]
        assert '='+k in net and any(k in a['parametric_attrs'].values() for a in t.graph.flat_edge_attrs)
        g=d['sampling']['4C']['global_bounds'][k]
        assert (g['lower'],g['upper'],g['unit'],g['distribution'],g['quantization_step'] or 0)==(
            p['min'],p['max'],p['unit'],p['sampling_scale'],t.steps[j]), (t.name,k,g,p)
        for stage in ['4A','4B']:
            h=d['sampling'][stage]
            if 'parameter_specs' in h:
                v=h['parameter_specs'][k]
                assert [v['min'],v['max'],v['scale']]==[p['min'],p['max'],p['sampling_scale']]
        summary.append(dict(topology=t.name,field=k,**{a:v for a,v in p.items() if a!='field'},
                            train_min=t.train_si[:,j].min(),train_max=t.train_si[:,j].max(),
                            b2_min=t.ext[0,j],b2_max=t.ext[1,j],global_4C_match=True,design_sha256=t.design_sha))
    for key,w in t.train.groupby(['stage','sampling_group']):
        stage,label=key
        custom=d['sampling'][stage]['groups'][label]['bounds_si']
        ranges=[custom.get(k,t.base[:,i]) for i,k in enumerate(t.names)]
        c=np.array([[v['lower'],v['upper']] if isinstance(v,dict) else v for v in ranges]).T
        x=t.train_si[w.index]
        train=np.stack([x.min(0),x.max(0)])
        t.configured[key]=c,train
        b=t.domains[key]
        if label=='global_lhs': np.testing.assert_allclose(c,t.base,rtol=1e-11,atol=0)
        assert inside(b,t.ext).all() and inside(x,b).all() and (b>0).all() and grid(b,t.steps).all()
        a,u=t.coordinates(b)
        z=(t.coordinates(x)-a)/np.where(u>a,u-a,1)
        raw=a+np.stack([np.maximum(z-.12,0),np.minimum(z+.12,1)])*(u-a)
        local=np.where(t.logs,np.exp(raw),raw)
        assert inside(x,local).all() and inside(local,b).all() and grid(local,t.steps).all()
        assert np.allclose(t.quantize(x),x,atol=0,rtol=1e-11)
        for j,k in enumerate(t.names):
            pool.append(dict(topology=t.name,stage=stage,group=label,field=k,n=len(x),
                configured_min=c[0,j],configured_max=c[1,j],train_min=train[0,j],train_max=train[1,j],
                b1_min=b[0,j],b1_max=b[1,j],design_min=t.base[0,j],design_max=t.base[1,j],
                zero_span=a[j]==u[j],all_nested_grid_ok=True,config_in_design=inside(c,t.base)[:,j].all()))

def prepare(run):
    TAB.mkdir(parents=True,exist_ok=True)
    meta=jread(OLD/'run_metadata.json')
    man=OLD/'spectre_candidate_manifest.json'
    assert sha(man)==meta['manifest_sha256']=='6b8930ca357a916688b97f323d63cd2453bb44a5ce494ba6ee609b71de5be37e'
    assert all(sha(OLD/f)==h for f,h in jread(man)['files'].items())
    assert all(sha(DEMO/'inverse'/f)==h for f,h in meta['inverse_sources'].items())
    assert sha(CONFIG)==meta['config_sha256']
    cfg=yaml.safe_load(CONFIG.read_bytes())
    torch.manual_seed(cfg['seed'])
    assert torch.cuda.is_available()
    inp=Inputs(cfg)
    for k in ['identity','checkpoint_sha256','best_epoch','validation_predictions_sha256']:
        assert inp.provenance[k]==meta[k]
    assert meta['checkpoint_sha256']==HASH and meta['best_epoch']==51 and inp.device.type=='cuda'
    inp.unchanged()
    tops={k:Topology(inp,k) for k in TOPS}
    defs,pool=[],[]
    for t in tops.values(): audit_pool(t,defs,pool)
    table('boundary_definition',defs)
    table('train_pool_audit',pool)
    print('Pool',meta['train_pool'],'zero',sum(p['zero_span'] for p in pool),flush=True)
    targets=csv(OLD/'targets.csv')
    data=np.load(OLD/'targets.npz')
    assert np.array_equal(data['target_uid'],targets.target_uid) and targets.target_uid.nunique()==40
    assert np.array_equal(inp.hz,data['hz200']) and np.array_equal(inp.indices,data['indices'])
    starts=csv(OLD/'all_starts.csv')
    assert len(starts)==240 and not starts.duplicated(KEY[:-1]).any()
    jobs={}; bounds=[]; validation=[]
    for i,r in targets.iterrows():
        t=tops[r.topology]
        target=data['target_db'][i]
        assert np.array_equal(target,t.val_db[t.val.uid==r.target_uid][0])
        for m,method in enumerate(METHODS):
            rows=starts[(starts.target_uid==r.target_uid)&(starts.method==method)].sort_values('start')
            assert rows.start.tolist()==[1,2,3] and rows.topology.eq(t.name).all()
            searches={b:Trial(t,rows,target,b) for b in DIR}
            jobs[i,m]=(rows,searches)
            for j,(_,s) in enumerate(rows.iterrows()):
                key=s[KEY].to_dict()
                idx=t.lookup[s.init_uid]
                group=(s.init_stage,s.init_group)
                assert tuple(t.train.loc[idx,['stage','sampling_group']])==group
                assert list(json.loads(s.init_si))==t.names
                validation.append(dict(**key,init_si=s.init_si,train_row=idx,order_uid_si_exact=True))
                c,g=t.configured[group]
                prev=None
                for b,q in searches.items():
                    lo,hi=array(q.lo)[j],array(q.hi)[j]
                    box=np.stack([array(q.decode(e))[j] for e in [q.lo,q.hi]])
                    if b=='B0': ref=np.stack([vec(s.local_min_si),vec(s.local_max_si)])
                    else: ref=t.domains[group] if b=='B1' else t.ext
                    np.testing.assert_allclose(box,ref,rtol=1e-11,atol=0)
                    assert inside(q.initial[j],box).all() and grid(box,t.steps).all() and (lo<=hi).all()
                    if prev is not None: assert inside(prev,box).all()
                    prev=box
                    for h,k in enumerate(t.names):
                        span=array(q.span)[j,h]
                        x=q.initial[j,h]
                        bounds.append(dict(**key,boundary=b,field=k,stage=group[0],group=group[1],
                            initial=x,offset=array(q.offset)[j,h],span=span,z0=array(q.z0)[j,h],
                            zmin=lo[h],zmax=hi[h],xmin=ref[0,h],xmax=ref[1,h],log=t.logs[h],
                            step=t.steps[h],extra_scale=False,zero_span=span==0,nested_inside_grid=True,
                            si_plus_001=x*np.expm1(.01*span) if t.logs[h] else .01*span,
                            config_min=c[0,h],config_max=c[1,h],train_min=g[0,h],train_max=g[1,h],
                            global_min=t.ext[0,h],global_max=t.ext[1,h],default_inside=inside(box,t.base)[:,h].all(),
                            coverage=(hi[h]-lo[h])*span/np.ptp(t.ext_coords[:,h])))
    table('initialization_validation',validation)
    table('boundary_audit',bounds)
    sig=dict(checkpoint=HASH,baseline=sha(man),config=sha(CONFIG),source=sha(Path(__file__)),
             bounds=sha(TAB/'boundary_audit.csv'),targets=sha(OLD/'targets.npz'),starts=sha(OLD/'all_starts.csv'))
    if (run/'run_metadata.json').exists(): assert jread(run/'run_metadata.json')['signature']==sig
    else:
        save(run/'run_metadata.json',dict(**inp.provenance,signature=sig,started=time.time(),
             train_pool=meta['train_pool'],python=sys.executable,baseline=str(OLD),templates=inp.templates))
    for name in ['targets.csv','targets.npz']: shutil.copyfile(OLD/name,run/name)
    starts[KEY+['init_stage','init_group','init_si']].to_csv(run/'initializations.csv',index=False)
    save(run/'boundary_audit.json',dict(signature=sig,pool=sum(len(t.train) for t in tops.values()),
        zero_group_dims=int(sum(x['zero_span'] for x in pool)),trajectories=240,rows=len(bounds),nested=True))
    cfg.update(experiment='STEP4A_1',variants=DIR,local_radius_applies_only='B0',
               B1='0..1 group coordinates',B2='design including RC approved extensions mapped to original coordinates')
    (run/'experiment_config.yaml').write_text(yaml.safe_dump(cfg))
    for b,name in DIR.items():
        path=run/name
        (path/'batches').mkdir(parents=True,exist_ok=True)
        (path/'config.yaml').write_text(yaml.safe_dump(dict(cfg,active=b)))
        pd.DataFrame(bounds).query('boundary==@b').to_csv(path/'parameter_bounds.csv',index=False)
    return inp,jobs
