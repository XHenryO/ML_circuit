"""Standalone audit, requires only this directory + Python 3.11+, numpy, pandas, torch.
Pass --abc /path/to/dataset_4abc to additionally check all 38000 V3 AC labels."""
import sys,os,hashlib,json,argparse
sys.dont_write_bytecode=True
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd,torch
torch.set_num_threads(2)
Q=Path(__file__).resolve().parent
sys.path.insert(0,str(Q/'selected_models'))
def sha(p):
    with p.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def read(p):return json.loads((Q/p).read_bytes())
def csv(p):return pd.read_csv(Q/p,low_memory=False,float_precision='round_trip')
def chk(x,y,atol=2e-10):np.testing.assert_allclose(x,y,rtol=1e-8,atol=atol)
def dataset(t,k,b,kind='per_sample_metrics'):
    with np.load(Q/kind/t/(k+'.npz')) as v:
        assert np.array_equal(b.uid,v['uid'])
        return pd.DataFrame(v['data'],columns=v['names'])
def errors(y,x,f,w):
    def rms(z):return np.sqrt(np.mean(z*z,axis=1))
    def c(a,b):return 100*np.linalg.norm(a-b,axis=1)/np.linalg.norm(b,axis=1)
    def gd(h):return -np.gradient(np.unwrap(np.angle(h),axis=1),f*2*np.pi,axis=1,edge_order=2)*1e12
    ok=(f>=1e9)&(f<=6e10)
    for k,z in [('mag_rmse',rms(20*np.log10(abs(y)/abs(x)))),('phase_rmse',rms(np.angle(y*x.conj(),deg=True))),('delay_rmse',rms(gd(y)-gd(x))),('complex_pct',c(y,x)),('link_complex_pct',c(y[:,ok],x[:,ok]))]:
        chk(z,w[k],2e-6 if k=='delay_rmse' else 1e-9)
def main():
    if not __debug__:raise RuntimeError('assertions required')
    opts=argparse.ArgumentParser()
    opts.add_argument('--abc',type=Path)
    cfg=opts.parse_args()
    hashes=(Q/'checksums.sha256').read_text('utf8').splitlines()
    for row in hashes:
        h,k=row.split('  ',1)
        assert sha(Q/k)==h,k
    print('files',len(hashes),flush=True)
    from api_v3 import load_model
    split=csv('split_manifest.csv')
    assert len(split)==38000 and split.uid.is_unique and split.duplicate_group.is_unique
    hold=read('frozen.json')
    assert sha(Q/'split_manifest.csv')==hold['manifest']
    for k,v in hold['files'].items():assert sha(Q/k)==v
    summary=csv('scaling_summary.csv')
    results=csv('evaluation_map.csv')
    reg=csv('experiment_registry.csv')
    assert reg.set_index('model_id',verify_integrity=True).sort_index().equals(results[reg.columns].set_index('model_id',verify_integrity=True).sort_index())
    compare=csv('bootstrap_comparison.csv')
    tails=csv('outlier_summary.csv')
    chosen=csv('validation_selection.csv')
    rr=csv('representative_index.csv')
    metrics=['mag_rmse','phase_rmse','complex_pct','delay_rmse','link_complex_pct','link_delay_rmse','high_complex_pct','core_complex_pct']
    reps=np.load(Q/'representative_responses.npz')
    f=reps['frequency_hz']
    assert len(f)==1201 and len(reps.files)==len(rr)+2
    for t,e in results.groupby('topology'):
        b=split[split.topology==t].reset_index(drop=True)
        assert b.split.value_counts().to_dict()==dict(train=7600,val=950,test=950)
        assert b.stage.value_counts().to_dict()=={'4A':1000,'4B':4000,'4C':4500}
        assert b[b.domain=='AB'].split.value_counts().to_dict()==dict(train=4000,val=500,test=500)
        assert b.G2.equals((b.domain=='AB')&(b.split=='train')) and b.G4.equals(b.split=='train')
        assert b.G5_7600.equals(b.G4)
        for seed in ['42','43','44']:
            for code in ['G5_4000_s','G5_5800_s','G3_s']:
                z=b[code+seed];assert (z<=b.G4).all() and z.sum()==(4000 if '4000' in code else 5800)
            assert (b.shared_OP<=b['G5_4000_s'+seed]).all() and (b['G5_4000_s'+seed]<=b['G5_5800_s'+seed]).all()
            assert (b.G2<=b['G3_s'+seed]).all()
        for group,h in chosen[chosen.topology==t].groupby('group'):
            trace=csv('histories/'+t+'/'+group+'.csv').iloc[1:]
            assert (np.diff(trace.train_L_total)<=0).all()
            for row in h.itertuples():
                prefix=row.protocol+'_'
                ok=trace[trace[prefix+'mag']<=row.guard*row.mag0]
                assert len(ok)==row.eligible
                pool=ok if len(ok) else trace
                key=pool.sort_values([prefix+s for s in ['link_pass','phase_pass','p95','p99','worst']]+['epoch']).iloc[0]
                assert row.epoch==key.epoch
                if row.guard==1.1:
                    v=e[e.key==group+'_'+row.protocol].iloc[0]
                    assert v.epoch==row.epoch and bool(len(ok))==v.qualified
        m=e.set_index('key')
        assert m.loc['G2_P1','theta_sha']==m.loc['G1','theta_sha']
        rid=m.loc['G4_P2','model_id']
        ent=read('selected_models/registry.json')[rid]
        theta=np.array(read('selected_models/'+ent['file'])['theta'])
        assert hashlib.sha256(theta.tobytes()).hexdigest()==m.loc['G4_P2','theta_sha']
        order=ent['order']
        predict=load_model(t,'V3',rid)
        z=rr[rr.topology==t]
        ix=pd.Index(b.uid).get_indexer(z.uid)
        assert (ix>=0).all() and np.array_equal(b.sample_id.iloc[ix],z.sample_id)
        curves=np.stack([reps[k] for k in z.sample_id])
        chk(predict(b[order].values[ix],f)['H_complex'].numpy(),curves[:,3])
        values={};uids={}
        for alias,group in e.groupby('alias'):
            a=dataset(t,alias,b)
            p=dataset(t,alias,b,'pole_zero_metrics')
            poles=p[[k for k in p if k.startswith('p') and k.endswith('_real')]]
            assert (poles.values<0).all() and (p.tau_s>0).all() and p.strictly_proper.all()
            chk(poles.max(axis=1),p.pole_real_max)
            chk(-56e9/poles.max(axis=1),p.decay_ui)
            chk(100*np.sqrt(a.complex_sse/a.reference_energy),a.complex_pct)
            chk(a.amplitude_sse+a.phase_sse,a.complex_sse)
            for k in group.key:values[k]=a[metrics].to_numpy()
            for j,k in enumerate(['G0','G1','G4_P2']):
                if m.loc[k,'alias']==alias:errors(curves[:,j+1],curves[:,0],f,a.iloc[ix])
            if alias==m.loc['G4_P2','alias'] and cfg.abc:
                with np.load(cfg.abc/t/'ac_response.npz') as ac:
                    assert np.array_equal(ac['sample_ids'],b.uid)
                    ref=ac['H_real']+1j*ac['H_imag']
                    chk(ac['frequency'],f);chk(ref[ix],curves[:,0])
                    for j in range(0,len(b),250):
                        sl=slice(j,j+250)
                        pred=predict(b[order].values[sl],f)
                        errors(pred['H_complex'].numpy(),ref[sl],f,a.iloc[sl])
                        for den in pred['denominator_coefficients'].numpy():
                            assert (np.roots(den[::-1]).real<0).all()
                    del ref
            for scope in ['AB','C','ABC']:
                for op in ['All','Pass']:
                    ids=np.flatnonzero((b.split=='test')&((scope=='ABC')|(b.domain==scope))&((op=='All')|b.numeric_op_pass))
                    uids[scope,op]=ids
                    y=a[metrics].values[ids]
                    expect=np.array([y.mean(0),y.std(0),*np.quantile(y,[.5,.9,.95,.99,1],axis=0)]).T
                    if op=='All':
                        v=tails[(tails.topology==t)&(tails.alias==alias)&(tails.scope==scope)].set_index('metric').loc[metrics]
                        l,mid,h=np.quantile(y,[.25,.5,.75],axis=0)
                        bad=(y>h+1.5*(h-l))|(y>mid+3.5*np.median(abs(y-mid),axis=0)/.6744897501960817)
                        chk(v.union,bad.sum(0));chk(v.top1,(y**2).max(0)/(y**2).sum(0))
                        chk(v.loo_worst,(y.sum(0)-y.max(0))/(len(y)-1))
                    for k in group.key:
                        v=summary[(summary.topology==t)&(summary.model==k)&(summary.scope==scope)&(summary.op==op)].set_index('metric').loc[metrics]
                        assert (v.n==len(ids)).all()
                        chk(v['mean std median p90 p95 p99 worst'.split()],expect)
        for (dom,op,seed),rows in compare[compare.topology==t].groupby(['scope','op','rng']):
            ids=uids[dom,op];n=len(ids)
            rng=np.random.default_rng(seed)
            w=np.empty((10000,n))
            for j in range(0,10000,250):
                boot=rng.integers(0,n,(250,n),dtype=np.int32)
                w[j:j+250]=np.stack([np.bincount(q,minlength=n) for q in boot])/n
            cache={}
            for k,v in values.items():
                if m.loc[k,'alias'] not in cache:cache[m.loc[k,'alias']]=w@v[ids]
                cache[k]=cache[m.loc[k,'alias']]
            for (pr,old,new,s),pair in rows.groupby(['protocol','before','after','seed']):
                def get(g):
                    if g in ('G0','G1'):return cache[g]
                    if g+'_'+pr in cache:return cache[g+'_'+pr]
                    seeds=['42','43','44'] if s=='mean' else [s]
                    return np.mean([cache[g+'_s'+i+'_'+pr] for i in seeds],axis=0)
                chk(pair.set_index('metric').loc[metrics,['ci_low','ci_high']],np.percentile(get(new)-get(old),[2.5,97.5],axis=0).T)
        print(t,'PASS',len(b),'UID',len(z),'representatives',flush=True)
    print('PASS',len(compare),'paired intervals',len(chosen),'selections',len(summary),'aggregate rows',len(rr),'curves','raw V3',bool(cfg.abc))
if __name__=='__main__':main()

