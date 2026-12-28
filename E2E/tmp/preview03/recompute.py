"""Standalone E1-B-03 review checks. Python 3.11+, numpy, pandas, scipy."""
from pathlib import Path
import hashlib,sys,math,json
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def slots(x,k):
    c=np.sort(x)[k-1]
    r=x<c
    return r+(x==c)*((k-r.sum())/sum(x==c))
def expect(x,y,k):
    w=slots(x,k)
    y0=y[w==1].min(initial=np.inf)
    t=np.sort(y[(w>0)&(w<1)])
    n=len(t)
    r=k-(w==1).sum()
    if not n:return y0
    return sum(min(y0,t[i])*(math.comb(n-1-i,r-1)/math.comb(n,r)) for i in range(n-r+1))
def run(p):
    if not __debug__:raise ValueError('assertions required')
    files=pd.read_csv(p/'FILES.csv')
    assert files.path.is_unique
    seen=set()
    for line in (p/'checksums.sha256').read_text('utf8').splitlines():
        v,name=line.split('  ',1)
        assert (p/name).resolve().is_relative_to(p.resolve()) and name not in seen
        assert digest(p/name)==v,name
        seen.add(name)
    assert seen==set(files.path)|{'FILES.csv'}
    for a in files.itertuples():assert (p/a.path).stat().st_size==a.size and digest(p/a.path)==a.sha256
    def load(k,**opt):return pd.read_csv(p/(k+'.csv'),float_precision='round_trip',**opt)
    design=load('designs')
    assert len(design)==design.uid.nunique()==2000 and design.numeric_op_pass.sum()==1472
    assert design.split.eq('test').all() and set(design.stage)=={'4A','4B'}
    def meta(k):return json.loads((p/(k+'.json')).read_text('utf8'))
    exp=meta('experiment_manifest')
    config=meta('resolved_config')
    reg=meta('model_registry')
    base=meta('benchmark_manifest')
    assert base['benchmark_id']==config['protocol']['baseline']
    assert digest(p/'designs.csv')==base['designs_sha']
    assert exp['config']==config['protocol'] and exp['communication']==config['system']
    pins=exp['pinned']
    for k in ['inputs.json','uid_audit.csv','input_audit.md','protocol.md','model_registry.json']:
        assert digest(p/k)==pins['docs/e1b03/'+k]
    assert digest(p/'recompute.py')==exp['review_code']['recompute.py']
    upstream=meta('inputs')
    for t,item in reg.items():
        assert item['registry']==config['protocol']['registry']
        assert item['sha256'] in upstream.values() and item['version']=='V2'
        assert item['run_id']==config['protocol']['model']+'_'+t+'_A4_s42'
        assert design.loc[design.topology==t,'numeric_op_pass'].sum()==config['protocol']['expected'][t][-1]
    audit=load('uid_audit')
    assert len(audit)==audit.uid.nunique()==20000
    assert set(design.uid)==set(audit.query("split=='test'").uid)
    assert audit.set_index('uid').loc[design.uid,'numeric_op_pass'].tolist()==design.numeric_op_pass.tolist()
    v=load('state_space_validation')
    assert len(v)==v.uid.nunique()==20000 and v.stable.all() and v.rho.max()<1
    assert max(v.step_err.max(),v.joint_err.max(),v.grid.max())<=1e-8
    assert set(v.uid)==set(audit.uid) and (v.joint==v.ctle+2).all()
    for name,cols,rows in [('coefficient_validation',['max_abs','polynomial','state','coeff','cuda64'],20000),
        ('sps_convergence',['block','closure','s8_s64'],129),('historical_replay',['receiver','wave'],12),('extraction',['downsample','cal'],12)]:
        a=load(name)
        assert len(a)==rows and np.isfinite(a[cols]).all().all() and a[cols].max().max()<=1e-8
    keys=['uid','fc','s']
    metrics=['mse','eh','ew','isi','ber']
    cols=[name+'_'+cal+'_'+k for name in ['AC','V1','V2'] for cal in ['own','cal'] for k in metrics]
    parts=[]
    for path in sorted((p/'per_seed_metrics').glob('g*.csv')):
        d=pd.read_csv(path,usecols=keys+['seed','V1_AC_wave','V2_AC_wave']+cols,float_precision='round_trip')
        assert len(d)==6000 and set(d.uid)==set(design.uid) and set(d.fc)=={10,20,40}
        parts.append(d)
    df=pd.concat(parts,ignore_index=True)
    assert len(df)==48000 and not df.duplicated(keys+['seed']).any()
    assert set(map(tuple,df[['s','seed']].drop_duplicates().values))=={(s,k) for s in (8,64) for k in (42,43,44)}|{(16,42),(32,42)}
    for v in ['V1','V2']:
        df[v+'_wave']=df[v+'_AC_wave']
        for k in metrics:df[v+'_'+k]=abs(df[v+'_own_'+k]-df['AC_own_'+k])
    mean=df.groupby(keys).mean(numeric_only=True)
    z=pd.concat([load('per_design_metrics/g'+str(s)) for s in [8,16,32,64]]).set_index(keys).sort_index()
    assert len(z)==24000 and z.index.equals(mean.index)
    for k in cols+[v+'_'+k for v in ['V1','V2'] for k in metrics+['wave']]:
        np.testing.assert_allclose(z[k],mean[k],atol=1e-11,rtol=1e-10)
    h=z.reset_index()
    h=h[h.numeric_op_pass]
    assert len(h)==1472*12
    out=load('outlier_pass')
    for _,g in out.groupby(['topology','fc','metric']):
        for v in ['V1','V2']:
            q=g[v].values
            np.testing.assert_allclose(g[v+'_loo'],(sum(q)-q)/(len(q)-1),atol=1e-11)
            np.testing.assert_allclose(g[v+'_share'],q*q/max(1e-30,q@q),atol=1e-11)
    comp=load('v1_v2_comparison')
    for a in comp.itertuples():
        d=out[(out.metric==a.metric)&(out.topology==a.topology)&(out.fc==a.fc)]
        assert len(d)==a.n and abs(a.delta-d.delta.mean())<1e-10
    rank=load('ranking_metrics')
    top=load('topk')
    rr=0
    rcols=['fc','s','seed','scope','version','rule','metric']
    q=rank.set_index(rcols)
    for tags,part in top.groupby(rcols):
        fc,s,seed,scope,name,rule,m=tags
        d=h[(h.fc==fc)&(h.s==s)] if not seed else df[(df.fc==fc)&(df.s==s)&(df.seed==seed)].merge(design[design.numeric_op_pass][['uid','topology']])
        if scope!='All':d=d[d.topology==scope]
        sign=-1 if m in ('ew','eh') else 1
        x=d[name+'_'+rule+'_'+m].values*sign
        y=d['AC_own_'+m].values*sign
        row=q.loc[tags]
        assert len(x)==row.n
        if m=='mse' and seed==0:
            assert abs(spearmanr(x,y).statistic-row.spearman)<1e-9
            assert abs(slots(x,1)@slots(y,1)-row.top1)<1e-10
            rr+=1
        for a in part.itertuples():
            k=int(a.slots)
            assert abs(slots(x,k)@slots(y,k)/k-a.recall)<1e-9,(tags,k)
            assert abs(expect(x,y,k)-y.min()-a.regret)<1e-8,(tags,k)
    fine=load('per_seed128')
    sel=load('shortlist')
    assert len(fine)==3*len(sel) and not fine.duplicated(['uid','fc','seed']).any()
    assert sel[sel.in_pool].numeric_op_pass.all()
    assert set(zip(fine.uid,fine.fc))==set(zip(sel.uid,sel.fc))
    grad=load('gradient_validation')
    assert grad.uid.nunique()==48 and len(grad)==17280
    assert (grad.ok==((grad.absolute<=1e-8)|(grad.scaled<=1e-4))).all()
    assert load('gradient_forward')[['wave','cal','objective']].max().max()<=1e-8
    assert set(fine.seed)=={42,43,44} and fine.s.eq(128).all()
    picks=load('best_candidates').query("scope=='All' and seed==0 and version!='AC'")
    assert set(zip(picks.uid,picks.fc))<=set(zip(sel[sel.in_pool].uid,sel[sel.in_pool].fc))
    assert not grad.duplicated(['uid','fc','direction','step','objective']).any()
    np.testing.assert_allclose(abs(grad.ad-grad.fd),grad.absolute,atol=1e-13,rtol=1e-7)
    m=load('gradient_direction_validation')
    for a,b in [('grad','model'),('grad','ac'),('model','ac')]:
        assert (m[a+'_'+b]==(m[a]*m[b]>0)).all()
    assert set(m.uid)|set(m.neighbor)<=set(h.uid)
    assert np.isfinite(grad[['ad','fd','cosine','absolute','scaled']]).all().all()
    checks=load('acceptance')
    assert len(checks)==12
    for a in checks.itertuples():
        b=q.loc[a.fc,64,0,a.topology,'V2','cal','mse']
        assert abs(b.pred_rank-a.picked)<1e-8 and abs(b.regret-a.regret)<1e-9
    assert len(load('dense_grid'))>=8
    for a in load('band_ranking').query("metric=='mse'").itertuples():
        v=load('reference_sensitivity')
        y=v[v.fc==a.fc].groupby('uid')[a.band+'_mse'].mean()
        d=sel.query('in_pool and fc==@a.fc')
        y=y.loc[d.uid]
        x=fine[fine.fc==a.fc].groupby('uid')[a.version+'_cal_mse'].mean().loc[d.uid]
        assert y.idxmin()==a.best_uid and x.idxmin()==a.selected and abs(y.min()-a.best_loss)<1e-10
    print('PASS',len(seen),'signatures',len(df),'main',len(fine),'128 SPS',rr,'MSE rankings',len(top),'Top-K',len(grad),'gradient rows')
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)

