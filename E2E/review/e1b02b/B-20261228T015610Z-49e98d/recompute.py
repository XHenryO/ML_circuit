"""Offline read-only independent checks for the full E1-B-02 exports."""
from pathlib import Path
import pandas as pd
import numpy as np
import json,sys,hashlib,math
def verify(root):
    assert __debug__, 'do not use -O'
    paths=set()
    for line in (root/'checksums.sha256').read_text('utf8').splitlines():
        h,p=line.split('  ',1)
        assert p not in paths and (root/p).resolve().is_relative_to(root.resolve())
        paths.add(p)
        with (root/p).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
    def read(k,**kw):return pd.read_csv(root/(k+'.csv'),**kw)
    info=json.loads((root/'run_manifest.json').read_text('utf8'))
    assert info['profile']=='formal' and info['status']=='completed'
    if info['id'].startswith('A-'):
        a=read('state_space_validation')
        assert len(a)==a.uid.nunique()==20000 and a.stable.all() and (a.rho8<1).all()
        for k,c in [('coefficient_validation','relative'),('continuous_cascade_validation','worst_fc'),('common_time_validation','nrmse')]:
            x=read(k)
            assert len(x)==len(a) and set(x.uid)==set(a.uid) and x[c].max()<=1e-8
        t=read('pulse_tail_summary')
        assert len(t)==60000 and not t.duplicated(['uid','fc']).any()
        assert read('gradient_validation').query('step==1e-5').ok.all()
        f=read('freq_examples')
        assert np.hypot(f.direct_r-f.state_r,f.direct_i-f.state_i).max()<1e-8
        r=read('trace')
        assert np.max(abs(r.m3-r.fractional))<1e-8
        print(t.groupby(t.uid.str.split('|').str[0])[['L64','L4096','L16384']].max())
        print('PASS',info['id'],len(paths),'files',len(a),'UID')
        return
    d=read('designs')
    assert len(d)==d.uid.nunique()==2000 and d.numeric_op_pass.sum()==1472
    base=read('per_design_metrics',dtype={'series':str})
    keys=['uid','fc']
    for s in [8,16,32,64]:
        x=pd.concat([read(p.stem,usecols=keys+['seed','s','13_nrmse','P1_own_mse','P3_own_mse','13_own_sample']) for p in root.glob(f'per_seed_s{s}_*.csv')])
        assert set(x.uid)==set(d.uid) and not x.duplicated(keys+['seed']).any()
        assert len(x)==(18000 if s==8 else 6000) and set(x.fc)=={10,20,40}
        assert set(x.seed)==({42,43,44} if s==8 else {42}) and (x.s==s).all()
        for series in (['42','pooled'] if s==8 else ['42']):
            y=x if series=='pooled' else x[x.seed==42]
            u=base[(base.s==s)&(base.series==series)].set_index(keys).sort_index()
            y=y.assign(mse=abs(y.P1_own_mse-y.P3_own_mse)).groupby(keys).mean().sort_index()
            assert u.index.equals(y.index)
            for k in ['13_nrmse','mse','P1_own_mse','P3_own_mse']:np.testing.assert_allclose(u[k],y[k],atol=1e-11)
    summ=read('summaries')
    out=read('outlier_analysis')
    for (t,fc,m),g in out.groupby(['topology','fc','metric']):
        v=g.error.values
        np.testing.assert_allclose(g.sse_share,v**2/max(1e-30,sum(v**2)),atol=1e-12)
        np.testing.assert_allclose(g.mean_loo,(sum(v)-v)/(len(v)-1),atol=1e-12)
        row=summ[(summ.group=='Full')&(summ.metric==m)&(summ.topology==t)&(summ.fc==fc)].iloc[0]
        np.testing.assert_allclose([row['mean'],row['median'],row.p95,row.p99,row.worst],[v.mean(),*np.quantile(v,[.5,.95,.99]),v.max()],atol=1e-12)
    ranks=read('topk_regret',dtype={'series':str})
    def budget(v,k):
        r=pd.Series(v)
        lo,hi=r.rank(method='min').values,r.rank(method='max').values
        return np.clip((k-lo+1)/(hi-lo+1),0,1)
    groups=['topology','fc','s','series','pool','rule','metric']
    for (t,fc,s,r,pool,rule,m),q in ranks.groupby(groups):
        sub=base[(base.fc==fc)&(base.s==s)&(base.series==r)]
        if t!='All':sub=sub[sub.topology==t]
        if pool=='Pass':sub=sub[sub.numeric_op_pass]
        sign=-1 if m in ['ew','eh'] else 1
        v=sub['P1_'+rule+'_'+m].values*sign
        truth=sub['P3_own_'+m].values*sign
        for item in q.itertuples():
            k=item.count
            wp,wr=budget(v,k),budget(truth,k)
            assert abs(wp@wr/k-item.recall)<1e-9
            # Hypergeometric survival function of the minimum selected reference loss.
            fixed=truth[wp==1]
            tied=np.sort(truth[(wp>0)&(wp<1)])
            n=len(tied)
            take=k-len(fixed)
            sure=fixed.min(initial=np.inf)
            z=sure
            if n:
                z=sum(min(sure,tied[i])*(math.comb(n-i-1,take-1)/math.comb(n,take)) for i in range(n-take+1))
            assert abs(z-truth.min()-item.regret)<1e-8,(t,fc,m,k)
    for file in (root/'representative_cases').glob('*.csv'):
        x=pd.read_csv(file)
        if 'residual' in x:np.testing.assert_allclose(x.P1-x.P3,x.residual,atol=1e-11)
        if 'p3_im' in x:np.testing.assert_allclose(np.hypot(x.p3_re,x.p3_im),x.p3_abs,atol=1e-11)
    print('PASS',info['id'],len(paths),'files',len(d),'UID',len(ranks),'top-k',len(out),'influence rows')
if __name__=='__main__':verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)

