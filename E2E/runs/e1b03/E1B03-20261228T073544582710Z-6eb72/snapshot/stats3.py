"""Paired UID statistics. Seed aggregation precedes population inferences."""
from .common import *
from scipy.stats import rankdata
KEY=['uid','fc','s']
RX=['V1','V2','F1','F2','AC']
MET=['mse','eh','ew','isi','ber']
ERR=['wave','sample','mse','eh','ew','isi','ber','time','ser','main','pre','post','drift','peak','peak_ui','tail4096']
def get(d):
    return pd.concat([csv(q) for q in sorted((d/'B/chunks').glob('*.csv'))],ignore_index=True)
def quant(v):
    q=np.quantile(v,[.5,.9,.95,.99,1])
    return dict(n=len(v),mean=v.mean(),median=q[0],p90=q[1],p95=q[2],p99=q[3],worst=q[4])
def flag(x):
    l,m,h=np.quantile(x,[.25,.5,.75])
    return x>h+1.5*(h-l),x>m+3.5*np.median(abs(x-m))/.67448975
def bootstrap(x,rng):
    n,k=x.shape
    res=[]
    for i in range(0,K['bootstrap'],200):
        w=rng.multinomial(n,np.full(n,1/n),size=200)
        res.append(w@x/n)
    return np.quantile(np.vstack(res),[.025,.975],axis=0)

def group(data):
    t=designs()[['uid','sample_id','topology','numeric_op_pass','difficulty','stage','drop_v','sampling_group']]
    v=data[KEY+['seed']+[f'{p}_{m}_{k}' for p in RX for m in ['own','cal'] for k in MET]].copy()
    vec={}
    for name in ['V1','V2','F1','F2']:
        for k in ERR:
            q=name+'_AC_'
            if k=='wave':x=data[q+'wave']
            elif k=='sample':x=data[q+'own_sample']
            else:
                suffix=('_' if k in ['peak','peak_ui','drift'] else '_own_')+k
                x=abs(data[name+suffix]-data['AC'+suffix])
            vec[name+'_'+k]=x
        for mode in ['shared','fixed']:
            vec[name+'_'+mode+'_sample']=data[name+'_AC_'+mode+'_sample']
            for key0 in MET:vec[name+'_'+mode+'_'+key0]=abs(data[name+'_'+mode+'_'+key0]-data['AC_'+mode+'_'+key0])
    for k in ['V1_F1_wave','V2_F2_wave','V1_V2_wave','V1_AC_own_disagree','V2_AC_own_disagree']:vec[k]=data[k]
    v=pd.concat([v,pd.DataFrame(vec)],axis=1)
    pooled=v.groupby(KEY,as_index=False).mean()
    pooled['seed']=0
    return pd.concat([pooled,v],ignore_index=True).merge(t,on='uid',validate='many_to_one')
def analysis(d,folder):
    obs=d[(d.seed==0)&(d.s==64)]
    sums=[];flagged=[];boot=[]
    rng=np.random.default_rng(K['random'])
    for (top,fc),q in obs.groupby(['topology','fc']):
        for scope,u in [('all',q),('pass',q[q.numeric_op_pass]),('fail',q[~q.numeric_op_pass])]:
            if len(u)<2:continue
            tag=dict(topology=top,fc=fc,pool=scope)
            for m in ERR:
                out=u[['uid','sample_id','difficulty','numeric_op_pass']].copy()
                out=out.assign(**tag,metric=m)
                union=np.zeros(len(u),bool)
                for v in ['V1','V2']:
                    x=u[v+'_'+m].values
                    i,j=flag(x)
                    union|=i|j
                    out[v]=x
                    out[v+'_iqr']=i
                    out[v+'_mad']=j
                    out[v+'_share']=x**2/max(x@x,1e-30)
                    out[v+'_loo']=(x.sum()-x)/(len(x)-1)
                out['union']=union
                out['delta']=out.V2-out.V1
                out['rank_v2']=rankdata(-out.V2,method='min')
                flagged.append(out)
            if scope=='fail':continue
            for difficulty,g in [('Full',u),*list(u.groupby('difficulty'))]:
                if len(g)<2:continue
                for name in ['V1','V2','F1','F2']:
                    for m in ERR:
                        sums.append(dict(**tag,difficulty=difficulty,version=name,metric=m,**quant(g[name+'_'+m].values)))
            if scope=='pass':
                diffs=np.stack([(u['V2_'+m]-u['V1_'+m]).values for m in ERR],axis=1)
                low,high=bootstrap(diffs,rng)
                for j,m in enumerate(ERR):
                    boot.append(dict(**tag,metric=m,delta=diffs[:,j].mean(),low=low[j],high=high[j],
                        improved=(diffs[:,j]<0).sum(),degraded=(diffs[:,j]>0).sum(),n=len(u),replicates=K['bootstrap']))
    flags=pd.concat(flagged)
    keys=['topology','fc','pool','metric']
    flags['uid_slots']=1
    reduced=[]
    for mask,k in [(np.ones(len(flags),bool),'all'),(~flags.union,'outside_union')]:
        reduced.append(flags.loc[mask].groupby(keys).agg(dict(V1='mean',V2='mean',delta='mean',uid_slots='sum')).reset_index().assign(scope=k))
    save(pd.concat(reduced),folder/'sensitivity_outliers.csv')
    save(flags[flags.rank_v2<=5],folder/'worst_samples.csv')
    for pool,g in flags.groupby('pool'):save(g,folder/f'outlier_{pool}.csv')
    save(boot,folder/'v1_v2_comparison.csv')
    save(sums,folder/'summary_regular_difficult_full.csv')
    avg=[]
    for scope,x in [('all',d),('pass',d[d.numeric_op_pass]),('fail',d[~d.numeric_op_pass])]:
        for by in [['topology'],['fc'],['topology','fc'],[]]:
            avg.append(x.groupby(by+['s','seed'])[[k for k in d if k.startswith(('V1_','V2_','F1_','F2_')) and 'cal_' not in k and 'own_' not in k]].mean().reset_index().assign(pool=scope))
    save(pd.concat(avg),folder/'communication_summary.csv')

def cases(d,folder):
    obs=d[(d.seed==0)&(d.s==64)].copy()
    fq=csv(folder.parent/'B/frequency.csv')
    reasons=[];corr=[]
    for (t,fc),g in obs.groupby(['topology','fc']):
        def add(row,label):reasons.append(dict(topology=t,fc=fc,uid=row.uid,reason=label))
        for _,u in g[g.sample_id.isin(K['historical'])].iterrows():add(u,'historical')
        for v in ['V1','V2']:
            q=g.merge(fq[fq.version==v],on='uid')
            q['weighted']=q['weighted'+str(fc)]
            features=['mag','phase','complex','band1','band10','band40','slope','gd','weighted','damping','slow_ui']
            for method in ['pearson','spearman']:
                for key0,rows in q[features+[v+'_'+k for k in ERR]].corr(method=method).loc[features].iterrows():
                    for k in ERR:corr.append(dict(topology=t,fc=fc,version=v,method=method,freq=key0,metric=k,value=rows[v+'_'+k]))
        for z,label in [(q,'all'),(q[q.numeric_op_pass],'pass')]:
            if not len(z):continue
            for k in ['wave','time','eh','ew','mse']:add(z.loc[z['V2_'+k].idxmax()],label+'_worst_'+k)
            delta=z.V2_wave-z.V1_wave
            add(z.loc[delta.idxmax()],label+'_degrade')
            add(z.loc[delta.idxmin()],label+'_improve')
            gap=z.V2_mse.rank()-z.complex.rank()
            add(z.loc[gap.idxmax()],label+'_small_freq_large_system')
            add(z.loc[gap.idxmin()],label+'_large_freq_small_system')
            if label=='pass':
                y=z.AC_own_mse.rank()
                dr=abs(z.V2_cal_mse.rank()-y)-abs(z.V1_cal_mse.rank()-y)
                add(z.loc[dr.idxmax()],'rank_degrade')
                add(z.loc[dr.idxmin()],'rank_improve')
    save(corr,folder/'frequency_system_correlation.csv')
    ids=pd.DataFrame(reasons).groupby(['uid','fc']).reason.agg('|'.join).reset_index()
    save(ids.merge(obs,on=['uid','fc']),folder/'special_cases.csv')

def execute(folder,smoke):
    src=folder.parent/'B'
    for p in (src/'chunks').glob('*.json'):
        check(p.with_suffix('.csv'),read(p)['hash'])
    data=get(folder.parent)
    assert not data.duplicated(KEY+['seed']).any() and np.isfinite(data.select_dtypes('number')).all().all()
    if not smoke:
        assert len(data)==48000 and set(data.uid)==set(designs().uid)
        assert data.groupby(['seed','s','fc']).size().eq(2000).all()
    for (s,seed),g in data.groupby(['s','seed']):
        save(g,folder/'per_seed_metrics'/f'g{s}_{seed}.csv')
    perf=[]
    for (s,seed),g in data.groupby(['s','seed']):
        perf.append(dict(s=s,seed=seed,n=len(g),rx_ms=g.rx_seconds.median()*1000,**read(src/'device.json')))
    save(perf,folder/'performance_benchmark.csv')
    d=group(data)
    tables=[]
    for v in ['V1','V2','F1','F2']:
        for mode in ['fixed','shared','own']:
            z=pd.DataFrame(dict(s=data.s,seed=data.seed,fc=data.fc,topology=data.uid.str.split('|').str[0],
                model=data[v+'_'+mode+'_open'],truth=data['AC_'+mode+'_open']))
            tables.append(z.value_counts().reset_index().assign(version=v,mode=mode))
    save(pd.concat(tables),folder/'eye_confusion.csv')
    del data
    for s,g in d[d.seed==0].groupby('s'):save(g,folder/'per_design_metrics'/f'g{s}.csv')
    analysis(d,folder)
    cases(d,folder)

