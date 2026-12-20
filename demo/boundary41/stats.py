"""Target-clustered comparisons and robust diagnostics."""
from boundary41.metrics import *
from itertools import combinations
from scipy.stats import binomtest

def read(run,name):
    return pd.concat([csv(run/v/(name+'.csv')) for v in DIR.values()],ignore_index=True)
def strata(x):
    return dict(Regular=x[x.category!='difficult'],Difficult=x[x.category=='difficult'],Full=x)
def summary(g):
    y=g.rmse
    return dict(n=len(g),mean=y.mean(),median=y.median(),core=g.core.mean(),weighted=g.weighted.mean(),
                pooled=rms(y.values),p90=y.quantile(.9),p95=y.quantile(.95),maximum=y.max(),worst=g.loc[y.idxmax(),'short'],
                mae=g.mae.mean(),max_abs=g.max_abs.max(),**{k:g[k].mean() for k in ['lf','100M_5G','5_10G','40_60G','60_100G']})
def rates(g):
    return {f'{v}_{s}':f((g.rmse<=v)&(g.core<=v)) for v in TH for s,f in [('n',np.sum),('rate',np.mean)]}

def anomalies(x):
    out=[]
    for scope,w in strata(x).items():
        rank=w.groupby(GROUP).rmse.mean().rank()
        for key,g in w.groupby(GROUP):
            y=g.rmse
            flag=g[['candidate_uid','target_uid','short',*GROUP,'rmse']].copy()
            flag['scope']=scope
            for label,z in [('raw',y),('log',np.log10(y.where(y>0)))]:
                q,m,u=z.quantile([.25,.5,.75])
                mad=(z-m).abs().median()
                flag[label+'_iqr']=z>u+1.5*(u-q)
                flag[label+'_mad']=(.67448975*(z-m)>3.5*mad)&(mad>0)
                flag[label+'_limit']=u+1.5*(u-q)
                flag[label+'_mad_limit']=m+3.5*mad/.67448975 if mad else np.nan
            flag['flag']=flag[['raw_iqr','raw_mad','log_iqr','log_mad']].any(axis=1)
            flag['share']=y**2/(y**2).sum()
            for v in [.1,.25,.5]: flag[f'share_ge_{v}']=flag.share>=v
            flag['loo_mean']=(y.sum()-y)/(len(y)-1)
            flag['influence']=y.mean()-flag.loo_mean
            flag['rank']=rank[key]
            flag['loo_rank']=[w[w.target_uid!=u].groupby(GROUP).rmse.mean().rank()[key] for u in g.target_uid]
            flag['rank_change']=flag.loo_rank!=flag['rank']
            out.append(flag)
    a=pd.concat(out)
    table('outlier_detection',a)
    table('outlier_contribution',a.sort_values('share',ascending=False))
    return a

def paired(a,b,meta,rng,boot,details,trajectory):
    cols=['target_uid']+(['start','init_uid'] if trajectory else [])
    a=a.sort_values(cols).reset_index(drop=True)
    b=b.sort_values(cols).reset_index(drop=True)
    assert a[cols].equals(b[cols])
    d=a.rmse-b.rmse
    z=pd.DataFrame(dict(**meta,target_uid=a.target_uid,short=a.short,old=a.rmse,new=b.rmse,
        improvement=d,relative=d/a.rmse,old_start=a.start,new_start=b.start,old_uid=a.init_uid,new_uid=b.init_uid,
        weighted_gain=a.weighted-b.weighted,win_changed=a.start!=b.start))
    agg={}
    for v in TH:
        p=(a.rmse<=v)&(a.core<=v)
        q=(b.rmse<=v)&(b.core<=v)
        for name,vec in [('lost',p&~q),('gained',q&~p)]:
            z[f'{name}_{v}']=vec
            agg[f'{name}_{v}']=int(vec.sum())
        n=int((p!=q).sum())
        agg[f'mcnemar_{v}']=binomtest(int((p&~q).sum()),n).pvalue if n else 1
    details.append(z)
    u=z.groupby('target_uid').improvement.mean().values
    ci=rng.choice(u,(10000,len(u))).mean(1)
    eps=1e-9
    boot.append(dict(**meta,n=len(z),targets=len(u),improved=(d>eps).sum(),worsened=(d<-eps).sum(),
        tied=(abs(d)<=eps).sum(),within_001=(abs(d)<=.001).sum(),gain=d.mean(),median=d.median(),
        relative=d.mean()/a.rmse.mean(),mean_relative=(d/a.rmse).mean(),p90=d.quantile(.9),
        max_gain=d.max(),best=a.short[d.idxmax()],min_gain=d.min(),worst=a.short[d.idxmin()],
        changed_slot=(a.start!=b.start).sum(),changed_uid=(a.init_uid!=b.init_uid).sum(),
        ci_low=np.quantile(ci,.025),ci_high=np.quantile(ci,.975),**agg))
def compare(y,x):
    rng=np.random.default_rng(42)
    boot=[]
    for level,w in [('trajectory',y),('candidate',x)]:
        details=[]
        for name,g in strata(w).items():
            groups={k:q for k,q in g.groupby(GROUP)}
            for method in METHODS:
                for a,b in [('B0','B1'),('B0','B2'),('B1','B2')]:
                    paired(groups[method,a],groups[method,b],dict(scope=name,level=level,method=method,comparison=b+'-'+a),
                        rng,boot,details,level=='trajectory')
            if level=='candidate':
                for b in DIR:
                    paired(groups[METHODS[0],b],groups[METHODS[1],b],dict(scope=name,level=level,method='NN vs Random',comparison=b),
                        rng,boot,details,False)
        table(level+'_paired_comparison',pd.concat(details))
    table('paired_bootstrap',boot)

def performance(x,anom):
    rows=[];top=[];success=[]
    scopes=strata(x)
    for s in SPECIAL: scopes['omit_'+s]=x[x.short!=s]
    scopes['omit_both']=x[~x.short.isin(SPECIAL)]
    flags=anom[(anom.scope=='Full')&anom.flag]
    scopes['omit_any_full_flag']=x[~x.target_uid.isin(flags.target_uid)]
    for name,w in scopes.items():
        for (m,b),g in w.groupby(GROUP):
            key=dict(scope=name,method=m,boundary=b)
            rows.append(dict(**key,**summary(g)))
            success.append(dict(**key,n=len(g),**rates(g)))
            for t,h in g.groupby('topology'):
                top.append(dict(**key,topology=t,**summary(h),**rates(h)))
        if name in strata(x):table(name.lower()+'_method_comparison',[a for a in rows if a['scope']==name])
    table('topology_comparison',top);table('predicted_success_rates',success)
    table('sensitivity_analysis',rows)
    table('difficult_cases',x[x.category=='difficult'])
    table('spectre_candidate_inventory',x[x.boundary!='B0'])

def diagnostics(run,y,x,p,h):
    keys=GROUP+['topology','field']
    b=read(run,'parameter_bounds')
    t=b.groupby(['topology','field','boundary']).agg(min_span=('span','min'),max_span=('span','max'),
        n_scales=('span','nunique'),xmin_count=('xmin','nunique'),xmax_count=('xmax','nunique')).reset_index()
    assert (t[t.boundary=='B2'][['xmin_count','xmax_count']]==1).all().all()
    assert (b.groupby(KEY+['field'])[['offset','span','z0']].nunique()==1).all().all()
    table('coordinate_scale_audit',t)
    fields=['initial_hit','ever','best_hit','final_hit','quant_hit','persistent','best_out',
        'radius_hit','config_hit','train_hit','global_hit','projection_rate','projected_steps','blocked_ratio']
    for name,cols in [('boundary_hit_statistics',fields),('persistent_boundary_gradients',[k for k in y if k.startswith('out_')])]:
        table(name,y.groupby(GROUP)[cols].mean().reset_index())
    stats=[]
    for key,g in y.groupby(GROUP):
        stats.append(dict(zip(GROUP,key),projected=g.projection_count.sum(),blocked=g.blocked.sum(),
            proposed=g.proposal.sum(),blocked_ratio=g.blocked.sum()/g.proposal.sum(),
            mean_per_clip=g.blocked.sum()/g.projection_count.sum(),
            rate=g.projection_count.sum()/(g.topology.map(TOPS).sum()*200)))
    table('projection_statistics',stats)
    agg=p.groupby(keys)
    s=agg[['coverage','si_coverage','low_rate','high_rate','ever_low','ever_high','persistent','radius_hit','projection_rate',
           'abs_move','relative','global_move','final','mean_abs_si_step','blocked']].mean()
    s['abs_relative']=p.relative.abs().groupby([p[k] for k in keys]).mean()
    s['abs_global']=p.global_move.abs().groupby([p[k] for k in keys]).mean()
    s['unit']=agg.unit.first();s['log']=agg.log.first()
    s['grad_max']=agg.grad_max.max()
    for q in [.05,.5,.95]:s[f'q{q}']=agg.final.quantile(q)
    s['grad_median']=[np.median(abs(h[(h.method==m)&(h.boundary==v)&(h.topology==t)]['grad_'+f])) for m,v,t,f in s.index]
    table('parameter_level_analysis',s.reset_index())
    support=[]; conv=[]
    multi=read(run,'multistart')
    table('multistart',multi)
    for bucket,w in [('all',y),('selected',x)]:
        for scope,sub in strata(w).items():
            for (m,v),g in sub.groupby(GROUP):
                key=dict(bucket=bucket,scope=scope,method=m,boundary=v,n=len(g))
                support.append(dict(**key,**g[['nearest','k5','k20','radius01','displacement']].mean().to_dict(),
                  **{k:int((g[k]>0).sum()) for k in ['beyond_group','beyond_group_train','beyond_train','existing','sparse','risk','beyond_default']}))
                conv.append(dict(**key,mean_best=g.best_iteration.mean(),median_best=g.best_iteration.median(),
                    end_gap=g.end_gap.mean(),late20=(g.last20>1e-9).sum(),late50=(g.last50>1e-9).mean(),
                    late20_gain=g.last20.mean(),late50_gain=g.last50.mean(),late20_over_001=(g.last20>.001).sum(),
                    **{f'{k}_{op}':getattr(g[k],op)() for k in g if k.startswith('first_') for op in ['count','median']}))
    table('training_support_analysis',support);table('convergence_analysis',conv)
    table('training_support_detail',y)
    table('iteration_summary',h.groupby(GROUP+['selected','iteration'])[['loss_db2','best_loss','full','core']].agg(['mean','median']).reset_index())
    table('budget_checkpoints',h[h.iteration.isin([0,10,25,50,100,150,180,200])][KEY+['boundary','iteration','loss_db2','best_loss','full','core','selected']])
    special=p[p.short.isin(SPECIAL)].merge(y[KEY+['boundary','rmse','lf','core','nearest','k20','risk']],on=KEY+['boundary'])
    table('path_special_analysis',special)
    table('path_trajectories',h[h.short.isin(SPECIAL)])

def release(y,p,h):
    keys=['target_uid','method','start','field']
    source=p[p.boundary=='B0'].set_index(keys)
    hist=h.set_index(['boundary','target_uid','method','start']).sort_index()
    by=y.set_index(['boundary','target_uid','method','start'])
    effects=[]
    for v in ['B1','B2']:
        other=p[p.boundary==v].set_index(keys)
        for key,r in source[source.persistent].iterrows():
            u,m,j,f=key
            t=other.loc[key]
            g=hist.loc[v,u,m,j]
            a=by.loc['B0',u,m,j]; b=by.loc[v,u,m,j]
            up=r.grad_final<0
            vals=g['si_'+f].values
            cross=vals>r.xmax*(1+1e-9) if up else vals<r.xmin*(1-1e-9)
            when=first(cross)
            gain=a.rmse-b.rmse
            effects.append(dict(zip(keys,key),boundary=v,topology=a.topology,upper=up,local=r.radius_hit,cross=cross.any(),
                 first_cross=when,loss_drop_after=g.loss_db2.iloc[int(when)]-g.loss_db2.iloc[int(when):].min() if cross.any() else np.nan,
                 quant_out=t.final>r.xmax*(1+1e-9) if up else t.final<r.xmin*(1-1e-9),new_hit=t.ever,still=t.persistent,
                 gain=gain,risk=b.risk,new_failure=max(a.core,a.rmse)<=.5<max(b.core,b.rmse)))
    table('released_parameters',effects)
    u=y.pivot(index=KEY,columns='boundary',values='rmse')
    z=y[y.boundary=='B0'].set_index(KEY)
    for v in ['B1','B2']:
        u['gain_'+v]=u.B0-u[v]
        u['result_'+v]=np.select([u['gain_'+v]>.001,u['gain_'+v]<-.001],['better','worse'],'within_001')
    table('released_trajectories',u.join(z[['ever','persistent','radius_hit']]).reset_index())

def main(run):
    y=read(run,'all_starts');x=y[y.selected]
    assert len(y)==720 and len(x)==240
    flags=anomalies(x)
    performance(x,flags)
    compare(y,x)
    p=read(run,'gradient_summary');h=read(run,'optimization_history')
    diagnostics(run,y,x,p,h)
    release(y,p,h)
    folder=run/'comparison';folder.mkdir(exist_ok=True)
    for name in ['paired_bootstrap','sensitivity_analysis','training_support_analysis','boundary_hit_statistics']:
        shutil.copyfile(TAB/(name+'.csv'),folder/(name+'.csv'))
    table('candidates',x)
if __name__=='__main__':main(ROOT/sys.argv[1])
