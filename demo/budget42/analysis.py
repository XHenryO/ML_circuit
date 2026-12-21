"""Paired target inference, influence and condition tables."""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from budget42.run import (B, T, METHODS, TOPS, ROOT, REF, DIR, REPORT, csv, sha, ensure,
                          write, jread)
from boundary41.metrics import TH
from budget42.metrics import BANDS

TAB=REPORT/"tables"
CASES=REPORT/"cases"
ORDER=["Regular","Difficult","Full"]
KEY=["method","boundary","budget"]
INTERVALS=[(200,500),(500,1000),(1000,2000),(200,2000)]
FOCUS=["MP_4A_000767","PATH_4C_D_001218","RC_4C_D_001651","IND_4C_D_001279","IND_4C_D_001463","MP_4B_001379"]
EPS=.001


def table(name,rows):
    pd.DataFrame(rows).to_csv(TAB/(name+".csv"),index=False)


def sets_for(df):
    return {"Regular":set(df.loc[df.category!="difficult","target_uid"]),
            "Difficult":set(df.loc[df.category=="difficult","target_uid"]),"Full":set(df.target_uid)}


def screen(frame):
    scopes=sets_for(frame)
    flags=[]
    ranks=[]
    for label,uids in scopes.items():
        p=frame[frame.target_uid.isin(uids)]
        for metric in ["rmse","core","weighted"]:
            z=p.pivot(index="target_uid",columns=KEY,values=metric)
            n=len(z)
            loo=(z.sum()-z)/(n-1)
            before=z.mean().rank(method="min")
            after=loo.rank(axis=1,method="min")
            for key,s in z.items():
                base=dict(scope=label,metric=metric,method=key[0],boundary=key[1],budget=key[2])
                share=s**2/(s**2).sum()
                diag={}
                for prefix,x in [("raw",s),("log",np.log10(s))]:
                    q1,med,q3=np.quantile(x,[.25,.5,.75])
                    mad=np.median(abs(x-med))
                    cutoff=q3+1.5*(q3-q1)
                    diag.update({prefix+"_value":x,prefix+"_q1":q1,prefix+"_q3":q3,prefix+"_median":med,
                       prefix+"_iqr_cutoff":cutoff,prefix+"_mad":mad,prefix+"_iqr_flag":x>cutoff,
                       prefix+"_mad_flag":(.67448975*(x-med)>3.5*mad)&(mad>0)})
                flags.append(pd.DataFrame(dict(**base,target_uid=s.index,share_pct=100*share,attention=share>=.1,
                          severe=share>=.25,dominant=share>=.5,mean=s.mean(),loo=loo[key],
                          influence=s.mean()-loo[key],pooled=np.sqrt((s*s).mean()),
                          loo_pooled=np.sqrt(((s*s).sum()-s*s)/(n-1)),rank=before[key],
                          loo_rank=after[key],**diag)))
            for uid in z.index:
                ranks.append(dict(scope=label,metric=metric,target_uid=uid,any_change=(before!=after.loc[uid]).any(),
                          best=str(z.mean().idxmin()),best_without=str(loo.loc[uid].idxmin()),
                          top_changed=z.mean().idxmin()!=loo.loc[uid].idxmin()))
    flags=pd.concat(flags,ignore_index=True)
    table("influence",flags)
    table("rank_sensitivity",ranks)
    severe=flags[(flags.metric=="rmse")&flags.severe]
    prior=[next(u for u in scopes["Full"] if u.endswith("|"+s)) for s in FOCUS[:3]]
    excluded=set(severe[severe.scope=="Full"].target_uid)
    scopes.update(B38=scopes["Full"]-set(prior[:2]),C37=scopes["Full"]-set(prior),
           D_clean=scopes["Full"]-excluded,AllClean=scopes["Full"]-set(severe.target_uid),
           RegularClean=scopes["Regular"]-set(severe.target_uid))
    ensure([len(scopes[v]) for v in ORDER+["B38","C37"]]==[32,8,40,38,37],"fixed membership")
    all_metrics=set(flags[flags.severe].target_uid)
    scopes["AnyMetricClean"]=scopes["Full"]-all_metrics
    scopes["RegularAnyClean"]=scopes["Regular"]-all_metrics
    table("membership",[dict(scope=k,target_uid=u,short=u.split("|")[-1],included=u in v,n=len(v)) for k,v in scopes.items()
             for u in sorted(scopes["Full"])])
    return scopes,sorted(set(FOCUS)|{u.split("|")[-1] for u in flags[flags.severe].target_uid})


def subsets(scopes,frame):
    for scope,uids in scopes.items():
        p=frame[frame.target_uid.isin(uids)]
        if not len(p):
            continue
        yield scope,"All",p
        if scope in ORDER or scope=="D_clean":
            for t,g in p.groupby("topology"):
                yield scope,t,g


def threshold(x,band,v):
    return (np.maximum(x.rmse,x.core) if band=="both" else x[band])<=v


def summaries(scopes,frame,starts,dev,snap):
    stats,rates,walls,thresholds,tail=[],[],[],[],[]
    for level,source in [("winner",frame),("start",starts)]:
        for scope,t,p in subsets(scopes,source):
            for keys,x in p.groupby(KEY):
                base=dict(level=level,scope=scope,topology=t,**dict(zip(KEY,keys)),n=len(x))
                info=dict(**base)
                for f in ["rmse","weighted","mae","max_abs",*BANDS,"displacement","nearest","k5","k20",
                          "sparse","risk","ever","persistent","instant_hit","best_hit","quant_hit","projection_rate",
                          "blocked_ratio","projected_steps","rmse_std","rmse_range","pair_response","pair_param",
                          "instant_rmse","continuous_rmse","continuous_core","quantization_db","quantization_db2",
                          "best_iteration","best_fraction","best_at_end","seconds","end_gap","last200_std","last200_up",
                          "last20","last50","last100","last200"]:
                    info[f]=x[f].mean()
                for f in ["rmse","core","weighted","best_iteration"]:
                    for k,v in zip(["median","p90","p95","max"],np.quantile(x[f],[.5,.9,.95,1])):
                        info[f+"_"+k]=v
                for f in ["beyond_group","beyond_group_train","beyond_train","beyond_default"]:
                    info[f]=(x[f]>0).mean()
                info.update(peak_abs=x.max_abs.max(),pooled=np.sqrt((x.rmse**2).mean()),
                     core_pooled=np.sqrt((x.core**2).mean()),blocked_global=x.blocked.sum()/x.proposal.sum(),
                     risk_n=int(x.risk.sum()),hit_n=int(x.quant_hit.sum()),end_n=int(x.best_at_end.sum()),
                     q_worse_n=int((x.quantization_db2>0).sum()),end_gap_001_n=int((x.end_gap>.001).sum()))
                stats.append(info)
                for v in TH:
                    for band in ["rmse","core","both"]:
                        ok=threshold(x,band,v)
                        rates.append(dict(**base,band=band,threshold_db=v,passed=int(ok.sum()),pct=100*ok.mean(),
                                          flagged_pass=int((ok&x.risk).sum())))
                    first=x[f"first_{v}"]
                    thresholds.append(dict(**base,threshold_db=v,ever=first.notna().sum(),first_median=first.dropna().median(),
                            retained=x[f"retained_{v}"].sum(),stable_median=x[f"stable_from_{v}"].dropna().median()))
                for w in [20,50,100,200]:
                    u=x["last"+str(w)]
                    tail.append(dict(**base,window=w,mean_best_drop_db2=u.mean(),median_drop=u.median(),
                                      over_001_db2=(u>.001).sum(),mean_instant_drop=x["instant_drop"+str(w)].mean()))
    for scope in ORDER:
        ids=scopes[scope]
        for level,f in [("winner",dev[dev.selected]),("start",dev)]:
            x=f[f.target_uid.isin(ids)]
            g=x.groupby(KEY+["topology","field"])
            out=g[["low_rate","high_rate","quant_low","quant_high","ever_hit","best_hit","persistent",
                   "outward_count","projection_rate","blocked_ratio","grad_max"]].mean()
            out["n"]=g.size()
            out["max_abs_gradient"]=g.grad_max.max()
            out["scope"]=scope
            out["level"]=level
            walls.append(out.reset_index())
    for name,data in [("summary",stats),("predicted_pass_rates",rates),("threshold_times",thresholds),
                      ("loss_tails",tail),("devices",pd.concat(walls))]:
        table(name,data)
    checkpoints=[]
    for scope,t,p in subsets(scopes,snap):
        for level,group in [("start",p),("continuous_winner",p[p.best_start])]:
            s=group.groupby(["method","boundary","step"])
            a=s[["seconds","best_loss","best_weighted","best_rmse","best_core","instant_rmse","instant_loss"]].mean()
            a["n"]=s.size()
            checkpoints.append(a.reset_index().assign(scope=scope,topology=t,level=level))
    table("convergence",pd.concat(checkpoints))


def comparisons():
    for m in METHODS:
        for b in B:
            for a,c in INTERVALS:
                yield "budget",(m,b,a),(m,b,c)
    for b in B:
        for u in T:
            yield "method",(METHODS[0],b,u),(METHODS[1],b,u)
            if u!=200:
                yield "cross",(METHODS[0],b,u),(METHODS[1],b,200)
    for m in METHODS:
        for u in T:
            yield "boundary",(m,"B1",u),(m,"B2",u)


def paired(scopes,frame,starts):
    rng=np.random.default_rng(42)
    out,rates,changes,individual=[],[],[],[]
    for scope,t,g in subsets(scopes,frame):
        uids=sorted(g.target_uid.unique())
        n=len(uids)
        idx=rng.integers(n,size=(10000,n))
        counts=np.zeros((10000,n),float)
        np.add.at(counts,(np.arange(10000)[:,None],idx),1/n)
        for level,source,mult in [("winner",g,1),("start",starts[starts.target_uid.isin(uids)],3)]:
            groups={k:v.sort_values(["target_uid","start"]).reset_index(drop=True) for k,v in source.groupby(KEY)}
            for kind,left,right in comparisons():
                if level=="start" and kind in ("method","cross"):
                    continue
                a,c=groups[left],groups[right]
                ensure(a.target_uid.equals(c.target_uid) and len(a)==n*mult,"paired targets")
                if level=="start":
                    ensure(a.init_uid.equals(c.init_uid),"paired initialization")
                base=dict(scope=scope,topology=t,level=level,kind=kind,left_method=left[0],left_boundary=left[1],
                      left=left[2],right_method=right[0],right_boundary=right[1],right=right[2],n_uid=n,n=len(a))
                da=a.rmse.values-c.rmse.values
                dt=c.seconds.mean()-a.seconds.mean()
                if t=="All" and kind=="budget":
                    for u in range(len(a)):
                        individual.append(dict(**base,target_uid=a.target_uid[u],start=a.start[u],end_start=c.start[u],
                                 gain=da[u],share_pct=100*da[u]/da.sum() if da.sum()!=0 else np.nan,
                                 abs_share_pct=100*abs(da[u])/abs(da).sum() if abs(da).sum() else np.nan,
                                 loo_gain=(da.sum()-da[u//mult*mult:(u//mult+1)*mult].sum())/((n-1)*mult) if n>1 else np.nan,
                                 quantized_worse=c.loss_db2[u]>a.loss_db2[u],continuous_gain=a.continuous_rmse[u]-c.continuous_rmse[u]))
                cols=["rmse","core","weighted","continuous_rmse","loss_db2","best_loss","risk","quant_hit","k20","displacement",
                      "rmse_std","pair_param","pair_response","nearest","sparse","persistent","projection_rate","blocked_ratio"]
                delta=a[cols].to_numpy(float)-c[cols].to_numpy(float)
                paired_uid=delta.reshape(n,mult,-1).mean(1)
                ci=np.quantile(counts@paired_uid,[.025,.975],axis=0)
                for j,key in enumerate(cols):
                    d=delta[:,j]
                    tol=EPS if key in ["rmse","core","weighted","continuous_rmse"] else 0.
                    v=a[key].mean()
                    w=c[key].mean()
                    p,q=int(d.argmax()),int(d.argmin())
                    out.append(dict(**base,metric=key,mean_left=v,mean_right=w,gain=v-w,median_gain=np.median(d),
                          mean_abs_change=abs(d).mean(),relative_drop_pct=100*(v-w)/v if v else np.nan,
                          ratio=v/w if w else np.nan,relative_gap_pct=100*(v-w)/w if w else np.nan,
                          improved=(d>tol).sum(),worse=(d< -tol).sum(),tied=(abs(d)<=tol).sum(),
                          strict_improved=(d>0).sum(),strict_worse=(d<0).sum(),
                          max_gain_uid=a.target_uid[p] if d[p]>0 else "",max_gain=max(d[p],0),
                          max_loss_uid=a.target_uid[q] if d[q]<0 else "",max_loss=max(-d[q],0),
                          ci_low=ci[0,j],ci_high=ci[1,j],switches=(a.start!=c.start).sum() if kind=="budget" and mult==1 else np.nan,
                          seconds_delta=dt,db_per_second=(v-w)/dt if kind=="budget" and dt>0 and key=="rmse" else np.nan))
                if kind=="budget":
                    for eps in [.001,.005,.01]:
                        changes.append(dict(**base,eps=eps,improved=(da>eps).sum(),worse=(da< -eps).sum(),flat=(abs(da)<=eps).sum(),
                          continuous_best_worse=(c.best_loss>a.best_loss).sum(),quant_loss_worse=(c.loss_db2>a.loss_db2).sum(),
                          full_worse=(da<0).sum(),core_worse=(c.core>a.core).sum()))
                indicators=[]
                for band in ["rmse","core","both"]:
                    for v in TH:
                        l=threshold(a,band,v).to_numpy()
                        r=threshold(c,band,v).to_numpy()
                        diff=(r.astype(float)-l).reshape(n,mult).mean(1)
                        indicators.append(diff)
                        rates.append(dict(**base,band=band,threshold_db=v,pass_left=l.sum(),pass_right=r.sum(),
                              right_minus_left_pp=100*diff.mean(),new=(~l&r).sum(),lost=(l&~r).sum(),
                              new_risk=(~l&r&c.risk.values).sum(),new_sparse=(~l&r&c["sparse"].values).sum()))
                ci=np.quantile(counts@np.stack(indicators,1)*100,[.025,.975],axis=0)
                for j,r in enumerate(rates[-len(indicators):]):
                    r.update(ci_low=ci[0,j],ci_high=ci[1,j])
    for name,data in [("paired",out),("paired_pass",rates),("sensitivity",changes),("gain_contribution",individual)]:
        table(name,data)


def analyze(run):
    TAB.mkdir(parents=True,exist_ok=True)
    CASES.mkdir(exist_ok=True)
    frame=csv(run/"candidate_results.csv")
    starts=csv(run/"all_starts.csv")
    snap=csv(run/"snapshots.csv")
    dev=csv(run/"parameter_diagnostics.csv")
    scopes,special=screen(frame)
    with threadpool_limits(limits=1):
        summaries(scopes,frame,starts,dev,snap)
        paired(scopes,frame,starts)
    table("B0_historical_only",csv(REF/DIR["B0"]/"candidate_results.csv")[["target_uid","topology","category","method","rmse","core"]])
    write(REPORT/"analysis_summary.json",dict(run_id=run.name,manifest=sha(run/"candidate_manifest.json"),
           counts={k:len(v) for k,v in scopes.items()},cases=special,bootstrap_seed=42,draws=10000,
           sample="paired whole target_uid",threshold="GNN Predicted Pass Rate",status="PENDING_SPECTRE"))
    print("tables complete",len(special),flush=True)


if __name__=="__main__":
    analyze(ROOT/sys.argv[1])
