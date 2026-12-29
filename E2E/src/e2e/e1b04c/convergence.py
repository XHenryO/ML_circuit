from .common import *

def stop(t,method,tol):
    if method in 'ABCD':return dict(A=10,B=20,C=30,D=50)[method],True
    y=t.train_mse.to_numpy()
    for n in range(12,len(y)):
        if all((y[k-5]-y[k])/y[k-5]<tol for k in range(n-2,n+1)):
            if method=='E' or (t.backtracks.iloc[n-4:n+1].mean()>=1 and t.g_norm.iloc[n]<=.25*t.g_norm.iloc[0]):
                return n,True
    return len(y)-1,False

def convergence(r,d,t):
    tr=csv(r/'trajectories/optimization_trajectory.csv')
    pred=csv(r/'evaluation/trajectory_prediction_metrics.csv')
    p=pred.groupby(['cohort','mode','slot','iteration'],as_index=False).mse.mean()
    y=p.query("cohort=='test' and mode=='F'")[['slot','iteration','mse']].rename(columns={'mse':'test_F'})
    g=tr.merge(y,on=['slot','iteration'],validate='1:1')
    g['rolling5_pct']=100*(1-g.train_mse/g.groupby('slot').train_mse.shift(5))
    g['relative_g']=g.g_norm/g.groupby('slot').g_norm.transform('first')
    save(g,d/'convergence_analysis.csv')
    data=[];stops=[];choices=[]
    for (cohort,mode,slot),z in t.groupby(['cohort','mode','slot']):
        u=g[g.slot==slot].reset_index(drop=True)
        model=p[(p.slot==slot)&(p['mode']==mode)&(p.cohort==cohort)].set_index('iteration').mse
        w=z.set_index('iteration')
        key=dict(cohort=cohort,mode=mode,slot=slot)
        best=w.P3.idxmin()
        for field in ['P1','P2','train_mse']:
            k=w[field].idxmin()
            choices.append(dict(**key,selection=field,chosen=k,best=best,worst=w.P3.idxmax(),hit=k==best,oracle=w.P3.min(),
              regret=w.P3[k]-w.P3.min(),regret_pct=100*(w.P3[k]/w.P3.min()-1),final_gap=w.P3[50]-w.P3.min()))
        intervals=[(0,1),(1,5),(5,10),(10,20),(20,30),(30,40),(40,50),(20,50),(0,50)]
        for x,y0 in sorted(set(intervals+list(zip(w.index[:-1],w.index[1:])))):
            ac=x in w.index and y0 in w.index
            data.append(dict(**key,start=x,end=y0,paired=ac,model_pct=100*(1-model[y0]/model[x]),
                train_pct=100*(1-u.train_mse[y0]/u.train_mse[x]),ac_pct=100*(1-w.P3[y0]/w.P3[x]) if ac else np.nan,
                ac_delta=w.P3[y0]-w.P3[x] if ac else np.nan))
        for rule in 'ABCDEF':
            for tol in C['stop_thresholds'] if rule in 'EF' else [0.]:
                k,hit=stop(u,rule,tol)
                observed=k in w.index
                rest=u.iloc[k+1:]
                delta=w.P3[k]-w.P3[50] if observed else np.nan
                stops.append(dict(**key,rule=rule,threshold_pct=100*tol,step=k,triggered=hit,saved_updates=50-k,
                    saved_trials=rest.attempts.sum(),saved_forwards=rest.attempts.sum()+len(rest),saved_gradients=len(rest),
                    saved_backtracks=rest.backtracks.sum(),model=model[k],train=u.train_mse[k],verified=observed,
                    P3=w.P3[k] if observed else np.nan,delta_final=delta,model_delta_final=model[k]-model[50],
                    missed_gain=max(delta,0),avoided_degradation=max(-delta,0),best=best,
                    regret=w.P3[k]-w.P3.min() if observed else np.nan,
                    left=max(w.index[w.index<=k]),right=min(w.index[w.index>=k])))
    save(data,d/'convergence_summary.csv')
    save(choices,d/'checkpoint_selection.csv')
    s=pd.DataFrame(stops)
    save(s,d/'early_stopping_analysis.csv')
    agg=s.groupby(['cohort','mode','rule','threshold_pct'],as_index=False)
    save(agg.agg(n=('slot','size'),verified=('verified','sum'),avg_stop=('step','mean'),avg_saved=('saved_updates','mean'),
        missed=('missed_gain','mean'),avoided=('avoided_degradation','mean'),delta50=('delta_final','mean'),
        regret=('regret','mean'),saved_forwards=('saved_forwards','mean'),saved_backtracks=('saved_backtracks','mean')),d/'early_stopping_summary.csv')

