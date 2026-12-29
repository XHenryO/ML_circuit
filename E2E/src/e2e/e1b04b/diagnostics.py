"""Six independent anchors. Compute outlier diagnostics before drawing conclusions."""
from .common import *

def outliers(d,t):
    flags=[]
    for (m,it),g in t.groupby(['mode','iteration']):
        for metric in ['error','transfer','delta_ac','drift','power_pct','upper_mV','complex_nrmse']:
            w=g[metric].dropna()
            if w.empty:continue
            l,h=w.quantile([.25,.75])
            med=w.median()
            mad=(w-med).abs().median()
            for i,x in w.items():
                iqr=x<l-1.5*(h-l) or x>h+1.5*(h-l)
                flag=.67449*abs(x-med)>3.5*mad
                loo=w.drop(i).abs().mean()
                flags.append(dict(candidate_uid=t.loc[i,'candidate_uid'],slot=t.loc[i,'slot'],mode=m,iteration=it,
                    metric=metric,value=x,q25=l,q75=h,median=med,mad=mad,iqr_flag=iqr,mad_flag=flag,
                    flagged=flag or iqr,worst=abs(x)==abs(w).max(),squared_share=x*x/max(w@w,1e-30),
                    loo_mae=loo,loo_change=loo-w.abs().mean()))
    flags=pd.DataFrame(flags)
    save(flags,d/'outlier_analysis.csv')
    return flags

def correlation(g,x,y):
    w=g[[x,y]].dropna()
    return w[x].corr(w[y]) if len(w)>1 and w[x].nunique()>1 and w[y].nunique()>1 else np.nan

def statistics(d,t,flags):
    results=[]; links=[]
    for m,w in t.groupby('mode'):
        marked=flags[(flags['mode']==m)&flags.flagged&flags.metric.isin(['error','transfer'])]
        omit=set(marked.slot)
        for scope,u in [('intact',w),('outside_union',w[~w.slot.isin(omit)])]:
            for label,g in [('Full',u),*list(u.groupby('difficulty')),*list(u.groupby('initial_category'))]:
                for it,z in g.groupby('iteration'):
                    z=z[z.ac.notna()]
                    results.append(dict(group=label,mode=m,iteration=it,scope=scope,anchors=len(z),
                        omitted='|'.join(map(str,sorted(omit))) if scope=='outside_union' else '',
                        improved=z.direction.eq('improved').sum(),worse=z.direction.eq('worse').sum(),
                        tie=z.direction.eq('tie').sum(),op_fail=(~z.op_ok).sum(),
                        attainable=(z.direction.eq('improved')&z.op_ok&z.base_ok).sum(),
                        mean_mse=z.ac.mean(),mean_model=z.model.mean(),mean_pct=z.pct.mean(),median_pct=z.pct.median(),
                        pooled_pct=100*(1-z.ac.mean()/z.base_ac.mean()),model_pct=z.model_pct.mean(),
                        mae=z.error.abs().mean(),transfer_mae=z.transfer.abs().mean(),error_sd=z.error.std(),
                        max_error=z.error.abs().max(),corr=correlation(z,'delta_model','delta_ac'),
                        direction_match=z.match.sum(),interval_match=z.interval_match.sum(),
                        seed_sd=z.test_mse_sd.mean(),mean_power_pct=z.power_pct.mean(),min_headroom_mV=z.upper_mV.min()))
        dif=w[w.iteration>0].copy()
        dif['abs_transfer']=dif.transfer.abs()
        dif['abs_error']=dif.error.abs()
        for feature in ['drift','iteration','boundary','power_pct','region_change','upper_mV','complex_nrmse','op_ok']:
            for target in ['abs_error','abs_transfer','pct']:
                links.append(dict(mode=m,feature=feature,target=target,n_pairs=len(dif),anchors=dif.slot.nunique(),
                    pearson=correlation(dif,feature,target),constant=dif[feature].nunique()<=1))
    save(results,d/'summary_regular_difficult_full.csv')
    save(links,d/'error_associations.csv')

def analyze(r,d,tr,raw,avg,op,spectrum):
    # Preserve signed transfer relative to this experiment's own BASE.
    vals=avg.pivot(index=['candidate_uid','mode'],columns='path',values='mse').reset_index()
    vals['P1_minus_P2']=vals.P1-vals.P2
    vals['P2_minus_P3']=vals.P2-vals.P3
    vals['P1_minus_P3']=vals.P1-vals.P3
    save(vals,d/'bandlimited_comparison.csv')
    t=avg[avg.path=='P3'].copy().merge(vals,on=['candidate_uid','mode'],validate='one_to_one')
    t=t.merge(op,on=JID,validate='many_to_one').merge(spectrum,on=JID,validate='many_to_one')
    t=t.merge(tr[['candidate_uid','train_mse','drift','boundary','max_real_pole','g_norm','realized_step','backtracks',*ORDER]],
              on='candidate_uid',validate='many_to_one').sort_values(['mode','slot','iteration']).reset_index(drop=True)
    t['ac']=t.P3
    t['model']=t.P1
    t['error']=t.model-t.ac
    g=t.groupby(['mode','slot'])
    for k in ['ac','model','time','gain','bias','eh','ew','isi','ber','power_mW','upper_mV','region','op_ok','gd28_ps','gain28_db']:
        t['base_'+k]=g[k].transform('first')
    t['base_ok']=t.base_op_ok
    t['region_change']=t.region!=t.base_region
    for k in ['ac','model']:
        t['delta_'+k]=t[k]-t['base_'+k]
        t['interval_'+k]=g[k].diff()
        t['pct' if k=='ac' else 'model_pct']=-100*t['delta_'+k]/t['base_'+k]
        t['direction' if k=='ac' else 'prediction']=[compare(x,b) for x,b in zip(t['delta_'+k],t['base_'+k])]
        t['change_'+k]=['base' if np.isnan(x) else compare(x,b) for x,b in zip(t['interval_'+k],g[k].shift())]
    t['transfer']=t.delta_model-t.delta_ac
    t['match']=t.direction==t.prediction
    t['interval_match']=t.change_ac==t.change_model
    t['false_gain']=t.change_ac.eq('worse')&t.change_model.eq('improved')
    t['late_decline']=t.change_ac.eq('worse')&t.direction.eq('improved')
    t['test_rank']=g.ac.rank(method='min')
    t['rank_ac']=t.groupby(['mode','iteration']).ac.rank(method='min')
    t['rank_model']=t.groupby(['mode','iteration']).model.rank(method='min')
    t['power_pct']=100*(t.power_mW/t.base_power_mW-1)
    t['near_vdd']=t.upper_mV<20
    for p in [5,10,20]:t['above_'+str(p)]=t.power_pct>p
    t['pareto']=False
    for _,p in t[t.op_ok].groupby(['mode','iteration']):
        for i,x in p.iterrows():
            t.loc[i,'pareto']=not ((p.ac<=x.ac)&(p.power_mW<=x.power_mW)&((p.ac<x.ac)|(p.power_mW<x.power_mW))).any()
    seed=raw[raw.path=='P3'].sort_values(['slot','mode','seed','iteration']).copy()
    seed['paired_delta']=seed.mse-seed.groupby(['slot','mode','seed']).mse.transform('first')
    seed['interval']=seed.groupby(['slot','mode','seed']).mse.diff()
    save(seed[JID+['mode','seed','mse','paired_delta','interval']],d/'seed_changes.csv')
    by=seed.groupby(['candidate_uid','mode']).paired_delta.agg(['std','min','max']).reset_index()
    t=t.merge(by,on=['candidate_uid','mode'])
    t['sign_flip']=(t['min']<0)&(t['max']>0)
    flags=outliers(d,t)
    statistics(d,t,flags)
    save(t,d/'iteration_improvement.csv')
    save(t[JID+['mode','model','ac','error','delta_model','delta_ac','transfer','drift','boundary',
        'complex_nrmse','power_pct','region_change','op_ok','test_mse_sd']],d/'surrogate_error.csv')
    save(t[JID+['mode','direction','prediction','match','change_ac','change_model','interval_match',
        'false_gain','late_decline','interval_model','interval_ac','delta_model','delta_ac','transfer']],d/'gradient_transfer.csv')
    save(t[JID+['mode','power_mW','power_pct','op_ok','region','region_change','vout_cm_v','upper_mV',
        'lower_mV','near_vdd','min_margin_mV','above_5','above_10','above_20','ac','pct','pareto']],d/'power_op_summary.csv')
    comp=t.pivot(index='candidate_uid',columns='mode',values=['time','gain','bias','ac','pct','change_ac','direction','rank_ac','affine_only_mse'])
    comp.columns=['_'.join(v) for v in comp.columns]
    comp['reversal']=comp.direction_F!=comp.direction_R
    comp['interval_disagree']=comp.change_ac_F!=comp.change_ac_R
    save(comp.reset_index(),d/'receiver_comparison.csv')
    chosen=csv(r/'trajectories/preselected.csv').set_index('slot')
    out=[]
    for (mode,slot),w in t.groupby(['mode','slot']):
        pick=int(chosen.loc[slot,'iteration'])
        q=w.set_index('iteration')
        best=q.ac.idxmin()
        worst=q.ac.idxmax()
        out.append(dict(slot=slot,anchor_uid=w.anchor_uid.iloc[0],mode=mode,chosen=pick,oracle_best=best,
            oracle_worst=worst,hit=pick==best,rank=q.loc[pick,'test_rank'],chosen_ac=q.loc[pick,'ac'],
            oracle_ac=q.loc[best,'ac'],regret=q.loc[pick,'ac']-q.loc[best,'ac'],
            regret_pct=100*(q.loc[pick,'ac']/q.loc[best,'ac']-1),final_gap=q.loc[20,'ac']-q.loc[best,'ac'],
            minimum_model_test=q.model.idxmin(),interval_reversals=w.false_gain.sum(),actual_declines=w.change_ac.eq('worse').sum()))
    save(out,d/'checkpoint_selection.csv')

