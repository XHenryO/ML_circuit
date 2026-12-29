"""Bias, transfer, matched comparisons and hardware diagnostics. Statistical unit is slot."""
from .common import *
from ..e1b04b.diagnostics import correlation
from .convergence import convergence
AX=['cohort','mode']
CELL=AX+['iteration']
SERIES=AX+['slot']

def build(r):
    d=r/'evaluation'
    tr=r/'trajectories'
    state=csv(tr/'optimization_trajectory.csv')
    quant=csv(tr/'parameter_history.csv').groupby('candidate_uid').agg(quant_dist=('quant_error_z',lambda v:np.linalg.norm(v)),
                  edge_distance=('z',lambda z:min(z.min(),1-z.max()))).reset_index()
    x=csv(d/'communication_metrics.csv')
    index=['candidate_uid',*AX]
    matrix=x.pivot(index=index,columns='path',values='mse').reset_index()
    t=x[x.path=='P3'].merge(matrix,on=index,validate='1:1')
    for name in ['spectre_op_data','frequency_comparison']:
        t=t.merge(csv(d/(name+'.csv')),on=JID+['source'],validate='m:1')
    t=t.merge(state[['candidate_uid','drift','path_length','boundary','g_norm','train_mse','backtracks','cosine','max_real_pole',*ORDER]],on='candidate_uid',validate='m:1')
    t=t.merge(quant,on='candidate_uid',validate='m:1').sort_values(SERIES+['iteration']).reset_index(drop=True)
    t['error']=t.P1-t.P3
    t['absolute_error']=t.error.abs()
    t['relative_error_pct']=100*t.error/t.P3
    t['P1_P2']=t.P1-t.P2
    t['P2_P3']=t.P2-t.P3
    g=t.groupby(SERIES)
    t['before']=g.iteration.shift()
    for step in [0,20]:
        base=t[t.iteration==step].set_index(SERIES)
        keys=['P1','P2','P3','error','power_mW','upper_mV','vout_cm_v','ibias_a','region','eh','ew','isi','ber']
        t=t.join(base[keys].add_suffix('_'+str(step)),on=SERIES)
    for p in ['P1','P2','P3']:
        for s in [0,20]:
            b=t[p+'_'+str(s)]
            t[f'{p}_pct{s}']=100*(1-t[p]/b)
            t[f'{p}_vs{s}']=[compare(y-x,x) for x,y in zip(b,t[p])]
        prev=t.groupby(SERIES)[p].shift()
        t[p+'_rank']=t.groupby(CELL)[p].rank(method='min')
        t[p+'_delta']=t[p]-prev
        t[p+'_change']=['base' if pd.isna(x) else compare(y-x,x) for x,y in zip(prev,t[p])]
        t[p+'_strict']=np.sign(t[p]-prev)
    for s in [0,20]:
        t[f'pp{s}']=t[f'P1_pct{s}']-t[f'P3_pct{s}']
        t[f'power_pct{s}']=100*(t.power_mW/t[f'power_mW_{s}']-1)
        t[f'bias_pct{s}']=100*(t.ibias_a/t[f'ibias_a_{s}']-1)
        t[f'region_change{s}']=t.region!=t[f'region_{s}']
        t[f'transfer{s}']=t.error-t[f'error_{s}']
        t[f'match{s}']=t[f'P1_vs{s}']==t[f'P3_vs{s}']
    t['match']=t.P1_change==t.P3_change
    t['rank_disagree']=t.P1_rank!=t.P3_rank
    t['case']=np.select([(t.P1_change==u)&(t.P3_change==v) for u,v in
                         [('improved','worse'),('tie','improved'),('improved','tie'),('worse','worse')]],
                         ['A','B','C','D'],default='other')
    t['near_vdd']=t.upper_mV<20
    for p in [5,10,20,30,50]:t['above_'+str(p)]=t.power_pct0>p
    return t

def outliers(d,t):
    out=[]
    for key,g in t.groupby(CELL):
        for k in ['error','transfer0','transfer20','P3','power_pct0','complex_nrmse','P3_pct0','drift','upper_mV']:
            w=g[k]
            q1,m,q3=w.quantile([.25,.5,.75])
            mad=(w-m).abs().median()
            total=(w*w).sum()
            for ix,x in w.items():
                iqr=x<q1-1.5*(q3-q1) or x>q3+1.5*(q3-q1)
                z=.67448975*(x-m)/mad if mad else (0 if x==m else np.sign(x-m)*np.inf)
                loo=w.drop(ix).abs().mean()
                out.append(dict(**dict(zip(CELL,key)),candidate_uid=t.at[ix,'candidate_uid'],slot=t.at[ix,'slot'],metric=k,value=x,
                    n=len(w),q1=q1,q3=q3,median=m,mad=mad,z=z,iqr_flag=iqr,mad_flag=abs(z)>3.5,flagged=iqr or abs(z)>3.5,
                    worst=abs(x)==abs(w).max(),squared_share=x*x/total if total else np.nan,loo_mae=loo,loo_change=loo-w.abs().mean()))
    flags=pd.DataFrame(out)
    save(flags,d/'outlier_analysis.csv')
    return flags

def stats(d,t,flags):
    results=[]
    for (cohort,mode),group in t.groupby(AX):
        u=flags[(flags.cohort==cohort)&(flags['mode']==mode)&flags.flagged&flags.iteration.isin(SHARED)]
        omit=set(u.loc[u.metric.isin(['error','transfer0'])|((u.metric=='transfer20')&(u.iteration>20)),'slot'])
        scopes={'intact':set(),'outside_union':omit,**{'without_'+str(i):{i} for i in range(1,7)}}
        for it,g in group.groupby('iteration'):
            pools=GROUPS if it in SHARED else ({'matched_125':[1,2,5]} if it==40 else {'single_005':[5]})
            if it in (0,10,20,30,50):pools=dict(pools,matched_125=[1,2,5])
            for name,members in pools.items():
                for label,ex in scopes.items():
                    sel=set(members)-ex
                    w=g[g.slot.isin(sel)]
                    row=dict(cohort=cohort,mode=mode,iteration=it,group=name,scope=label,omitted='|'.join(map(str,sorted(ex))),
                             anchors=len(w),empty=w.empty,slots='|'.join(map(str,w.slot)))
                    if len(w):
                        row.update(initial=w.P3_0.mean(),step20=w.P3_20.mean(),mean_mse=w.P3.mean(),median_mse=w.P3.median(),
                            mean_model=w.P1.mean(),mean_pct=w.P3_pct0.mean(),median_pct=w.P3_pct0.median(),
                            pooled_pct=100*(1-w.P3.mean()/w.P3_0.mean()),mean_pct20=w.P3_pct20.mean(),
                            median_pct20=w.P3_pct20.median(),pooled_pct20=100*(1-w.P3.mean()/w.P3_20.mean()),
                            mae=w.absolute_error.mean(),mae12=w.P1_P2.abs().mean(),mae23=w.P2_P3.abs().mean(),
                            transfer_mae=w.transfer0.abs().mean(),transfer20_mae=w.transfer20.abs().mean(),
                            max_error=w.absolute_error.max(),power_mW=w.power_mW.mean(),power_pct0=w.power_pct0.mean(),
                            power_pct20=w.power_pct20.mean(),technical_fail=len(sel)-len(w),op_fail=(~w.op_ok).sum(),
                            **{c+str(i):sum(w['P3_vs'+str(i)]==c) for c in ('improved','tie','worse') for i in (0,20)})
                    results.append(row)
    z=pd.DataFrame(results)
    save(z[~z.scope.str.startswith('without')],d/'summary_regular_difficult_full.csv')
    save(z[z.scope.str.startswith('without')],d/'leave_one_out.csv')

def physical(d,t):
    metrics=['power_mW','power_pct0','power_pct20','ibias_a','bias_pct0','bias_pct20','vout_cm_v','vout_diff_dc_v','upper_mV','lower_mV',
             'min_margin_mV','region','region_change0','region_change20','boundary','edge_distance','op_ok','near_vdd']
    save(t.query("mode=='F' and cohort=='test'")[JID+['source',*metrics,*['above_'+str(x) for x in (5,10,20,30,50)]]],d/'power_op_summary.csv')
    out=[]
    for key,g in t.groupby(AX):
        for step in [0,20,50,'all']:
            z=g if step=='all' else g[g.iteration==step]
            for q in z.itertuples():
                if not ((z.P3<=q.P3)&(z.power_mW<=q.power_mW)&((z.P3<q.P3)|(z.power_mW<q.power_mW))).any():
                    out.append(dict(cohort=key[0],mode=key[1],pool=step,n=len(z),candidate_uid=q.candidate_uid,
                                iteration=q.iteration,slot=q.slot,P3=q.P3,power_mW=q.power_mW,op_ok=q.op_ok,upper_mV=q.upper_mV))
    save(out,d/'pareto_candidates.csv')

def analyze(r):
    with stage(r,'analysis') as d:
        t=build(r)
        flags=outliers(d,t)
        stats(d,t,flags)
        physical(d,t)
        save(t,d/'iteration_improvement.csv')
        save(t[t.iteration==50],d/'final_comparison.csv')
        for n,fields in [('gradient_transfer','before P1_delta P3_delta P1_change P3_change P1_strict P3_strict match case P1_vs0 P3_vs0 match0 P1_vs20 P3_vs20 match20 P1_rank P3_rank rank_disagree'),
                 ('surrogate_error','P1 P3 error absolute_error relative_error_pct transfer0 transfer20 pp0 pp20 drift path_length g_norm quant_dist boundary edge_distance'),
                 ('bandlimited_comparison','P1 P2 P3 P1_P2 P2_P3 error')]:
            save(t[JID+['source',*AX,*fields.split()]],d/(n+'.csv'))
        for n,p in [('model_c','P1'),('spectre','P3')]:
            save(t.pivot(index=[*AX,'slot','sample_id'],columns='iteration',values=p).reset_index(),d/(n+'_mse_matrix.csv'))
        for n,idx,col in [('receiver_comparison',['cohort','slot','iteration','candidate_uid'],'mode'),
                 ('independent_seed_comparison',['mode','slot','iteration','candidate_uid'],'cohort')]:
            z=t.pivot(index=idx,columns=col,values=['P1','P2','P3','P3_rank','P3_pct0','P3_pct20','time','gain','bias','eh','ew','ew_interp','isi','ber','total_errors'])
            z.columns=['_'.join(k) for k in z.columns]
            save(z.reset_index(),d/(n+'.csv'))
        diag=csv(r/'evaluation/receiver_sensitivity.csv')
        part=diag[diag.path=='P3'].groupby(['candidate_uid','cohort'],as_index=False).mean(numeric_only=True)
        save(t[t.slot==5].merge(part.drop(columns=['slot','iteration','seed']),on=['candidate_uid','cohort']),d/'case005_analysis.csv')
        dev=csv(r/'evaluation/spectre_mos_op.csv').pivot(index='candidate_uid',columns='device_name',values=['gm','gds','id','vds','vdsat','vgs','vth','margin_v','region_raw'])
        dev.columns=['_'.join(k) for k in dev.columns]
        save(t[t.slot.isin([4,6])].join(dev,on='candidate_uid'),d/'case004_006_comparison.csv')
        associations=[];ranks=[]
        for key,w in t.groupby(AX):
            for it,g in w.groupby('iteration'):
                ranks.append(dict(cohort=key[0],mode=key[1],iteration=it,n=len(g),rho=correlation(g,'P1_rank','P3_rank'),
                    model=g.loc[g.P1.idxmin(),'slot'],reference=g.loc[g.P3.idxmin(),'slot'],
                    case_E=g.P1.idxmin()!=g.P3.idxmin()))
            for start in (0,20):
                q=w[w.iteration>start].copy()
                q['abs_transfer']=q['transfer'+str(start)].abs()
                q['actual_gain']=-q.P3_delta
                q['prior_g']=w.groupby('slot').g_norm.shift()
                for x in ['drift','path_length','prior_g','quant_dist','cosine','edge_distance','power_pct0']:
                    for y in ['absolute_error','abs_transfer','actual_gain','P3_pct'+str(start)]:
                        associations.append(dict(cohort=key[0],mode=key[1],after=start,n=len(q),feature=x,target=y,r=correlation(q,x,y)))
        save(associations,d/'error_associations.csv')
        save(ranks,d/'rank_agreement.csv')
        convergence(r,d,t)

