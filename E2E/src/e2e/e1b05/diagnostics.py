from .common import *
KEY=['design','candidate_uid']
INDEX=['design','cohort','mode','slot']
def data(d,k):return csv(d/(k+'.csv'))
def pct(a,b):return (a-b)/a*100
def strict(a,b):return 'improved' if a>b else 'worse' if a<b else 'tie'

def outliers(df,d):
    # Each row is one circuit at one common step. Keep signs in contributions to means.
    res=[];loo=[];summary=[]
    cols=['abs_e','e_minus_0','e_minus_20','strategy','strategy_pct','power_change_pct','gain_abs','gain_change_pct',
          'rms_drop_pct','switch_count','boundary_count','forward_diff','mse','base_gain_pct','transfer_cost']
    for (design,cohort,it),t in df[df.iteration.isin(H['common'])].groupby(['design','cohort','iteration']):
        assert t.slot.nunique()==len(t)==6
        for key in cols:
            arr=t.set_index('slot')[key]
            assert np.isfinite(arr).all()
            for group,slots in GROUPS.items():
                v=arr.loc[slots]
                q1,med,q3=v.quantile([.25,.5,.75])
                mad=(v-med).abs().median()
                dist=q3-q1
                squares=(v*v).sum()
                leader=v.abs().idxmax()
                base=dict(design=design,cohort=cohort,iteration=it,group=group,metric=key,n=len(v))
                for slot,x in v.items():
                    z=.67448975*(x-med)/mad if mad else (0. if x==med else np.nan)
                    far=bool(x<q1-1.5*dist or x>q3+1.5*dist)
                    res.append(dict(**base,slot=slot,value=x,q1=q1,q3=q3,median=med,mad=mad,robust_z=z,
                        mad_zero=mad==0,iqr_flag=far,z_flag=abs(z)>3.5,sq_share=x*x/squares if squares else 0.,
                        max_abs=abs(x)==abs(v).max()))
                for skip in [0,*slots]:
                    a0=v if skip==0 else v.drop(skip)
                    line=dict(**base,removed=skip,remaining=len(a0),mean=a0.mean(),median=a0.median(),minimum=a0.min(),
                        p25=a0.quantile(.25),p75=a0.quantile(.75),maximum=a0.max(),rmse=np.mean(a0*a0)**.5,
                        shift=a0.mean()-v.mean(),dominant=leader,dominant_share=v[leader]**2/squares if squares else 0.,
                        sign_change=np.sign(a0.mean())!=np.sign(v.mean()))
                    if skip:loo.append(line)
                    if skip in [0,leader]:summary.append(line)
    for name,rows in [('outlier_analysis',res),('leave_one_out',loo),('summary_regular_difficult_full',summary)]:
        save(rows,d/(name+'.csv'))

def comparisons(e,d,r):
    m=data(e,'communication_metrics')
    ops=data(e,'spectre_op_data')
    pwr=ops.merge(data(e,'spectre_parameters')[KEY+ORDER],on=KEY,validate='1:1').merge(
        data(e,'frequency_comparison')[KEY+['low_db','gain28_db','peak_db','peak_hz','phase28_deg','gd28_ps','complex_nrmse']],on=KEY,validate='1:1')
    save(pwr,d/'power_op_summary.csv')
    cols=['cohort','slot','iteration','candidate_uid']
    p3=m[m.path=='P3'].merge(pwr[KEY+['power_mW','upper_mV','vout_cm_v','min_margin_mV']+ORDER+
        ['low_db','gain28_db','peak_db','peak_hz','phase28_deg','gd28_ps','complex_nrmse']],on=KEY,validate='m:1')
    save(p3,d/'cross_evaluation.csv')
    main=p3[p3['mode'].isin(MODES)].copy()
    paired=main[main.design=='04C'].merge(main[main.design=='05'],on=cols+['mode'],suffixes=('_04C','_05'),validate='1:1')
    paired['improvement']=paired.mse_04C-paired.mse_05
    paired['improvement_pct']=pct(paired.mse_04C,paired.mse_05)
    paired['strict']=[strict(a,b) for a,b in zip(paired.mse_04C,paired.mse_05)]
    paired['engineering']=[compare(b-a,a) for a,b in zip(paired.mse_04C,paired.mse_05)]
    save(paired,d/'paired_04c_05_comparison.csv')
    def lookup(arm,mode):
        return p3[(p3.design==arm)&(p3['mode']==mode)].set_index(cols).mse
    A,B0,C0=lookup('04C','F'),lookup('04C','C_TG'),lookup('05','C_TG')
    dec=pd.DataFrame(dict(A=A,B=B0,C=C0,receiver=A-B0,strategy=B0-C0,total=A-C0,receiver_pct=pct(A,B0),
         strategy_pct=pct(B0,C0),total_pct=pct(A,C0))).reset_index()
    assert (dec.total-dec.receiver-dec.strategy).abs().max()<1e-13
    save(dec,d/'calibration_gain_decomposition.csv')
    ix=['design']+cols
    tr=p3[p3['mode']=='C_TRANSFER'][ix+['mse']].rename(columns={'mse':'transferred'})
    model=m[m.path=='P1'][ix+['mode','mse','time','gain']].rename(columns={'mse':'p1','time':'model_time','gain':'model_gain'})
    band=m[m.path=='P2'][ix+['mode','mse']].rename(columns={'mse':'p2'})
    t=main.merge(model,on=ix+['mode'],validate='1:1').merge(band,on=ix+['mode'],validate='1:1')
    t=t.sort_values(INDEX+['iteration']).reset_index(drop=True)
    t['e']=t.p1-t.mse;t['abs_e']=t.e.abs()
    t['p1_p2']=t.p1-t.p2;t['p2_p3']=t.p2-t.mse
    t['cancellation']=t.p1_p2*t.p2_p3<0
    t['time_match']=t.time==t.model_time
    t['gain_error_pct']=100*(abs(t.model_gain/t.gain)-1)
    for step in (0,20):
        base=t[t.iteration==step].set_index(INDEX)
        t=t.join(base[['mse','power_mW','gain_abs','rms','e','time','low_db']].add_suffix('_'+str(step)),on=INDEX)
        t[f'e_minus_{step}']=t.e-t[f'e_{step}']
    for k in ['mse','p1','time']:
        t['delta_'+k]=t.groupby(INDEX)[k].diff()
    t['direction_match']=np.sign(t.delta_mse)==np.sign(t.delta_p1)
    t['engineering_match']=[compare(q,p-q)==compare(v,m-v) for q,p,v,m in zip(t.delta_mse,t.mse,t.delta_p1,t.p1)]
    t.loc[t.iteration==0,['direction_match','engineering_match']]=False
    t['power_change_pct']=100*(t.power_mW/t.power_mW_0-1)
    t['gain_change_pct']=100*(t.gain_abs/t.gain_abs_0-1)
    t['rms_drop_pct']=pct(t.rms_0,t.rms)
    t['base_gain_pct']=pct(t.mse_0,t.mse)
    save(t,d/'surrogate_error.csv')
    tg=t[t['mode']=='C_TG'].merge(tr,on=ix,validate='1:1').merge(dec[cols+['strategy','strategy_pct']],on=cols)
    tg['transfer_cost']=tg.transferred-tg.mse
    tg['same_rx_error']=tg.p1-tg.transferred
    tg['transfer_pct']=100*tg.transfer_cost/tg.mse
    assert max(abs(tg.same_rx_error+tg.transfer_cost-tg.e))<1e-12
    save(tg,d/'receiver_transfer.csv')
    states=[]
    for arm,home in [('04C',CR),('05',r)]:
        s=data(home/'trajectories','optimization_trajectory')
        cal=data(e,'receiver_calibration')
        s=s.drop(columns='d',errors='ignore').merge(cal[(cal.design==arm)&(cal.path=='P1')][['candidate_uid','d']],on='candidate_uid')
        s['switch_count']=s.groupby('slot').d.transform(lambda x:x.diff().abs().gt(0).cumsum())
        s['boundary_count']=s.groupby('slot').boundary.cumsum()
        states.append(s.assign(design=arm))
    s=pd.concat(states)
    tg=tg.merge(s[KEY+['switch_count','boundary_count','forward_diff']],on=KEY,validate='m:1')
    outliers(tg,d)
    return t,tg,s,paired


def analyze(r):
    e=r/'evaluation'
    with stage(r,'analysis') as d:
        t,tg,s,paired=comparisons(e,d,r)
        summary=[];ranks=[];power=[]
        for (arm,cohort,mode,slot),z in t.groupby(INDEX):
            z=z.set_index('iteration').sort_index()
            best=z.mse.idxmin()
            pred=z.p1.idxmin()
            meta=dict(design=arm,slot=slot,mode=mode,cohort=cohort)
            ranks.append(dict(**meta,kind='step',iteration=-1,prediction=pred,reference=best,match=pred==best,
                 regret=z.mse[pred]-z.mse[best],regret_pct=(z.mse[pred]/z.mse[best]-1)*100))
            for start,end in [(0,20),(0,50),(20,50),(best,50)]:
                a0=z.loc[start];a1=z.loc[end]
                summary.append(dict(**meta,start=start,end=end,best_step=best,model_step=pred,
                    best_mse=z.mse[best],final_regret=z.mse[50]-z.mse[best],final_degradation_pct=(z.mse[50]/z.mse[best]-1)*100,
                    mse_start=a0.mse,mse_end=a1.mse,gain=a0.mse-a1.mse,improvement_pct=pct(a0.mse,a1.mse),
                    strict=strict(a0.mse,a1.mse),engineering=compare(a1.mse-a0.mse,a0.mse),power_pct=-pct(a0.power_mW,a1.power_mW),
                    abs_gain_pct=-pct(a0.gain_abs,a1.gain_abs),delay_delta=a1.time-a0.time,
                    first_zero_bit_step=z[z.total_errors==0].index.min()))
        q=pd.DataFrame(summary)
        save(q.drop_duplicates(),d/'iteration_improvement.csv')
        for (arm,cohort,mode,it),z in t[t.iteration.isin(H['common'])].groupby(['design','cohort','mode','iteration']):
            z=z.set_index('slot')
            best=z.mse.idxmin();pred=z.p1.idxmin()
            ranks.append(dict(design=arm,cohort=cohort,mode=mode,kind='circuit',iteration=it,slot=0,
                 prediction=pred,reference=best,match=pred==best,regret=z.mse[pred]-z.mse[best],
                 regret_pct=(z.mse[pred]/z.mse[best]-1)*100,
                 model_order='|'.join(map(str,z.p1.sort_values().index)),ref_order='|'.join(map(str,z.mse.sort_values().index))))
        save(ranks,d/'rank_agreement.csv')
        for (cohort,mode),z in t.groupby(['cohort','mode']):
            for _,x in z.iterrows():
                dom=z[(z.mse<=x.mse)&(z.power_mW<=x.power_mW)&((z.mse<x.mse)|(z.power_mW<x.power_mW))]
                final=dom[dom.iteration==50]
                power.append(dict(design=x.design,cohort=cohort,mode=mode,slot=x.slot,iteration=x.iteration,
                    candidate_uid=x.candidate_uid,mse=x.mse,power_mW=x.power_mW,global_front=dom.empty,
                    arm_front=dom[dom.design==x.design].empty,final_front=x.iteration==50 and final.empty,
                    arm_final_front=x.iteration==50 and final[final.design==x.design].empty))
        save(power,d/'pareto_candidates.csv')
        for slots,label in [([5],'005_analysis'),([3],'003_analysis'),([4,6],'004_006_comparison'),([1,2],'001_002_comparison')]:
            save(t[t.slot.isin(slots)],d/('case'+label+'.csv'))
        group=['design','cohort','mode','iteration']
        common=t[t.iteration.isin(H['common'])]
        stats=common.groupby(group,as_index=False).agg(n=('slot','size'),mean_mse=('mse','mean'),median_mse=('mse','median'),
            mae=('abs_e','mean'),ctle_mae=('p2_p3',lambda x:x.abs().mean()),band_mae=('p1_p2',lambda x:x.abs().mean()),
            rmse=('e',lambda x:np.mean(x*x)**.5),cancelling=('cancellation','sum'),timing_matches=('time_match','sum'),
            gain_mape=('gain_error_pct',lambda x:x.abs().mean()))
        save(stats,d/'accuracy_summary.csv')
        direction=t[t.iteration>0].groupby(['design','cohort','mode'],as_index=False).agg(n=('slot','size'),
            strict=('direction_match','sum'),engineering=('engineering_match','sum'))
        save(direction,d/'direction_summary.csv')
        z=paired[['candidate_uid','slot','iteration','mode','cohort','mse_04C','mse_05','improvement','improvement_pct','engineering']]
        save(z,d/'independent_seed_comparison.csv')
        wl=[]
        for arm,home in [('04C',CR),('05',r)]:
            v=data(home/'trajectories','parameter_history')
            for (slot,k),part in v.groupby(['slot','parameter']):
                for start,stop in [(0,50),(20,50)]:
                    u=part[(part.iteration>start)&(part.iteration<=stop)]
                    prev=part[(part.iteration>=start)&(part.iteration<stop)]
                    w=s[(s.design==arm)&(s.slot==slot)&(s.iteration>start)&(s.iteration<=stop)]
                    wl.append(dict(design=arm,slot=slot,parameter=k,start=start,stop=stop,gradient_share=prev.grad_fraction.mean(),
                        actual_changes=(u.delta!=0).sum(),static=(u.delta==0).sum(),max_quant_error=u.quant_error.abs().max(),
                        backtracks=w.backtracks.sum(),median_step=w.realized_step.median(),boundary=(u.edge!='inside').sum()))
        save(wl,d/'parameter_comparison.csv')
        match=[]
        for slot,z in tg[tg.cohort=='test'].groupby('slot'):
            old=z[z.design=='04C']
            for row in z[z.design=='05'].itertuples():
                m=old[abs(old.mse-row.mse)<=np.maximum(1e-6,.001*old.mse)]
                b0=old[old.mse<=row.mse+max(1e-6,.001*row.mse)]
                match.append(dict(slot=slot,iteration=row.iteration,mse=row.mse,power_mW=row.power_mW,
                    equivalent_points=len(m),equivalent_min_power=m.power_mW.min(),at_least_as_good_min_power=b0.power_mW.min()))
        save(match,d/'matched_power.csv')
        print(tg.query("cohort=='test' and iteration==50")[['design','slot','mse','p1','time','gain','power_mW','total_errors']].to_string(index=False))

