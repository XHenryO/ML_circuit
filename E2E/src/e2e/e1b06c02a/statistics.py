"""The resampling unit is a noise repetition shared across all paths and circuits."""
from .common import *

AUX=['ber','ser','eh1','eh2','eh3','eye_height','eye_width','lock','jitter','acq_mse','full_mse','acq_ber','full_ber']
def compare(d,offline):
    m=get(d,'receiver_metrics')
    draws=get(d,'paired_draws').set_index(['path','cohort','case','method','rep']).sort_index()
    pairs=[];aux=[];transfer=[];rank=[]
    for label in COHORTS:
        for case in CASES:
            item=dict(case=case,slot=int(case.split('_')[1]),cohort=label)
            w=item.copy()
            for path in ['P2'] if offline else ['P2','P3']:
                g=m[(m.cohort==label)&(m['case']==case)&(m.path==path)].set_index('method')
                base=g.loc['base','mse']
                w['base_'+path]=base
                w['tol_'+path]=max(1e-6,.001*base)
                for name,x,y in [('B','base','B'),('C','base','C'),('C-B','B','C')]:
                    z=dict(item,path=path,comparison=name,base_mse=base,tolerance=w['tol_'+path])
                    valid=all(u in g.index and g.loc[u,'eligible'] for u in ['base',x,y])
                    if not valid:
                        pairs.append(dict(z,result='invalid'))
                        w['result_'+name+'_'+path]='invalid'
                        continue
                    u=draws.loc[(path,label,case,x)]
                    v=draws.loc[(path,label,case,y)]
                    delta=u.mse-v.mse
                    gain=delta.mean();half=ci(delta);pct=100*gain/base
                    verdict=tag(gain,z['tolerance'],half)
                    pairs.append(dict(z,mse_before=u.mse.mean(),mse_after=v.mse.mean(),improvement=gain,
                        percent=pct,half95=half,low95=gain-half,high95=gain+half,half95_pp=100*half/base,result=verdict))
                    for k in AUX:
                        direction=1 if k.startswith('eh') or k in ['eye_width','eye_height','lock'] else -1
                        diff=direction*(v[k]-u[k])
                        a0=diff.mean();h0=ci(diff)
                        aux.append(dict(z,metric=k,before=u[k].mean(),after=v[k].mean(),benefit=a0,half95=h0,
                            low95=a0-h0,high95=a0+h0,result=tag(a0,0,h0)))
                    w['result_'+name+'_'+path]=verdict
                    if name=='C-B':
                        w['Adv_'+path]=pct;w['delta_'+path]=gain;w['ci_pp_'+path]=100*half/base
                    else:
                        w[name+'_'+path]=v.mse.mean()
                        w['I_'+name+'_'+path]=pct
                        w['move_'+name+'_'+path]=g.loc[y,'delta_time_unwrapped']
            if not offline:
                for method in METHODS:
                    w['e_'+method]=w.get(method+'_P2',np.nan)-w.get(method+'_P3',np.nan)
                    if method=='base':continue
                    b=w['I_'+method+'_P2'];s=w.get('I_'+method+'_P3',np.nan)
                    w['Error_'+method]=b-s
                    w['direction_'+method]=np.sign(s)==np.sign(b) if np.isfinite(s) else None
                    w['wrong_'+method]=b>0>s if np.isfinite(s) else None
                    w['move_match_'+method]=np.sign(w['move_'+method+'_P2'])==np.sign(w.get('move_'+method+'_P3',np.nan)) if np.isfinite(s) else None
                    w['paired_error_'+method]=w['e_base']-w['e_'+method]
                    w['cancel_'+method]=1-abs(w['paired_error_'+method])/max(abs(w['e_base'])+abs(w['e_'+method]),1e-15)
                w['e_B_minus_C']=w['e_B']-w['e_C']
                w['Adv_Error']=w['Adv_P2']-w.get('Adv_P3',np.nan)
                w['cancel_BC']=1-abs(w['e_B_minus_C'])/max(abs(w['e_B'])+abs(w['e_C']),1e-15)
                w['valid']=w['result_C-B_P3']!='invalid'
                if w['valid']:
                    u=w['result_C-B_P2'];v=w['result_C-B_P3']
                    w.update(rank_match=u==v,sign_match=np.sign(w['Adv_P2'])==np.sign(w['Adv_P3']),
                        reversal={u,v}=={'improved','worse'},retained=v=='improved' if u=='improved' else None)
            else:w['valid']=True
            transfer.append(w)
    dump(d,'paired_comparison',pairs);dump(d,'ber_eye_comparison',aux)
    t=pd.DataFrame(transfer)
    if not offline:
        for k in ['B_P3','C_P3','I_B_P3','I_C_P3','delta_P3','Adv_P3','ci_pp_P3','rank_match','sign_match','reversal','retained']:
            if k not in t:t[k]=np.nan
    dump(d,'optimization_transfer',t)
    for label,g in t.groupby('cohort'):
        z=g[g.valid]
        s=dict(cohort=label,n=len(z),invalid=len(g)-len(z))
        for path in ['P2'] if offline else ['P2','P3']:
            for flag in ['improved','worse','tie','uncertain']:
                s[path+'_'+flag]=int(z['result_C-B_'+path].eq(flag).sum())
        if not offline:
            for key in ['rank_match','sign_match','retained','reversal','direction_B','direction_C','wrong_B','wrong_C','move_match_B','move_match_C']:
                s[key+'_count']=int(z[key].sum())
                s[key+'_rate']=z[key].mean() if z[key].count() else np.nan
            s['P2_clear_wins']=z['retained'].count()
            for key in ['Error_C','Error_B','Adv_Error','cancel_B','cancel_C','cancel_BC','e_B_minus_C']:
                s[key+'_mean']=z[key].mean()
        rank.append(s)
    dump(d,'ranking_consistency',rank)
    sensitivity(d,t,offline)
    case_tables(d,m,t)

def robust(g,col):
    v=g[col].to_numpy(float);q1,med,q3,p90,p95=np.percentile(v,[25,50,75,90,95])
    mad=np.median(abs(v-med));iqr=q3-q1
    for k,y in zip(g['case'],v):
        z=.67448975*(y-med)/mad if mad else np.nan
        yield dict(case=k,metric=col,value=y,median=med,p90=p90,p95=p95,minimum=v.min(),maximum=v.max(),
            iqr=iqr,mad=mad,robust_z=z,flagged=abs(z)>3.5 or y<q1-1.5*iqr or y>q3+1.5*iqr,
            contribution=y*y/(v@v) if v@v else 0.)

def summarize(g,label,group,offline,anchor=False):
    keys=['I_B_P2','I_C_P2','Adv_P2']+([] if offline else ['I_B_P3','I_C_P3','Adv_P3','Adv_Error'])
    q=g.groupby('slot')[keys].mean() if anchor else g[keys]
    line=dict(cohort=label,group=group,n=len(g),anchors=g.slot.nunique(),**q.mean().to_dict())
    for p in ['P2'] if offline else ['P2','P3']:
        for flag in ['improved','tie','worse','uncertain']:
            line[p+'_'+flag]=int(g['result_C-B_'+p].eq(flag).sum())
    return line

def sensitivity(d,t,offline):
    out=[];groups=[];loo=[];loa=[]
    for label,raw in t.groupby('cohort'):
        g=raw[raw.valid]
        keys=['Adv_P2','I_B_P2','I_C_P2']
        if not offline:keys+=['Adv_Error','Error_B','Error_C','e_base','e_B','e_C','e_B_minus_C','Adv_P3','I_B_P3','I_C_P3']
        if len(g):
            for k in keys:out.extend(dict(q,cohort=label) for q in robust(g,k))
        flags={q['case'] for q in out if q['cohort']==label and q['flagged']}
        keep=g.copy()
        for p in ['P2'] if offline else ['P2','P3']:
            keep.loc[keep.slot.eq(3),['I_B_'+p,'I_C_'+p,'Adv_'+p]]=0.
            keep.loc[keep.slot.eq(3),'result_C-B_'+p]='tie'
        if not offline:keep.loc[keep.slot.eq(3),'Adv_Error']=0.
        parts={'Full':g,'Regular':g[g.slot<5],'Difficult':g[g.slot>=5],'AnchorEqual':g,'Keep003':keep,
               'WithoutFlags':g[~g['case'].isin(flags)]}
        for i in range(3,7):
            parts[f'Only{i:03}']=g[g.slot==i];parts[f'Without{i:03}']=g[g.slot!=i]
        for key,v in parts.items():groups.append(summarize(v,label,key,offline,key=='AnchorEqual'))
        for k in CASES:loo.append(summarize(g[g['case']!=k],label,k,offline))
        for i in range(3,7):loa.append(summarize(g[g.slot!=i],label,str(i),offline))
    table(d,'outlier_analysis',out,['case','cohort','metric','value','flagged','contribution'])
    dump(d,'summary_regular_difficult_full',groups);dump(d,'leave_one_out',loo);dump(d,'leave_one_anchor_out',loa)

def case_tables(d,m,t):
    keys=['case','method']
    err=get(d,'model_vs_spectre').query("band=='all'")[keys+['rmse_db','phase_rmse_deg','gd_rmse_ps','complex_relative']]
    par=pd.concat([get(d,'candidate_manifest'),get(d,'baseline_manifest')])[keys+ORDER]
    for g,cols in [(err,['rmse_db','phase_rmse_deg','gd_rmse_ps','complex_relative']),(par,ORDER)]:
        for k in cols:g['change_'+k]=g[k]-g.case.map(g[g.method=='base'].set_index('case')[k])
    z=m.merge(err,how='left',on=keys).merge(par,on=keys)
    z=z.merge(get(d,'frequency_response_metrics').drop(columns=['candidate','candidate_uid','job_id']),on=keys+['path'])
    z=z.merge(get(d,'power_comparison')[keys+['min_margin_mv','delta_min_margin_mv']],on=keys,how='left')
    z=z.merge(t,on=['case','cohort','slot'])
    for i in range(3,7):dump(d,f'case{i:03}_analysis',z[z.slot==i])
    unique=err.merge(par,on=keys)
    rows=[]
    for k in ORDER:
        g=unique[unique.method!='base']
        for col in ['change_rmse_db','change_phase_rmse_deg','change_gd_rmse_ps','change_complex_relative']:
            v=g['change_'+k]
            corr=spearmanr(v,g[col]).statistic if len(g)>2 and v.nunique()>1 and g[col].nunique()>1 else np.nan
            rows.append(dict(field=k,metric=col,n=len(g),spearman=corr))
    dump(d,'direction_diagnostics',rows)


def mismatch(d):
    """Direct matched-state attribution diagnostics. No fitting or counterfactual gain tuning."""
    q=pd.concat([get(d,f'case{i:03}_analysis') for i in range(3,7)])
    keys=['case','method','cohort','candidate']
    features=['mse','gain','r0_d','noise_gain','noise_power','gd28_ps','gain28_db','time_unwrapped','ber','eye_height','eye_width']
    s=q[q.path=='P3'].copy()
    p=q[q.path=='P2'][keys+features]
    t=s.merge(p,on=keys,suffixes=('','_model'),validate='one_to_one')
    for k in features:t['error_'+k]=t[k+'_model']-t[k]
    t['abs_mse_error']=t.error_mse.abs()
    t['branch_disagreement']=t.error_r0_d.ne(0)
    t['branch_switched']=t.delta_r0_d.ne(0)
    t['gain_error_abs']=t.error_gain.abs()
    t['noise_error_abs']=t.error_noise_power.abs()
    t['timing_error_abs']=t.error_time_unwrapped.abs()
    t['joint_valid']=t.physical_valid.eq(True)
    dump(d,'matched_errors',t)
    rows=[]
    for (label,meth),g in t[t.joint_valid].groupby(['cohort','method']):
        for k in ['rmse_db','phase_rmse_deg','gd_rmse_ps','complex_relative','gain_error_abs','noise_error_abs','timing_error_abs']:
            rho=spearmanr(g[k],g.abs_mse_error).statistic if len(g)>=3 and g[k].nunique()>1 and g.abs_mse_error.nunique()>1 else np.nan
            rows.append(dict(cohort=label,method=meth,n=len(g),feature=k,spearman_abs_mse=rho))
    dump(d,'error_associations',rows)
    z=t[(t.method!='base')&t.valid].copy()
    if len(z):
        base=t[t.method=='base'].set_index(['case','cohort'])
        z['error_growth']=z.abs_mse_error-base.abs_mse_error.reindex(pd.MultiIndex.from_frame(z[['case','cohort']])).to_numpy()
    else:z['error_growth']=np.nan
    dump(d,'matched_candidates',z)

