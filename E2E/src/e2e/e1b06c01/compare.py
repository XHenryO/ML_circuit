"""Paired inferences use eight noise repetitions, never the phase count."""
from .steps import *
from scipy.stats import t as student
M=['mse','ber','ser','eye_height','eye_width','time_unwrapped','jitter','lock','slip','first_lock','symbol_errors','bit_errors','total_bits','success','runs']
def tag(val,margin,ci):
    if abs(val)<=margin:return 'tie'
    if abs(val)<=ci:return 'uncertain'
    return 'improved' if val>0 else 'worse'
def margin(x):return max(C['engineering'][0],C['engineering'][1]*x)
def report_forward(r,d):
    t=pd.concat([get(r/k,'r3_'+k+'_lock_points') for k in ['hard','soft']])
    s=t[(t.risk.notna())|t.integer_mismatch|t.missed.gt(0)|t.abs_ui.gt(.01)|t.tau.isna()].copy()
    s['large_error']=s.abs_ui>.01
    dump(d,'lock_point_failures',s)
    dump(d,'lock_point_comparison',t)
    rs=[];best=[]
    ids=get(B,'circuit_index').query('slot>=3')
    for (m,snr),g in t.groupby(['method','snr']):
        table=ids[['design','slot','iteration','job_id']].merge(g.drop(columns=['iteration','slot']),on='job_id')
        for k in ['expected','mc']:
            hits=0
            for (arm,i),u in table.groupby(['design','slot']):
                i1=u.loc[u.r2_mse.idxmin(),'iteration'];i2=u.loc[u[k].idxmin(),'iteration']
                best.append(dict(design=arm,slot=i,method=m,snr=snr,choice=k,actual=i1,estimate=i2,hit=i1==i2))
                hits+=i1==i2
            z=g.nsmallest(5,k)
            rs.append(dict(method=m,snr=snr,loss=k,mae=g.abs_ui.mean(),worst=g.abs_ui.max(),max_ps=g.abs_ui.max()*UI,
                mse_mae=abs(g[k]-g.r2_mse).mean(),rho=g[k].corr(g.r2_mse,method='spearman'),hits=hits,
                top5=len(set(z.case)&set(g.nsmallest(5,'r2_mse').case)),first=z.iloc[0]['case'],wrong_branch=g.integer_mismatch.sum(),
                missing=g.tau.isna().sum(),multiple=(g.stable_count>1).sum(),missed=g.missed.sum(),min_slope=(-g.slope).min()))
    dump(d,'forward_statistics',rs);dump(d,'best_steps',best)
    for name in ['scurve_samples','scurve_roots']:dump(d,name,pd.concat([get(r/k,name) for k in ['hard','soft']]))
    return t
def paired(r,d):
    registry=get(r/'steps','candidate_registry')
    t=get(r/'closed','one_step_receiver_metrics')
    m=t[t.path=='P2'].set_index(['cohort','candidate'])
    h=get(r/'steps','one_step_candidates');u=get(r/'steps','parameter_perturbations')
    g=get(r/'gradients','gradient_components').query("snr=='20'")
    v={k:vectors(s) for k,s in g.groupby('case')}
    z=get(r/'closed','paired_draws').query("path=='P2'").pivot(index=['cohort','candidate'],columns='rep',values='mse')
    h['mode']='history'
    vals=[];directions=[];diff=[];pairfit=[]
    a=pd.concat([u.query("mode=='unit'"),h],ignore_index=True)
    a['scale']=np.where(a['mode']=='unit',a.alpha,0.)
    steps=u[u['mode']!='search'].set_index(['case','method','sign','alpha'])
    coeff=student.ppf(.975,7)/np.sqrt(8)
    for label in ['test','confirm']:
        metrics=m.loc[label].to_dict('index')
        rep={k:q for k,q in zip(z.loc[label].index,z.loc[label].values)}
        for row in a.itertuples():
            x,y=row.parameter_hash,row.candidate
            before=metrics[x];after=metrics.get(y)
            info=dict(case=row.case,slot=row.slot,iteration=row.iteration,cohort=label,method=row.method,mode=row.mode,scale=row.scale,
                 alpha=row.alpha,candidate=y,parameter_hash=x,predicted=row.predicted,proxy_improvement=row.proxy_improvement,reason=row.reason,
                 **{'base_'+k:before[k] for k in M})
            if after is None:
                vals.append(dict(**info,result='invalid'));continue
            draws=rep[x]-rep[y];gain=draws.mean();ci=draws.std(ddof=1)*coeff;tol=margin(before['mse'])
            assert abs(gain-before['mse']+after['mse'])<1e-10
            result=tag(gain,tol,ci) if x!=y else ('rejected' if row.mode=='history' and not row.accepted else 'unchanged')
            vals.append(dict(**info,**{k:after[k] for k in M},improvement=gain,percent=100*gain/before['mse'],half95=ci,tolerance=tol,result=result,
                shift=after['time_unwrapped']-before['time_unwrapped'],prediction_hit=(np.sign(row.predicted)==np.sign(gain)) if result in ('improved','worse') else np.nan,
                proxy_hit=(np.sign(row.proxy_improvement)==np.sign(gain)) if result in ('improved','worse') else np.nan,
                wrong_descent=result=='worse' and row.predicted>0,ideal_failure=row.method in ['A','AG'] and row.proxy_improvement>tol and result=='worse'))
        for k in keys('focus'):
            for src in METH+['random1','random2']:
                for step in C['alpha']:
                    plus,minus=[steps.loc[(k,src,sign,step)] for sign in [1,-1]]
                    u1,u2=plus.candidate,minus.candidate
                    dz=np.array(json.loads(plus.delta_z))-np.array(json.loads(minus.delta_z))
                    meas=rep[u1]-rep[u2];obs=meas.mean();ci=coeff*meas.std(ddof=1);tol=margin(metrics[plus.parameter_hash]['mse'])
                    status=tag(-obs,tol,ci)
                    pred={name:v[k][name]@dz for name in METH}
                    item=dict(cohort=label,case=k,slot=plus.slot,source=src,h=step,positive=u1,negative=u2,actual=obs,half95=ci,margin=tol,
                        status=status,distance=np.linalg.norm(dz),positive_step=plus.length,negative_step=minus.length,actual_dz=vecstr(dz),
                        asymmetry=np.linalg.norm(np.array(json.loads(plus.delta_z))+np.array(json.loads(minus.delta_z))),
                        opposed=pred['B']*pred['C']<0,engineering_opposed=pred['B']*pred['C']<0 and min(abs(pred['B']),abs(pred['C']))>tol)
                    for name in METH:
                        item['prediction_'+name]=pred[name]
                        item['ideal_dot_'+name]=v[k][name]@np.array(json.loads(plus.direction))
                        item['hit_'+name]=(pred[name]*obs>0) if status in ['improved','worse'] else np.nan
                    directions.append(item)
    frame=pd.DataFrame(vals)
    for (cohort,mode,scale,case),q in frame.groupby(['cohort','mode','scale','case']):
        q=q.set_index('method')
        for lft,rgt in [('B','A'),('C','B'),('C','A'),('B','AG'),('C','AG')]:
            j=q.loc[lft];k=q.loc[rgt]
            delta=z.loc[(cohort,k.candidate)].values-z.loc[(cohort,j.candidate)].values
            ci=delta.std(ddof=1)*coeff;tol=margin(k.base_mse)
            diff.append(dict(cohort=cohort,mode=mode,scale=scale,case=case,slot=j.slot,method=lft+'-'+rgt,
                advantage=delta.mean(),pp=j.percent-k.percent,half95=ci,result=tag(delta.mean(),tol,ci)))
    diff=pd.DataFrame(diff)
    dirs=pd.DataFrame(directions)
    for (label,step),y in dirs.groupby(['cohort','h']):
        for name in METH:
            for part,w in [('all',y),('own',y[y.source==name]),('opposed',y[y.opposed]),('engineering_opposed',y[y.engineering_opposed])]:
                a1=w['hit_'+name].dropna().astype(float)
                pairfit.append(dict(cohort=label,h=step,method=name,part=part,count=len(w),clear=len(a1),correct=a1.sum(),accuracy=a1.mean(),
                    descents=w.status.eq('improved').sum(),ties=w.status.eq('tie').sum(),uncertain=w.status.eq('uncertain').sum(),
                    rho=w['prediction_'+name].corr(w.actual,method='spearman') if len(w)>1 else np.nan))
    dump(d,'gradient_direction_agreement',dirs);dump(d,'direction_statistics',pairfit)
    dump(d,'method_pairs',diff);dump(d,'one_step_comparison',frame)
    for i in range(3,7):dump(d,'case%03d_analysis'%i,frame[frame.slot==i])
    match=t[t.candidate.isin(registry[registry.base].parameter_hash)].pivot(index=['case','cohort'],columns='path',values=['mse','time_unwrapped','gain','ber','lock'])
    match.columns=['_'.join(col) for col in match.columns]
    dump(d,'path_comparison',match.reset_index())
    return frame,diff,dirs
def subsets(q):
    return [('Regular',q[q.slot.isin([3,4])]),('Difficult',q[q.slot.isin([5,6])]),('Full',q),
       ('no006',q[q.slot!=6]),('no005',q[q.slot!=5]),('Regular_extended',q[q.slot<5])]+[(f'{k:03d}',p) for k,p in q.groupby('slot')]
def summary(r,d,table,frame,diff):
    grad=get(r/'gradients','gradient_comparison')
    summaries=[];loo=[];out=[]
    def analyze(key,q,col,kind):
        z=q[col];med=z.median();mad=abs(z-med).median()
        score=.67449*(z-med)/mad if mad else pd.Series(np.nan,index=z.index)
        p=z.quantile(.25);b=z.quantile(.75);iq=b-p;tot=(z*z).sum()
        flags=(score.abs()>3.5)|(z<p-1.5*iq)|(z>b+1.5*iq)
        for i,u in q.iterrows():
            out.append(dict(**key,case=u['case'],slot=u.slot,value=z[i],robust_z=score[i],mad_zero=mad==0,flag=flags[i],
              square_share=z[i]**2/tot if tot else np.nan,wrong_descent=u.get('wrong_descent',False),ideal_failure=u.get('ideal_failure',False),
              opposed=u.get('cos_B_C',1)<0,zero_slope=abs(u.get('slope',1))<.05,large_error=u.get('abs_ui',0)>.01))
            rem=q.drop(index=i)
            loo.append(dict(**key,removed=u['case'],mean=rem[col].mean(),equal_anchor=rem.groupby('slot')[col].mean().mean(),change=rem[col].mean()-z.mean()))
        for group,w in subsets(q)+[('exclude_flags',q[~flags])]:
            if not len(w):continue
            x=w[col];m=x.median()
            info=dict(**key,group=group,n=len(x),usable=x.count(),anchors=w.slot.nunique(),mean=x.mean(),equal_anchor=w.groupby('slot')[col].mean().mean(),
                median=m,p90=x.quantile(.9),p95=x.quantile(.95),worst_abs=x.abs().max(),maximum=x.max(),minimum=x.min(),
                iqr=x.quantile(.75)-x.quantile(.25),mad=abs(x-m).median(),rmse=np.sqrt((x*x).mean()),flagged=flags.loc[w.index].sum())
            if 'result' in w:
                for st in ['improved','worse','tie','uncertain','rejected','unchanged','invalid']:info[st]=w.result.eq(st).sum()
                info['equal_win']=w.result.eq('improved').groupby(w.slot).mean().mean()
            if kind=='single':
                for k in ['mse','ber','ser','lock','eye_height','eye_width','improvement','base_mse','base_ber','prediction_hit','proxy_hit']:info[k]=w[k].mean()
            summaries.append(info)
    for k,t,c in [('single',frame,'percent'),('pair',diff,'pp')]:
        for (label,mode,scale,m),z in t.groupby(['cohort','mode','scale','method']):
            analyze(dict(kind=k,cohort=label,mode=mode,scale=scale,method=m,metric=c),z,c,k)
    for (m,s),v in table.groupby(['method','snr']):
        for field in ['abs_ui','error_mse','error_mc']:
            analyze(dict(kind='lock',snr=s,method=m,metric=field),v.reset_index(drop=True),field,'lock')
    for s,t in grad.groupby('snr'):
        for field in ['ratio','cos_B_C','slope']:
            analyze(dict(kind='gradient',snr=s,method='C',metric=field),t,field,'gradient')
    dump(d,'summary_regular_difficult_full',summaries);dump(d,'leave_one_out',loo);dump(d,'outlier_analysis',out)

