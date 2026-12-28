"""Paired A1/A3 statistics. Preserve every anchor even on partial technical failure."""
from .predict import *

def direction(delta,base):
    if not np.isfinite(delta+base):return 'missing'
    tol=max(C['delta_abs'],C['delta_rel']*abs(base))
    return 'improved' if delta < -tol else 'worse' if delta>tol else 'tie'
def label(pred,actual):
    if 'missing' in [pred,actual]:return 'failed'
    if 'tie' in [pred,actual]:return 'tie'
    return 'agree' if pred==actual else 'false_accept' if pred=='improved' else 'false_reject'

def analyze(r,out,ac_metrics=None,hardware=None,ac_gradient_losses=None):
    live=ac_metrics is not None
    preds=csv(r/'predictions/prediction_metrics.csv')
    rows=read(r/'candidates/plan.json')
    keys=['candidate_uid','mode','seed']
    expected={(a['candidate_uid'],a['simulation_uid']) for a in rows}
    must(set(zip(preds.candidate_uid,preds.simulation_uid))==expected,'prediction UID linkage')
    if live:
        observed=set(zip(ac_metrics.candidate_uid,ac_metrics.simulation_uid))
        wanted={p for p in expected if p[0] in set(hardware.loc[hardware.technical_success,'candidate_uid'])}
        must(observed==wanted and len(ac_metrics)==len(wanted)*2*len(TEST),'AC UID linkage')
    metrics='mse eh eh1 eh2 eh3 ew isi ber time gain bias'.split()
    # A3 unprefixed fields always describe the measured AC path, even on failures.
    # Never fill missing reference eye, error counters or clock fields from V2.
    names=[k for k in preds if k not in set(info(rows[0]))|{'mode','seed'}]
    data=pd.concat([preds,preds[names].add_prefix('model_')],axis=1)
    if live:
        data=data.drop(columns=names).merge(ac_metrics[keys+names],on=keys,how='left',validate='one_to_one')
        data[names]=data[names].apply(pd.to_numeric,errors='raise')
        data=pd.concat([data,data[names].add_prefix('ac_'),
                        (data[metrics]-data[['model_'+k for k in metrics]].set_axis(metrics,axis=1)).add_prefix('ac_minus_model_')],axis=1)
        hw=hardware.set_index('candidate_uid')
    model_g=csv(r/'predictions/prediction_summary.csv').set_index('candidate_uid').gradient_stream_loss
    save(data,out/'communication_metrics.csv')
    x=data.groupby(['candidate_uid','mode']).mean(numeric_only=True)
    comp=[];checks=[];slopes=[];seeds=[]
    for offset in range(0,24,4):
        group=rows[offset:offset+4]
        anchor=group[0]
        cid=anchor['candidate_uid']
        point=lambda k:np.array([group[k]['parameters_si'][i] for i in ORDER])
        plus,minus=[norm(point(k))-norm(point(0)) for k in (2,1)]
        sym=np.linalg.norm(plus+minus)
        unit=plus/np.linalg.norm(plus)
        for mode in ['F','R']:
            base=x.loc[cid,mode]
            group_id=dict(anchor_uid=anchor['anchor_uid'],mode=mode,initial_category=anchor['initial_category'],difficulty=anchor['difficulty'])
            losses={};usable={}
            for a in group:
                u=a['candidate_uid'];v=a['version'];y=x.loc[u,mode]
                losses[v]=y.mse
                b_ok=not live or (hw.loc[cid,'technical_success'] and hw.loc[u,'technical_success'])
                op_ok=not live or (hw.loc[cid,'op_ok'] and hw.loc[u,'op_ok'])
                env=not live or (hw.loc[u,'environment_ok'] and hw.loc[cid,'environment_ok'])
                usable[v]=bool(b_ok and op_ok and env)
                if v=='BASE':continue
                z=data[(data.candidate_uid==u)&(data['mode']==mode)].sort_values('seed')
                old=data[(data.candidate_uid==cid)&(data['mode']==mode)].sort_values('seed')
                dt=z.mse.values-old.mse.values
                for seed,value in zip(TEST,dt):seeds.append(dict(**info(a),mode=mode,seed=seed,delta=value))
                delta=y.mse-base.mse
                model=y.model_mse-base.model_mse
                lin=a['first_order']
                status=direction(delta,base.mse)
                pred=direction(model,base.model_mse)
                first=direction(lin,base.model_mse)
                comp.append(dict(**info(a),mode=mode,base=base.mse,candidate=y.mse,delta=delta,delta_model=model,first_order_F=lin,
                    first_vs_full_abs=abs(lin-model),first_vs_observed_abs=abs(lin-delta),error=delta-model if live else model-lin,
                    seed_std=np.std(dt,ddof=1),seed_min=dt.min(),seed_max=dt.max(),sign_flip=dt.min()<0<dt.max(),
                    status=status,model_status=pred,first_status=first,model_comparison=label(pred,status),linear_comparison=label(first,status),
                    technical_ok=b_ok,op_ok=op_ok,environment_ok=env,usable=usable[v],
                    feasible_improvement=usable[v] and status=='improved',**{'delta_'+k:y[k]-base[k] for k in metrics[1:]}))
            n,p,b,random=[losses[k] for k in ('NEG','POS','BASE','RAND')]
            ordered=direction(n-b,b)=='improved' and direction(p-b,b)=='worse'
            checks.append(dict(**group_id,**losses,neg_better=direction(n-b,b)=='improved' and usable['NEG'],
                pos_worse=direction(p-b,b)=='worse' and usable['POS'],rand_better=direction(random-b,b)=='improved' and usable['RAND'],
                neg_beats_rand=direction(n-random,random)=='improved' and usable['NEG'] and usable['RAND'],
                neg_beats_pos=direction(n-p,p)=='improved' and usable['NEG'] and usable['POS'],
                ordered=ordered and usable['NEG'] and usable['POS'],all_usable=all(usable.values())))
            strict=sym<=1e-10 and usable['POS'] and usable['NEG'] and mode=='F'
            def on_gradient_stream(table):
                if not strict:return np.nan
                return (table[group[2]['candidate_uid']]-table[group[1]['candidate_uid']])/(2*np.linalg.norm(plus))
            slopes.append(dict(**group_id,asymmetry=sym,strict=strict,ad_dot_unit_F=np.array(anchor['gradient'])@unit,
                model_gradient_stream=on_gradient_stream(model_g),
                observed_gradient_stream=on_gradient_stream(ac_gradient_losses if live else model_g),
                observed_central=(p-n)/(2*np.linalg.norm(plus)) if strict else np.nan,
                model_central=(x.loc[group[2]['candidate_uid'],mode].model_mse-x.loc[group[1]['candidate_uid'],mode].model_mse)/(2*np.linalg.norm(plus)) if strict else np.nan))
    df=pd.DataFrame(comp)
    flags=[]
    for (mode,v),g in df.groupby(['mode','version']):
        w=g.error.dropna()
        if w.empty:continue
        l,h=w.quantile([.25,.75]);m=w.median()
        for i,a in w.items():
            mad=abs(a-m)>3.5*abs(w-m).median()/.67448975
            iqr=bool(a<l-1.5*(h-l) or a>h+1.5*(h-l))
            flags.append(dict(candidate_uid=g.loc[i,'candidate_uid'],anchor_uid=g.loc[i,'anchor_uid'],mode=mode,version=v,error=a,
                iqr=iqr,mad=mad,flag=iqr or mad,squared_share=a*a/max(1e-30,w@w),loo_mae=abs(w.drop(i)).mean(),
                worst=abs(a)==abs(w).max()))
    flagged=pd.DataFrame(flags,columns='candidate_uid anchor_uid mode version error iqr mad flag squared_share loo_mae worst'.split())
    save(flagged,out/'outlier_analysis.csv')
    save(seeds,out/'per_seed_changes.csv')
    save(df,out/'gradient_transfer.csv')
    save(checks,out/'direction_comparison.csv')
    save(slopes,out/'central_derivatives.csv')
    fr=df.pivot(index=['candidate_uid','anchor_uid','version'],columns='mode',values='delta').reset_index()
    fr['change_with_recalibration']=fr.R-fr.F
    fr['reversal']=fr.R*fr.F<0
    save(fr,out/'receiver_comparison.csv')
    if live:
        joint=df.merge(hardware[['candidate_uid','power_delta_w','power_relative','region_change']],on='candidate_uid')
        joint['power_warning']=joint.power_relative>C['power_flag']
        joint['improved_but_infeasible']=joint.status.eq('improved') & ~joint.op_ok & joint.technical_ok
        save(joint,out/'feasibility.csv')
    # One row per independent anchor within each direction. Pooled rows are descriptive.
    summary=[]
    for mode,d in df.groupby('mode'):
        bad=set(flagged.loc[(flagged['mode']==mode)&flagged.flag.eq(True),'anchor_uid'])
        for scope,g in [('intact',d),('outside_union',d[~d.anchor_uid.isin(bad)])]:
            for label0,h in [('Full',g),*list(g.groupby('difficulty')),*list(g.groupby('initial_category'))]:
                for v,z in [('all',h),*list(h.groupby('version'))]:
                    z0=z[z.usable]
                    q=z0.error.dropna()
                    def corr(k):
                        return z0[k].corr(z0.delta) if z0[k].nunique()>1 and z0.delta.nunique()>1 else np.nan
                    summary.append(dict(mode=mode,scope=scope,group=label0,version=v,anchors=z.anchor_uid.nunique(),paired_rows=len(z),
                        failed=(~z.technical_ok).sum(),op_failed=(z.technical_ok&~z.op_ok).sum(),held=(~z.environment_ok).sum(),
                        usable=len(z0),improved=z0.status.eq('improved').sum(),worse=z0.status.eq('worse').sum(),tie=z0.status.eq('tie').sum(),
                        mean_delta=z0.delta.mean(),mae=abs(q).mean(),median=abs(q).median(),maximum=abs(q).max(),sd=z0.seed_std.mean(),
                        correlation_model=corr('delta_model'),correlation_first=corr('first_order_F'),**{
                            kind+'_'+result:z0[kind+'_comparison'].eq(result).sum() for kind in ['model','linear'] for result in ['agree','tie','false_accept','false_reject','failed']}))
    save(summary,out/'summary_regular_difficult_full.csv')
    return df,pd.DataFrame(checks)

def evaluate(r):
    from .spectre_import import validate_return
    from .report import final
    data=r/'spectre_import/data'
    out=r/'evaluation'
    rows,summary=validate_return(r,data)
    state=csv(r/'spectre_import/spectre_status.csv').set_index('simulation_uid')
    f=np.load(data/'frequency.npy',allow_pickle=False)
    with np.load(data/'ac_response.npz',allow_pickle=False) as z:
        actual=dict(zip(z['sample_ids'],z['H_real']+1j*z['H_imag']))
    op=csv(data/'circuit_op.csv').set_index('sample_id')
    mos=csv(data/'mos_op.csv')
    db=csv(DB/'dataset.csv').set_index('uid')
    with np.load(DB/'ac_response.npz',allow_pickle=False) as z:
        idx=pd.Index(z['sample_ids']).get_indexer([a['anchor_uid'] for a in rows[::4]])
        assert idx.min()>=0
        history=dict(zip([a['anchor_uid'] for a in rows[::4]],z['H_real'][idx]+1j*z['H_imag'][idx]))
    with np.load(r/'predictions/prediction_frequency.npz',allow_pickle=False) as z:
        pred=dict(zip(z['sample_ids'],z['H_real']+1j*z['H_imag']))
    lim=C['baseline']
    def compare(a,b):
        return dict(complex=err(a,b),mag_db=np.mean((20*np.log10(abs(a/b)))**2)**.5,phase_deg=np.mean(np.angle(a/b,deg=True)**2)**.5)
    anchor_check=[];results=[];hardware=[];settings=[];errors=[];eyes=[];ac_gradient_losses={}
    for j,a in enumerate(rows):
        sid=a['simulation_uid'];uid=a['anchor_uid'];cid=a['candidate_uid'];st=state.loc[sid]
        b=rows[j//4*4]['simulation_uid']
        p=op.loc[sid,'p_vdd_w'] if sid in op.index else np.nan
        pb=op.loc[b,'p_vdd_w'] if b in op.index else np.nan
        def regions(k):return tuple(mos.loc[mos.sample_id==k,'region_raw'])
        flag=str(st.numeric_op_pass).lower() in ('true','1','pass')
        if sid in actual:
            ref=actual[sid]
            m,rx0,w=measure(a,lambda seed:reference(f,ref,seed))
            results+=m;settings+=rx0
            fixed=a['fixed']
            y=sampled(reference(f,ref,GRAD),fixed)
            ac_gradient_losses[cid]=np.mean((fixed[1]*y+fixed[2]-target(GRAD))**2)
            errors.append(dict(**info(a),**describe(f,ref),**compare(pred[cid],ref)))
            eyes.append(pd.DataFrame(dict(candidate_uid=cid,time_ui=np.arange(128*S)/S,raw=w[0,80*S:208*S])))
        if j%4==0:
            env=False
            check0=dict(anchor_uid=uid,sample_id=a['base_sample'],technical_success=sid in actual)
            if sid in actual:
                old=history[uid]
                comp=compare(ref,old)
                env=all(comp[k]<=lim[k] for k in comp)
                q,_,_=measure(a,lambda seed:reference(f,old,seed))
                for mode in ['F','R']:
                    mse=lambda w:np.mean([v['mse'] for v in w if v['mode']==mode])
                    gap=mse(m)-mse(q)
                    check0[mode+'_mse_delta']=gap
                    check0[mode+'_historical_mse']=mse(q)
                    env=env and abs(gap)<=max(lim['mse_abs'],lim['mse_rel']*mse(q))
                power=p/db.loc[uid,'power_w']-1
                match=flag==db.loc[uid,'numeric_op_pass']
                check0.update(**comp,op_match=match,power_relative=power)
                env=env and match and abs(power)<=lim['power_rel'] and not st.polarity_review
            anchor_check.append(dict(**check0,environment_ok=env))
        hardware.append(dict(**info(a),technical_success=sid in actual,technical_reason=st.technical_reason,op_ok=flag,
            region_raw=str(regions(sid)),region_change=regions(sid)!=regions(b),polarity_review=st.polarity_review,
            environment_ok=bool(env and not st.polarity_review),power_w=p,power_delta_w=p-pb,power_relative=p/pb-1 if pb else np.nan))
    save(anchor_check,out/'base_consistency.csv')
    save(hardware,out/'power_op_summary.csv')
    save(settings,out/'spectre_receivers.csv')
    save(errors,out/'frequency_errors.csv')
    save(pd.concat(eyes) if eyes else [],out/'spectre_eye_samples.csv')
    if not results:
        results=pd.DataFrame(columns=csv(r/'predictions/prediction_metrics.csv',nrows=1).columns)
    df,checks=analyze(r,out,pd.DataFrame(results),pd.DataFrame(hardware),ac_gradient_losses)
    final(r,out,df,checks,actual,pred,f)

