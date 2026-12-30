"""Compute each paired change first. Only then aggregate the four circuits."""
from .common import *
from scipy.stats import t as student
METRICS=['mse','ber','ser','eye_height','eye_width','time_unwrapped','jitter','first_lock','lock']
def paired(draw,left,right,contrast):
    x=draw.loc[left];y=draw.loc[right]
    need(list(x.index)==list(y.index)==list(range(8)) and x.runs.eq(24).all() and y.runs.eq(24).all(),'paired draw count')
    common=dict(cohort=left[0],slot=left[2],contrast=contrast,route0=left[1],step0=left[-1],route1=right[1],step1=right[-1])
    rows=[]
    for k in METRICS:
        diff=x[k]-y[k];half=student.ppf(.975,7)*diff.std(ddof=1)/np.sqrt(8)
        value=diff.mean();base=x[k].mean()
        tol=max(1e-6,.001*base) if k=='mse' else 0
        status='tie' if abs(value)<=tol else 'uncertain' if abs(value)<=half else 'decrease' if value>0 else 'increase'
        rows.append(dict(common,metric=k,before=base,after=y[k].mean(),before_minus_after=value,half95=half,
                         ci_lo=value-half,ci_hi=value+half,relative_drop_pct=100*value/base if base else np.nan,
                         engineering_margin=tol,result=status))
    return rows

def outliers(d,core):
    rows=[];dist=[]
    for label,g in core.groupby('cohort'):
        for k in ['mse0','mse50','mse_drop','drop_pct','ber0','ber50']:
            x=g[k].to_numpy();q1,med,q3,p90,p95=np.percentile(x,[25,50,75,90,95])
            iqr=q3-q1;mad=np.median(abs(x-med))
            dist.append(dict(cohort=label,metric=k,minimum=x.min(),q1=q1,median=med,q3=q3,p90=p90,p95=p95,
                             maximum=x.max(),iqr=iqr,mad=mad))
            for s,v in zip(g.slot,x):
                rz=.67448975*(v-med)/mad if mad else np.nan
                rows.append(dict(cohort=label,slot=s,metric=k,value=v,robust_z=rz,iqr_flag=v<q1-1.5*iqr or v>q3+1.5*iqr,
                                 mad_flag=abs(rz)>3.5,square_share=v*v/(x@x) if x@x else 0))
    dump(d,'outlier_distribution',dist);dump(d,'outliers',rows)
    def group(g,label,name):
        return dict(cohort=label,group=name,n=len(g),slots='|'.join(map(str,g.slot)),mse0=g.mse0.mean(),mse50=g.mse50.mean(),
                    mean_drop_pct=g.drop_pct.mean(),ratio_of_means_pct=100*(1-g.mse50.mean()/g.mse0.mean()),
                    median_drop_pct=g.drop_pct.median(),ber0=g.ber0.mean(),ber50=g.ber50.mean(),
                    eye_height_delta=(g.eye_height50-g.eye_height0).mean(),width_delta=(g.eye_width50-g.eye_width0).mean(),
                    lower_mse=int((g.mse50<g.mse0).sum()))
    loo=[group(g[g.slot!=s],label,f'Without{s:03}') for label,g in core.groupby('cohort') for s in SLOTS]
    dump(d,'leave_one_out',loo)
    full=[group(g[g.slot.isin(slots)],label,name) for label,g in core.groupby('cohort')
          for name,slots in [('Regular',[3,4]),('Difficult',[5,6]),('Full',SLOTS)]]
    dump(d,'groups',full+[z for z in loo if z['group'] in ['Without005','Without006']])

def analysis(r,d):
    def joined(k):return pd.concat([get(r/a0,k) for a0 in ['ends','middle']],ignore_index=True)
    m=joined('receiver_metrics').sort_values(['route','slot','cohort','iteration'])
    t=get(r/'train','trajectory')
    keys=['cohort','route','slot','iteration']
    need(len(m)==60 and not m.duplicated(keys).any() and m.runs.sum()==11520,'starts')
    draws=joined('paired_draws')
    need(len(draws)==480,'draws')
    idx=draws.set_index(keys+['rep'],verify_integrity=True).sort_index()
    failures=joined('events')
    need(len(failures[failures.lock==0])==int((m.runs-m.success).sum()),'failed loops')
    dump(d,'failure_records',failures);dump(d,'paired_draws',draws)
    ix=m.set_index(keys,verify_integrity=True)
    changes=[];core_rows=[];par=[];plots=[];eye=[]
    for s in SLOTS:
        traj=t[t.slot==s].set_index('iteration');start=traj.loc[0];end=traj.loc[50]
        for key in ORDER:
            par.append(dict(slot=s,parameter=key,initial_si=start[key],final_si=end[key],delta_si=end[key]-start[key],
                            relative_pct=100*(end[key]/start[key]-1),unit=SPEC[ORDER.index(key)]['unit']))
        for label in ['test','confirm']:
            init=(label,'C',s,0);fin=(label,'C',s,50)
            x,y=ix.loc[init],ix.loc[fin]
            changes+=paired(idx,init,fin,'C_0_to_50')
            info=dict(cohort=label,slot=s,sample_id=P['samples'][s-3],difficulty=P['difficulty'][s-3],
                      accepted=int(traj.accepted.sum()),backtracks=int(traj.backtracks.sum()),
                      p1_initial=start.loss,p1_final=end.loss,p1_drop_pct=100*(1-end.loss/start.loss),
                      last5_p1_drop_pct=100*(1-end.loss/traj.loc[45,'loss']),parameter_hash0=start.parameter_hash,parameter_hash50=end.parameter_hash,
                      mse_drop=x.mse-y.mse,drop_pct=100*(1-y.mse/x.mse),lock_shift_ui=y.time_unwrapped-x.time_unwrapped,
                      circular_shift_ui=(y.time_unwrapped-x.time_unwrapped+.5)%1-.5)
            for k in METRICS+['success','runs','bit_errors','total_bits','symbol_errors','slip','capture_slip','reloss','false_lock','r0_d','gain','phase_mod','noise_gain']:
                info[k+'0']=x[k];info[k+'50']=y[k]
            core_rows.append(info)
            if s==6:
                for k in CP:
                    changes+=paired(idx,(label,'historical05',6,k),(label,'C',6,k),'historical05_to_C')
                for k in [5,10,20]:
                    changes+=paired(idx,(label,'C',6,k),fin,'C_intermediate_to_50')
                changes+=paired(idx,(label,'historical05',6,0),(label,'historical05',6,50),'historical05_0_to_50')
    core_table=pd.DataFrame(core_rows)
    dump(d,'core_results',core_table);dump(d,'parameters',par);dump(d,'paired_changes',changes)
    outliers(d,core_table)
    wide=[]
    for row in m.itertuples():
        q=ix.loc[(row.cohort,row.route,row.slot,0)]
        wide.append(dict(drop_pct=100*(1-row.mse/q.mse),lock_shift_ui=row.time_unwrapped-q.time_unwrapped))
    m=m.reset_index(drop=True).join(pd.DataFrame(wide))
    cols=['slot','iteration','parameter_hash',*ORDER]
    new=t[cols+['loss','tau','accepted','d','hit','branch_switch']].assign(route='C')
    old=get(r/'prepare','old006')[cols].assign(route='historical05')
    m=m.merge(pd.concat([new,old],ignore_index=True),on=['slot','iteration','route','parameter_hash'],validate='many_to_one')
    need(len(m)==60,'identities')
    dump(d,'receiver_metrics',m)
    dump(d,'case006',m[m.slot==6])
    for z in m.drop_duplicates(['route','slot','iteration']).itertuples():
        dest=r/('ends' if z.iteration in [0,50] else 'middle')
        k=f'{z.route}_{z.slot:03}_{z.iteration:02}'
        plots.append(get(dest/'ac',k).assign(route=z.route,slot=z.slot,iteration=z.iteration,parameter_hash=z.parameter_hash))
        if z.slot in [4,6] and z.route=='C' and z.iteration in [0,50]:
            for group in ['test','confirm']:
                eye.append(get(dest/'eyes',group+'_'+k).assign(cohort=group,slot=z.slot,iteration=z.iteration))
    dump(d,'frequency_response',pd.concat(plots,ignore_index=True))
    dump(d,'eye_data',pd.concat(eye,ignore_index=True))
    print(get(d,'groups')[['cohort','group','mean_drop_pct']].to_string(index=False))
    print(pd.DataFrame(changes).query("metric=='mse' and step1==50")[['cohort','slot','contrast','step0','relative_drop_pct','result']].to_string(index=False))

