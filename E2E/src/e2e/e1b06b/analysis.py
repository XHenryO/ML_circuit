from .common import *
from .simulation import trials,candidates,folder
from .scoring import REPLAY,PERIODS
from .metrics import SYNC
from scipy.stats import t as student, spearmanr,kendalltau
KEY=['case','snr','cohort','receiver']
GROUPS={'Regular':[1,2,3,4],'Difficult':[5,6],'Full':list(range(1,7)),'Trajectory_subset':[3,4,5,6]}
def verify_parts(r):
    for name in ['acquisition','frequency','noisy','matrix','extra']:
        for z in get(r/('matrix' if name=='extra' else name),name+'_parts').itertuples():
            p=r/'pieces'/z.stage/z.case
            check(p/'checksums.sha256',z.h);verify(p)
def long_tables(r,d):
    tables=[];frames=[]
    for label in ['acquisition','frequency']:
        for k in REP:
            home=r/'pieces'/label/k
            g=get(home,'trials')
            assert len(g)==len(get(home,'trace_index'))
            tables.append(g)
            a=get(home,'traces')
            j=(a.ui%512==0)|((a.case.isin(['05_003_00','05_005_50','05_006_50']))&(a.snr=='20')&(a.ui<8192)&((a.ppm==0)|(a.initial==0)))
            frames.append(a[j])
    dump(d,'clock_traces',pd.concat(frames))
    t=pd.concat(tables,ignore_index=True)
    assert len(t)==19392 and (t.min_spacing>0).all()
    core='case seed rep snr ppm initial'.split()
    m=core+SYNC+' failure mse ber ser bit_errors total_bits symbol_errors oracle_mse oracle_ber oracle_errors oracle_bits'.split()
    dump(d,'cdr_acquisition',t[t.ppm==0][m])
    dump(d,'cdr_frequency_tracking',t[t.ppm!=0][m])
    z=t.groupby(['case','snr','ppm'],as_index=False)
    summary=z.agg(n=('lock','size'),success=('lock','sum'),rate=('lock','mean'),internal=('internal','sum'),false_lock=('false_lock','sum'),
        loss=('reloss','sum'),slips=('slip','sum'),capture_slips=('capture_slip','sum'),wraps=('wraps','sum'),median_lock=('first_lock','median'),
        p95_lock=('first_lock',lambda u:u.quantile(.95)),max_lock=('first_lock','max'),jitter=('jitter','mean'),phase_delta=('phase_delta','mean'),
        pp=('phase_pp','mean'),residual_ppm=('residual_ppm','mean'),max_residual=('residual_ppm',lambda u:u.abs().max()),
        compensation=('compensated_ppm','mean'),mse=('mse','mean'),oracle_mse=('oracle_mse','mean'),ber=('ber','mean'),oracle_ber=('oracle_ber','mean'),
        errors=('bit_errors','sum'),bits=('total_bits','sum'),oracle_errors=('oracle_errors','sum'),oracle_bits=('oracle_bits','sum'))
    dump(d,'cdr_lock_summary',summary)
    return t
def aggregate(t,keys):
    ag={k:'mean' for k in ['lock','internal','false_lock','jitter','first_lock','phase_std','phase_pp','phase_p95','phase_p99','phase_delta','time_unwrapped','residual_ppm','compensated_ppm','valid','transitions','early','late','no_info','sat','max_gap','reloss']}
    ag.update({k:'sum' for k in ['slip','lost','duplicate','capture_slip','wraps']})
    for p in PERIODS:
        ag.update({p+k:'mean' for k in ['mse','ber','ser','eye_height','eye_width','eh1','eh2','eh3']})
        ag.update({p+k:'sum' for k in ['bit_errors','total_bits','symbol_errors']})
        ag[p+'max_burst']='max'
    g=t.groupby(keys,sort=False)
    a=g.agg(ag)
    a['attempts']=g.size()
    a['successes']=g.lock.sum(min_count=1)
    a['first_lock']=t[t.first_lock>0].groupby(keys).first_lock.mean()
    static=a.index.get_level_values('receiver')!='R2'
    a.loc[static,['slip','lost','duplicate','capture_slip','wraps']]=np.nan
    for p in PERIODS:
        a[p+'zero_iid95']=-np.expm1(np.log(.05)/a[p+'total_bits'].where(a[p+'bit_errors']==0))
    return a.reset_index()
def repeat_data(t):
    k=KEY+['seed','rep']
    z=t.groupby(k,sort=False)
    out=z.agg(mse=('mse','mean'),ber=('ber','mean'),bit_errors=('bit_errors','sum'),total_bits=('total_bits','sum'),symbol_errors=('symbol_errors','sum'),n=('mse','size'),rate=('lock','mean'),jitter=('jitter','mean')).reset_index()
    return out
def uncertainty(t):
    a=t.groupby(KEY+['rep'])[['mse','ber']].mean()
    g=a.groupby(level=KEY)
    out=g.size().to_frame('repetitions')
    for k in ['mse','ber']:
        out[k+'_sd']=g[k].std()
        out[k+'_half95']=out[k+'_sd']*student.ppf(.975,out.repetitions-1)/np.sqrt(out.repetitions)
    return out
def trials_all(r):
    parts=[trials(r,k) for k in candidates(r)]
    for f in list(parts):
        k=f.case.iloc[0]
        if k.endswith('_00'):parts.append(f.assign(case=k.replace('05_','04C_',1)))
    t=pd.concat(parts,ignore_index=True)
    assert t.case.nunique()==64 and not t.duplicated(KEY+['seed','rep','initial']).any()
    return t
def metadata(r,z):
    p=index(r)[['case','design','slot','iteration','job_id','sample_id','parameter_hash','power_mW','peaking_db']]
    return z.merge(p,on='case',validate='m:1')
def pairs(d,draws,extra):
    res=[]
    for tag,x in [('main',draws),('extended',extra)]:
        t=x.groupby(['case','snr','cohort','receiver','rep'])[['mse','ber']].mean().reset_index()
        for (s,co,rec),g in t.groupby(['snr','cohort','receiver']):
            keys=set(g.case)
            tab=g.pivot(index='rep',columns='case',values=['mse','ber'])
            ps=[('arm',k,k.replace('04C_','05_',1)) for k in sorted(keys) if k.startswith('04C_')]
            ps.extend([('change','05_003_00','05_003_50'),('change','05_005_15','05_005_50'),('change','04C_005_15','04C_005_50'),
                ('change','05_006_10','05_006_50'),('ranking','05_004_50','05_006_50')])
            for end in [False,True]:
                sort=tab.mse.mean().sort_values()
                sort=sort[~sort.index.str.startswith('04C_')|~sort.index.str.endswith('_00')]
                if end:sort=sort[sort.index.str.endswith('_50')]
                if len(sort)>1:ps.append(('end_top' if end else 'top',*sort.index[:2]))
            for group,i,j in ps:
                if not {i,j}<=keys:continue
                u=dict(panel=tag,cohort=co,receiver=rec,snr=s,scope=group,first=i,second=j,n=len(tab))
                for k in ['mse','ber']:
                    v=tab[k][i]-tab[k][j]
                    u[k+'_diff']=v.mean()
                    u[k+'_sd']=v.std()
                    u[k+'_half95']=v.std()/np.sqrt(len(v))*student.ppf(.975,len(v)-1)
                u['gain_pct']=100*u['mse_diff']/tab.mse[i].mean()
                res.append(u)
    dump(d,'paired_intervals',res)
def diagnostics(d,z):
    out=[];loo=[];summ=[];end=z[(z.iteration==50)&(z.snr!='10')]
    for (rec,co,s),g in end.groupby(['receiver','cohort','snr']):
        a,b=[g[g.design==k].set_index('slot') for k in ['04C','05']]
        for group,ids in GROUPS.items():
            x=a.loc[ids];y=b.loc[ids]
            w=dict(receiver=rec,cohort=co,snr=s,group=group,n=len(ids))
            for metric,values in [('gain',x.mse-y.mse),('mse_04C',x.mse),('mse_05',y.mse),('ber_gain',x.ber-y.ber),('ber_05',y.ber),
                    ('cdr_jitter',y.jitter),('failure_rate',1-y.lock),('phase_error',y.phase_delta.abs())]:
                if values.isna().all():continue
                v=values.to_numpy();q1,med,q3=np.percentile(v,[25,50,75]);mad=np.median(abs(v-med))
                for j,i in enumerate(ids):
                    val=v[j];h=np.delete(v,j)
                    score=.67448975*(val-med)/mad if mad else np.nan
                    out.append(dict(**w,metric=metric,slot=i,value=val,minimum=min(v),maximum=max(v),p25=q1,median=med,p75=q3,
                        p90=np.percentile(v,90),p95=np.percentile(v,95),p99=np.percentile(v,99),mad=mad,z=score,mad_zero=mad==0,iqr=q3-q1,
                        flag=abs(score)>3.5 or val<q1-1.5*(q3-q1) or val>q3+1.5*(q3-q1),sq_share=val**2/(v@v) if v@v else 0))
                    loo.append(dict(**w,metric=metric,removed=i,average=v.mean(),without=h.mean(),change=h.mean()-v.mean(),sign_flip=np.sign(v.mean())!=np.sign(h.mean())))
            tol=np.maximum(1e-6,.001*x.mse)
            summ.append(dict(**w,mse_04C=x.mse.mean(),mse_05=y.mse.mean(),gain=(x.mse-y.mse).mean(),pct=100*(1-y.mse.mean()/x.mse.mean()),
                wins=(x.mse-y.mse>tol).sum(),ties=(abs(x.mse-y.mse)<=tol).sum(),losses=(x.mse-y.mse< -tol).sum(),
                median_pct=np.median(100*(1-y.mse/x.mse)),ber_04C=x.ber.mean(),ber_05=y.ber.mean(),errors_04C=x.bit_errors.sum(),
                errors_05=y.bit_errors.sum(),bits=x.total_bits.sum(),lock_04C=x.lock.mean(),lock_05=y.lock.mean()))
    dump(d,'outlier_analysis',out);dump(d,'leave_one_out',loo);dump(d,'summary_regular_difficult_full',summ)
def ranks(r,d,z):
    f=z[z.snr!='10'].copy()
    f['eligible']=~(f.case.str.startswith('04C_')&(f.iteration==0))
    f['endpoint']=f.iteration==50
    t=f.groupby(['design','slot','receiver','cohort','snr'])
    f['within']=t.mse.rank(method='min')
    f['within_ber']=t.ber.rank(method='min')
    f['regret']=f.mse-t.mse.transform('min')
    f['regret_pct']=100*f.regret/t.mse.transform('min')
    f['scope']=np.where(f.slot<3,'only_step50','trajectory')
    dump(d,'optimization_trajectory_reassessment',f)
    dump(d,'best_checkpoint_by_receiver',f[(f.within==1)|(f.within_ber==1)])
    rank=[];corr=[]
    for (rec,co,s),q in f.groupby(['receiver','cohort','snr']):
        for arm in ['04C','05','both']:
            a=q[q.eligible] if arm=='both' else q[q.design==arm]
            for where,w in [('all',a),('end',a[a.endpoint])]:
                sub=w.copy()
                sub['population']=arm;sub['set']=where
                sub['mse_rank']=w.mse.rank(method='min');sub['ber_rank']=w.ber.rank(method='min')
                rank.append(sub)
    t=pd.concat(rank,ignore_index=True)
    keys=['population','set','cohort','snr']
    for labels,g in t.groupby(keys):
        a=g.pivot(index='case',columns='receiver',values='mse')
        for rec in ['R0','R1','R1-G']:
            choice=a[rec].idxmin()
            corr.append(dict(zip(keys,labels),receiver=rec,spearman=spearmanr(a[rec],a.R2).statistic,kendall=kendalltau(a[rec],a.R2).statistic,
                selected=choice,r2_best=a.R2.idxmin(),regret_pct=100*(a.loc[choice,'R2']/a.R2.min()-1)))
    dump(d,'rank_agreement',corr)
    dump(d,'circuit_ranking',t['case population set cohort snr receiver mse mse_rank ber ber_rank bit_errors total_bits eye_height jitter lock job_id'.split()])
    w=t[(t.mse_rank==1)&(t.cohort=='test')].merge(index(r).drop(columns=['design','slot','iteration','job_id','sample_id','parameter_hash','power_mW','peaking_db']),on='case')
    dump(d,'selected_candidates',w)
def alignment(d,z):
    keys=['case','snr','cohort']
    a=z.pivot(index=keys,columns='receiver',values=['mse','ber','bit_errors','total_bits','eye_height','eye_width'])
    a.columns=['_'.join(i) for i in a.columns]
    for k in ['R0','R1','R1-G']:
        a['delta_'+k]=a.mse_R2-a['mse_'+k]
        a['relative_'+k]=100*a['delta_'+k]/a['mse_'+k]
    dump(d,'receiver_comparison',a.reset_index())
def analysis(r,d):
    verify_parts(r)
    l=long_tables(r,d)
    t=trials_all(r)
    keys=get(r/'matrix','extra_parts').case.tolist()
    plus=pd.concat([trials(r,k,True) for k in keys],ignore_index=True)
    ext=pd.concat([t[(t.cohort=='test')&t.case.isin(keys)&t.snr.isin(['25','20'])],plus],ignore_index=True)
    assert ext.rep.nunique()==32 and ext.groupby(KEY+['seed','initial']).size().eq(32).all()
    print('records',len(t),len(l),len(plus),flush=True)
    stream=pd.concat([get(r/'pieces'/name/REP[0],'streams') for name in ['acquisition','noisy','extra']]).drop_duplicates()
    assert stream.noise_hash.is_unique
    dump(d,'random_streams',stream)
    draw=repeat_data(t);extdraw=repeat_data(ext)
    dump(d,'per_draw',draw)
    dump(d,'additional_draws',extdraw)
    z=metadata(r,aggregate(t,KEY).join(uncertainty(draw),on=KEY))
    assert (abs(z.ber-z.bit_errors/z.total_bits)<1e-13).all()
    diagnostics(d,z)
    ranks(r,d,z)
    pairs(d,draw,extdraw)
    alignment(d,z)
    dump(d,'communication_metrics',z)
    dump(d,'extended_comparison',metadata(r,aggregate(ext,KEY).join(uncertainty(extdraw),on=KEY)))
    dump(d,'locked_only',aggregate(t[t.lock==1],KEY))
    dump(d,'cdr_steady_state',z[z.receiver=='R2'])
    dump(d,'phase_dependence',t[t.receiver=='R2'].groupby(['case','cohort','snr','initial'],as_index=False).agg(
        attempts=('lock','size'),success=('lock','sum'),lock_time=('first_lock','mean'),mse=('mse','mean'),
        jitter=('jitter','mean'),ber=('ber','mean'),errors=('bit_errors','sum'),bits=('total_bits','sum'),lag_min=('lag','min'),lag_max=('lag','max')))
    fail=[]
    for name,g in [('long',l),('short',t[~t.case.str.match('04C_.+_00')]),('additional',plus)]:
        h=g[(g.receiver=='R2')&((g.lock==0)|g.failure.notna())].copy()
        fail.append(h.assign(panel=name))
    f=pd.concat(fail,ignore_index=True)
    dump(d,'failure_cases',f)
    print(f.groupby(['panel','failure']).size().head(15),flush=True)
    for i in range(3,7):dump(d,'case%03d_analysis'%i,z[z.slot==i])
    replay=t[(t.receiver=='R2')&t.case.str.contains('_006_')].groupby(KEY,as_index=False)[REPLAY+['mse','phase_delta','jitter']].mean()
    assert max(abs(replay.dynamic_clean+replay.dynamic_noise+replay.cross-replay.mse))<1e-10
    dump(d,'timing_replay',replay)
    data=[]
    for title,g in [('long',l),('short',t[~t.case.str.match('04C_.+_00')]),('additional',plus)]:
        for (co,s,rx),a in g.groupby(['cohort','snr','receiver']):
            data.append(dict(panel=title,cohort=co,snr=s,receiver=rx,runs=len(a),accepted=a.lock.sum(min_count=1),
                counted_bits=a.total_bits.sum(),slips=a.slip.sum(min_count=1),lost_lock=a.reloss.sum(min_count=1)))
    dump(d,'scale',data)

