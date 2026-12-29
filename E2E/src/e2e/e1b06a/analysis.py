from .noise import *
from scipy.stats import t as student, spearmanr,kendalltau
from itertools import combinations
FULL=KEY+['cohort']
PAIR=['slot','iteration','rx','snr','cohort']
def total(mc,keys):
    groups=mc.groupby(keys,as_index=False)
    stats=groups.agg(mc_mse=('mc_mse','mean'),mse_sd=('mc_mse','std'),mc_ber=('ber_mc','mean'),ber_sd=('ber_mc','std'),
       mc_ser=('ser_mc','mean'),input_ms=('input_ms','mean'),output_ms=('output_ms','mean'),output_sd=('output_ms','std'),
       sample_ms=('sample_ms','mean'),bit_errors=('bit_errors','sum'),symbol_errors=('symbol_errors','sum'),draws=('rep','size'))
    stats['total_bits']=stats.draws*32768
    stats['total_symbols']=stats.draws*16384
    return stats

def validate_mc(r,d):
    t=get(r/'analytic','analytic_metrics')
    t=t[t.candidate_uid.isin(MATRIX)]
    p=get(r/'manifest','circuit_index')
    ps=read(r/'manifest/experiment_manifest.json')['Ps']
    randoms=pd.concat([get(r/'mc','random_'+path) for path in ('P1','P2','P3')],ignore_index=True)
    base=randoms[randoms.iteration==0]
    def zero(arm):return base[base.design==arm].drop(columns='design').sort_values(KEY[1:]+['seed','rep']).reset_index(drop=True)
    pd.testing.assert_frame_equal(zero('04C'),zero('05'),check_exact=True)
    matched=total(randoms,KEY)
    mean=t.groupby(KEY,as_index=False)[['expected','ber_theory','ser_theory','output_var','gain','noise_mse']].mean()
    m=matched.merge(mean,on=KEY,validate='1:1')
    assert len(m)==92*3*14
    m['mse_diff']=m.mc_mse-m.expected
    m['mse_rel']=m.mse_diff/m.expected
    m['var_rel']=m.output_ms/m.output_var.where(m.output_var>0)-1
    m['ber_diff']=m.mc_ber-m.ber_theory
    m['expected_count']=m.ber_theory*m.total_bits
    m['ber_se']=np.maximum(m.ber_sd/np.sqrt(m.draws),np.sqrt(m.expected_count)/m.total_bits)
    m['ber_z']=m.ber_diff/m.ber_se.where(m.ber_se>0)
    m['main_ber_gate']=(m.expected_count>=N['ber_min_errors'])&(m.snr!='clean')
    # Independent white-noise realizations. Cluster by repetition across fixed transmitted data.
    avg=randoms.groupby(KEY+['rep'],as_index=False)[['mc_mse','output_ms','ber_mc']].mean()
    counts=avg.groupby(KEY,as_index=False).agg(rep_count=('rep','size'),repetition_sd=('mc_mse','std'),noise_sd=('output_ms','std'),ber_repeat_sd=('ber_mc','std'))
    m=m.merge(counts,on=KEY,validate='1:1')
    sem=m.repetition_sd/np.sqrt(m.rep_count)
    critical=student.ppf(.975,np.maximum(m.rep_count-1,1))
    m['mse_half95']=critical*sem
    m['power_half95']=critical*m.noise_sd/np.sqrt(m.rep_count)
    m['ber_half95']=critical*m.ber_repeat_sd/np.sqrt(m.rep_count)
    m['mse_inside95']=abs(m.mse_diff)<=m.mse_half95
    m['power_inside95']=abs(m.output_ms-m.output_var)<=m.power_half95
    m['ber_cluster_z']=m.ber_diff/np.maximum(m.ber_repeat_sd/np.sqrt(m.rep_count),np.sqrt(m.expected_count)/m.total_bits).replace(0,np.nan)
    # Raw draws have colored samples. Intervals use independent repetitions, never individual sample count.
    dump(d,'analytical_vs_monte_carlo',m)
    dump(d,'analytical_ber_validation',m[KEY+['expected_count','ber_theory','mc_ber','bit_errors','total_bits','ber_diff','ber_half95','ber_z','ber_cluster_z','main_ber_gate']])
    f=m[m.snr!='clean']
    print('MC gates',len(randoms),len(f),f.var_rel.abs().max(),f.mse_rel.abs().max(),f[f.main_ber_gate].ber_cluster_z.abs().max(),flush=True)
    assert f.var_rel.abs().max()<N['power_rel_gate'] and f.mse_rel.abs().max()<N['mse_rel_gate']
    assert f[f.main_ber_gate].ber_cluster_z.abs().max()<N['mc_z_gate']
    clean=m[m.snr=='clean']
    assert max(abs(clean.mse_diff))<1e-8 and max(abs(clean.expected_count-clean.bit_errors))<1e-7
    eye=['noisy_eh','noisy_ew','noisy_interp','eh1','eh2','eh3','ew1','ew2','ew3','m3','m1','p1','p3','sd_m3','sd_m1','sd_p1','sd_p3']
    stats=total(randoms,FULL).merge(randoms.groupby(FULL,as_index=False)[eye].mean(),on=FULL)
    combined=t.merge(stats,on=FULL,validate='1:1').merge(p,on=IX+['sample_id','parameter_hash','candidate_uid'],validate='m:1')
    combined['input_signal_rms']=np.sqrt(ps)
    combined['target_input_ms']=ps*combined.snr.map(ratio)
    combined['measured_input_snr']=10*np.log10(ps/combined.input_ms.where(combined.input_ms>0))
    combined['input_noise_rms']=np.sqrt(combined.input_ms)
    combined['mc_output_rms']=np.sqrt(combined.output_ms)
    combined['mc_calibrated_variance']=combined.gain**2*combined.sample_ms
    combined['mc_induced_mse']=combined.mc_mse-combined.clean_mse
    hist=get(HV,'communication_metrics').query("mode=='C_TG'")
    ref=combined[(combined.snr=='clean')&(combined.rx=='RX0')].set_index(IP+['cohort'])
    hist=hist.set_index(IP+['cohort']).loc[ref.index]
    assert max(abs(hist.eh-ref.noisy_eh))<1e-9 and max(abs(hist.ew-ref.noisy_ew))==0
    combined=combined.join(hist[['eh','ew','isi']].add_prefix('clean_'),on=IP+['cohort'])
    dump(d,'communication_metrics',combined)
    # Common draws guarantee covariances are retained in comparisons.
    cols=PAIR+['rep']
    a0=randoms[randoms.path=='P3'].groupby(['design',*cols],as_index=False)[['mc_mse','ber_mc']].mean()
    q=a0[a0.design=='04C'].merge(a0[a0.design=='05'],on=cols,validate='1:1')
    q['gap']=q.mc_mse_x-q.mc_mse_y
    q['ber_gap']=q.ber_mc_x-q.ber_mc_y
    paired=q.groupby(PAIR,as_index=False).agg(mc_gain=('gap','mean'),gain_sd=('gap','std'),reps=('rep','size'),mc_ber_gain=('ber_gap','mean'),ber_gain_sd=('ber_gap','std'))
    paired['paired_half95']=student.ppf(.975,np.maximum(1,paired.reps-1))*paired.gain_sd/np.sqrt(paired.reps)
    paired['paired_ber_half95']=student.ppf(.975,np.maximum(1,paired.reps-1))*paired.ber_gain_sd/np.sqrt(paired.reps)
    return combined,paired

def outliers(d,paired):
    out=[];loo=[];sums=[]
    for key,f in paired[paired.iteration==50].groupby(['cohort','rx','snr']):
        seedmode=dict(zip(['cohort','rx','snr'],key))
        assert len(f)==6
        f=f.set_index('slot').sort_index()
        for metric in ['gain','gain_pct','ber_gain','model_error','model_noise_rel','output_var_05','noise_slope_05','expected_05','mc_residual']:
            for tag,ids in GROUPS.items():
                x=f.loc[ids,metric]
                v=x.to_numpy()
                q1,med,q3=np.percentile(v,[25,50,75])
                mad=np.median(abs(v-med))
                mx=x.abs().idxmax()
                ss=v@v
                w=dict(**seedmode,metric=metric,group=tag,n=len(x),dominant=mx)
                for i,z in x.items():
                    dev=.67448975*(z-med)/mad if mad else (0 if z==med else np.nan)
                    out.append(dict(**w,slot=i,value=z,p25=q1,median=med,p75=q3,mad=mad,robust_z=dev,
                       iqr_flag=z<q1-1.5*(q3-q1) or z>q3+1.5*(q3-q1),mad_flag=abs(dev)>3.5,
                       mad_zero=mad==0,sq_share=z*z/ss if ss else 0.,max_abs=abs(z)==abs(x[mx])))
                for j in [0,*ids]:
                    y=v if not j else np.delete(v,ids.index(j))
                    line=dict(**w,removed=j,remaining=len(y),average=y.mean(),median=np.median(y),minimum=y.min(),
                            p25=np.percentile(y,25),p75=np.percentile(y,75),maximum=y.max(),rmse=np.mean(y*y)**.5,
                            mean_change=y.mean()-v.mean(),sign_flip=np.sign(y.mean())!=np.sign(v.mean()))
                    if j:loo.append(line)
                    if j in [0,mx]:sums.append(line)
    dump(d,'outlier_analysis',out);dump(d,'leave_one_out',loo);dump(d,'summary_regular_difficult_full',sums)


def comparison(d,t,paired):
    cols=IX+['rx','snr','cohort']
    a,b,c=[t[t.path==k].set_index(cols).sort_index() for k in ['P1','P2','P3']]
    diff=c[['expected','output_var','ber_theory','time','gain','noise_factor']].copy()
    for x,y,name in [(a,b,'12'),(b,c,'23'),(a,c,'13')]:
        for k in ['expected','noise_mse','clean_mse','output_var','ber_theory','time','gain']:
            diff[k+'_'+name]=x[k]-y[k]
        diff['noise_rel_'+name]=x.noise_factor/y.noise_factor-1
        diff['gain_rel_'+name]=x.gain/y.gain-1
    diff['direction_P1']=np.sign(a.expected.groupby(level=['design','slot','snr','cohort','rx']).diff())
    diff['direction_P2']=np.sign(b.expected.groupby(level=['design','slot','snr','cohort','rx']).diff())
    diff['direction_P3']=np.sign(c.expected.groupby(level=['design','slot','snr','cohort','rx']).diff())
    diff['cancellation']=diff.expected_12*diff.expected_23<0
    assert max(abs(diff.expected_12+diff.expected_23-diff.expected_13))<1e-13
    dump(d,'surrogate_noise_accuracy',diff.reset_index())
    ref=c.reset_index()
    keys=['slot','iteration','cohort','snr','rx']
    keep=keys+['expected','ber_theory','noise_slope','output_var','mc_ber','bit_errors','total_bits','noisy_eh','noisy_ew']
    z=ref[ref.design=='04C'][keep].merge(ref[ref.design=='05'][keep],on=keys,suffixes=('_04C','_05'),validate='1:1')
    z=z.merge(paired,on=keys,validate='1:1')
    z=z.merge(diff.loc['05'][['expected_13','noise_rel_13']].reset_index(),on=keys,validate='1:1')
    z['model_error']=z.expected_13
    z['model_noise_rel']=z.noise_rel_13
    z['gain']=z.expected_04C-z.expected_05
    z['gain_pct']=100*z.gain/z.expected_04C
    z['ber_gain']=z.ber_theory_04C-z.ber_theory_05
    z['ber_gain_pct']=100*z.ber_gain/z.ber_theory_04C.where(z.ber_theory_04C>0)
    z['strict']=np.sign(z.gain)
    z['engineering']=[compare(-u,x) for u,x in zip(z.gain,z.expected_04C)]
    z['mc_residual']=z.mc_gain-z.gain
    outliers(d,z)
    dump(d,'paired_04c_05_comparison',z)
    summary=[]
    for (co,rx,s),g in z[z.iteration==50].groupby(['cohort','rx','snr']):
        for tag,slots in GROUPS.items():
            f=g[g.slot.isin(slots)]
            summary.append(dict(cohort=co,rx=rx,snr=s,group=tag,n=len(f),old=f.expected_04C.mean(),new=f.expected_05.mean(),
                diff=f.gain.mean(),pct=100*f.gain.sum()/f.expected_04C.sum(),avg_pct=f.gain_pct.mean(),median_pct=f.gain_pct.median(),
                wins=(f.engineering=='improved').sum(),ties=(f.engineering=='tie').sum(),losses=(f.engineering=='worse').sum(),
                strict_wins=(f.gain>0).sum(),strict_losses=(f.gain<0).sum(),ber_old=f.ber_theory_04C.mean(),ber_new=f.ber_theory_05.mean(),
                ber_wins=(f.ber_gain>0).sum(),old_count=f.bit_errors_04C.sum(),new_count=f.bit_errors_05.sum(),bits=f.total_bits_05.sum()))
    dump(d,'snr_sensitivity',summary)
    rxcols=['expected','gain','time','ber_theory','noise_mse','clean_mse','mc_mse','mc_ber','noisy_eh','noisy_ew']
    idx=IP+['cohort','snr']
    u,v=[t[t.rx==name][idx+rxcols] for name in RXS]
    rec=u.merge(v,on=idx,suffixes=('_0','_1'),validate='1:1')
    rec['improvement_pct']=100*(1-rec.expected_1/rec.expected_0)
    rec['ber_improvement']=rec.ber_theory_0-rec.ber_theory_1
    dump(d,'receiver_comparison',rec)
    for label,slots in [('001_002',[1,2]),('003',[3]),('004_006',[4,6]),('005',[5])]:
        dump(d,'case'+label+'_analysis',ref[ref.slot.isin(slots)])
    return ref

def ranks(d,t):
    ranking=[];best=[];changes=[]
    for (arm,co,rx),g in t.groupby(['design','cohort','rx']):
        base=dict(design=arm,cohort=co,rx=rx)
        clean=g[(g.path=='P3')&(g.snr=='clean')].set_index(['slot','iteration']).expected
        for s,h in g.groupby('snr'):
            key=dict(**base,snr=s)
            a,b,c=[h[h.path==k].set_index(['slot','iteration']).sort_index() for k in ['P1','P2','P3']]
            end=[e.expected.unstack()[50] for e in [a,b,c]]
            first=clean.unstack()[50]
            q=end[2]
            def order(y):return '|'.join(f'{i:03d}' for i in y.sort_values().index)
            for name,y in zip(['clean','P1','P2','P3'],[first,*end]):
                choice=y.idxmin()
                ranking.append(dict(**key,selector=name,rank=order(y),reference=order(q),top1=choice,top2=y.nsmallest(2).index[-1],
                    top3=y.nsmallest(3).index[-1],spearman=spearmanr(y,q).statistic,kendall=kendalltau(y,q).statistic,
                    regret=q[choice]-q.min(),regret_pct=100*(q[choice]/q.min()-1)))
            for i,j in combinations(range(1,7),2):
                changes.append(dict(**key,i=i,j=j,clean_gap=first[i]-first[j],gap=q[i]-q[j],
                   reversal=(first[i]-first[j])*(q[i]-q[j])<0))
            for slot in range(1,7):
                w=c.loc[slot];m=w.expected;old=clean.loc[slot]
                bs=m.idxmin();bp=a.loc[slot].expected.idxmin();b2=b.loc[slot].expected.idxmin()
                best.append(dict(**key,slot=slot,best=bs,clean_best=old.idxmin(),P1_best=bp,P2_best=b2,
                   P1_regret=m[bp]-m[bs],P2_regret=m[b2]-m[bs],best_mse=m[bs],final=m[50],final_regret=m[50]-m[bs],
                   final_regret_pct=100*(m[50]/m[bs]-1),gain_after20=m[20]-m[50],
                   clean_better_noisy_worse=((old.diff()<0)&(m.diff()>0)).sum(),ber_best=w.ber_theory.idxmin()))
    dump(d,'ranking_by_snr',ranking);dump(d,'best_checkpoint_by_snr',best);dump(d,'ranking_reversal',changes)

def crossings(d,ref):
    rows=[]
    def cross(x,y,scope):
        da=x.clean_mse-y.clean_mse;db=x.noise_slope-y.noise_slope
        if da*db>=0:return
        root=10*np.log10(-db/da)
        def eval0(s):return x.clean_mse+x.noise_slope*ratio(s)-y.clean_mse-y.noise_slope*ratio(s)
        left,mid,right=map(eval0,[root-.1,root,root+.1])
        assert left*right<0 and abs(mid)<1e-8
        rows.append(dict(scope=scope,cohort=x.cohort,arm1=x.design,arm2=y.design,slot1=x.slot,slot2=y.slot,t1=x.iteration,t2=y.iteration,
           clean_delta=da,slope_delta=db,snr_db=root,in_scan=10<=root<=35,gap_low=left,gap_at=mid,gap_high=right))
    for co,z in ref[(ref.rx=='RX0')&(ref.snr=='clean')].groupby('cohort'):
        for arm,g in z.groupby('design'):
            for x,y in combinations(g[g.iteration==50].sort_values('slot').itertuples(),2):cross(x,y,'circuit')
            for slot,w in g.groupby('slot'):
                for x,y in combinations(w.sort_values('iteration').itertuples(),2):cross(x,y,'step')
        for _,g in z.groupby(['slot','iteration']):
            x,y=g.sort_values('design').itertuples()
            cross(x,y,'arm')
    dump(d,'crossing_snr',rows)
    w=ref[(ref.rx=='RX0')&(ref.cohort=='test')&(ref.snr=='20')].sort_values(IX).copy()
    for k in ['peaking_db','gain28_db','ctle_enbw_hz','noise_factor','enhancement','noise_mse','isi','expected','ber_theory','clean_mse']:
        w['delta_'+k]=w.groupby(['design','slot'])[k].diff()
    w['tradeoff']=(w.delta_peaking_db>0)&(w.delta_isi<0)&(w.delta_enhancement>0)
    dump(d,'feature_tradeoff',w)
    assoc=[]
    for arm,u in w[w.iteration==50].groupby('design'):
        for x in ['peaking_db','peak_hz','low_db','gain28_db','ctle_enbw_hz']:
            for y in ['noise_factor','enhancement','isi','expected','ber_theory']:
                assoc.append(dict(design=arm,feature=x,response=y,n=6,spearman=spearmanr(u[x],u[y]).statistic))
    dump(d,'feature_association',assoc)

def analysis(r):
    with stage(r,'analysis') as d:
        t,p=validate_mc(r,d)
        ref=comparison(d,t,p)
        ranks(d,t)
        crossings(d,ref)
        print(get(d,'snr_sensitivity').query("cohort=='test' and rx=='RX0' and group=='Full'").to_string(index=False))

