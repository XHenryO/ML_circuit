from inputs import *
from scipy.stats import pearsonr,spearmanr
from measure import delay,rms
main=['mag_rmse','phase_rmse','complex_nrmse','delay_rmse']
aux=['mag_mae','mag_max','phase_mae','phase_p95','phase_max','phase_bias','complex_rmse','complex_pct','complex_max','real_rmse','imag_rmse','real_nrmse','imag_nrmse','delay_mae','delay_p95','delay_max','delay_bias']
points=['lf_gain_error','peak_gain_error','peak_freq_error_hz','mag_28','phase_28','delay_28']
def groups(x):
    yield 'All',x
    for split in ['train','val','test']:yield split,x[x.split==split]
    for p in [True,False]:
        g=x[x.numeric_op_pass==p]
        yield ('Pass' if p else 'Fail'),g
        yield ('test_Pass' if p else 'test_Fail'),g[g.split=='test']
def flags(v):
    q1,med,q3=np.quantile(v,[.25,.5,.75])
    mad=np.median(abs(v-med))
    return v>q3+1.5*(q3-q1),(mad>0)&(.67448975*(v-med)>3.5*mad)
def stats(h,labels,attributes):
    out=[]
    for key in labels:
        g=h[h[key].notna()]
        v=g[key].to_numpy()
        if not len(v):continue
        if key in points:v=abs(v)
        q=np.quantile(v,[.5,.9,.95,.99])
        i,m=flags(v)
        pooled=None
        if key in ['complex_nrmse','complex_pct']:
            pooled=np.sqrt(g.complex_sse.sum()/g.reference_energy.sum())*(100 if key=='complex_pct' else 1)
        elif key.endswith('_nrmse'):pooled=np.sqrt((g[key]**2*g.reference_energy).sum()/g.reference_energy.sum())
        elif key.endswith('_rmse'):pooled=np.sqrt(np.average(v**2,weights=g.points))
        elif key in points:pooled=rms(v)
        elif key.endswith(('_mae','_bias')):pooled=np.average(v,weights=g.points)
        elif key.endswith('_max'):pooled=v.max()
        out.append(dict(**attributes,metric=key,n_total=len(h),n=len(v),mean=v.mean(),median=q[0],std=v.std(),p90=q[1],p95=q[2],p99=q[3],worst=v.max(),pooled=pooled,iqr=i.sum(),mad=m.sum(),outlier=(i|m).sum()))
    return out
def analyze(R,Q):
    results=[];bandrows=[];dec=[];o=[];worst=[];corr=[];check=[];hist=[];st=[];allx=[];allz=[];freq=[];ref=[];rates=[];mask=[];effects=[];signs=[]
    rng=np.random.default_rng(cfg['seed'])
    for t in REG:
        p=R/t
        x=csv(p/'samples.csv')
        z=csv(p/'roots.csv')
        allz.append(z)
        freq.append(csv(p/'freq.csv'))
        v=read(p/'checks.json')
        check.append(dict(topology=t,**v['internal']))
        ref.append(dict(topology=t,**v['reference']))
        expected=csv(H/t/'metrics.csv')
        for name,g in x.groupby('split'):
            row=expected[(expected.model==REG[t]['model'])&(expected.group=='Full')&(expected.split==name)&(expected.band=='full')]
            hist.append(dict(topology=t,split=name,original=row['mean'].item(),new=g.mag_rmse.mean(),delta=g.mag_rmse.mean()-row['mean'].item(),max_uid_delta=g.internal_delta_db.max()))
        for col in main:
            i,m=flags(x[col].values)
            x[col+'_outlier']=i|m
        x['small_mag_large_phase']=(x.mag_rmse<=cfg['small_mag_db'])&(x.phase_rmse>cfg['large_phase_deg'])
        x['small_phase_large_delay']=(x.phase_rmse<=cfg['small_phase_deg'])&(x.delay_rmse>cfg['large_delay_ps'])
        x['accurate_unstable']=(x.phase_rmse<=cfg['small_phase_deg'])&(x.mag_rmse<=cfg['small_mag_db'])&~x.stable
        allx.append(x)
        for name,g in groups(x):
            base=dict(topology=t,scope=name)
            for label,h in [('Full',g),*g.groupby('difficulty')]:
                results.extend(stats(h,main+aux+points,dict(**base,category=label)))
            dec.append(dict(**base,n=len(g),amplitude_sse=g.amplitude_sse.sum(),phase_sse=g.phase_sse.sum(),phase_share=g.phase_sse.sum()/g.complex_sse.sum(),mag_share=g.amplitude_sse.sum()/g.complex_sse.sum(),phase_share_sample_mean=g.phase_share.mean(),phase_dominant_n=(g.phase_share>.5).sum()))
            signs.append(dict(**base,n=len(g),same_polarity=g.polarity_ok.sum(),sign_pct=g.polarity_ok.mean()*100,phase_bias=g.phase_bias.mean(),phase28_bias=g.phase_28.mean(),phase28_positive=(g.phase_28>0).sum(),delay28_bias=g.delay_28.mean(),op_pass=g.numeric_op_pass.sum(),small_mag_large_phase=g.small_mag_large_phase.sum(),small_phase_large_delay=g.small_phase_large_delay.sum(),accurate_unstable=g.accurate_unstable.sum(),unwrap_warning=g.unwrap_warning.sum()))
            st.append(dict(**base,n=len(g),stable=g.stable.sum(),stable_pct=g.stable.mean()*100,strict=g.strictly_proper.sum(),proper=g.proper.sum(),rhp_poles=g.rhp_poles.sum(),rhp_zeros=g.rhp_zeros.sum(),rhp_zero_designs=(g.rhp_zeros>0).sum(),near_axis=g.near_axis.sum(),high_designs=(g.high_poles>0).sum(),high_poles=g.high_poles.sum(),highest_hz=g.highest_pole_hz.max(),min_damping=g.min_damping.min(),max_real=g.pole_real_max.max(),near_pair=g.near_pair.sum(),min_tau_s=g.tau_s.min(),max_tau_s=g.tau_s.max(),suspect=g.suspect.sum(),max_residual=g.normalized_residual.max(),max_root_crosscheck=g.root_crosscheck_rel.max()))
            for k,thresholds in [('complex_pct',[1,2,3,5,10]),('phase_rmse',[.5,1,2,5]),('delay_rmse',[.5,1,5,10,100])]:
                for th in thresholds:rates.append(dict(**base,metric=k,threshold=th,n=len(g),passed=(g[k]<=th).sum(),pct=100*(g[k]<=th).mean()))
            for k in main:
                s=g[k];i,m=flags(s.values)
                share=s**2/(s**2).sum()
                num=g.complex_sse if k=='complex_nrmse' else s**2*g.points
                den=g.reference_energy if k=='complex_nrmse' else g.points
                loo=(s.sum()-s)/(len(s)-1)
                df=pd.DataFrame(dict(**base,uid=g.uid,metric=k,value=s,iqr=i,mad=m,share=share,severe=share>=.25,pooled_share=num/num.sum(),mean=s.mean(),loo=loo,influence=s.mean()-loo,pooled=np.sqrt(num.sum()/den.sum()),loo_pooled=np.sqrt((num.sum()-num)/(den.sum()-den))))
                worst.append(df.nlargest(cfg['top_k'],'value'))
                if name in ['All','test']:o.append(df)
            if name in ['All','test','Pass','Fail']:
                params=[*REG[t]['order'],'drop_v','peak_db','peak_hz','cutoff_hz','ref_min_db']+(['cancel_ratio'] if t=='CTLE-Path' else [])
                for i,k in enumerate(main):
                    for a in main[i+1:]+params:
                        v=g[[k,a]].dropna()
                        if len(v)<3 or (v.nunique()<2).any():continue
                        corr.append(dict(**base,x=k,y=a,n=len(v),pearson=pearsonr(v[k],v[a]).statistic,spearman=spearmanr(v[k],v[a]).statistic))
            if name in ['All','test']:
                a=g[g.numeric_op_pass];b=g[~g.numeric_op_pass]
                for k in main:
                    av=a[k].values;bv=b[k].values
                    def boot(v):return np.concatenate([rng.choice(v,(200,len(v))).mean(1) for _ in range(10)])
                    lo,hi=np.quantile(boot(bv)-boot(av),[.025,.975])
                    effects.append(dict(**base,metric=k,pass_n=len(a),fail_n=len(b),pass_mean=av.mean(),fail_mean=bv.mean(),fail_minus_pass=bv.mean()-av.mean(),ci_lo=lo,ci_hi=hi))
        for fn in [*cfg['bands_ghz'],'near28','mask-30','mask-40','mask-50']:
            q=csv(p/(fn+'.csv.gz'))
            assert q.uid.equals(x.uid)
            for name,g in groups(x):
                v=q.loc[g.index]
                base=dict(topology=t,scope=name,band=fn)
                bandrows.extend(stats(v,main+aux,dict(**base,hz_low=v.min_hz.min() if 'min_hz' in v else 1e5,hz_high=v.max_hz.max() if 'max_hz' in v else 1e11)))
                if fn.startswith('mask'):
                    mask.append(dict(**base,total=len(g)*1201,excluded=(1201-v.points).sum(),excluded_pct=100*(1-v.points.mean()/1201),affected=(v.points<1201).sum()))
    frame=pd.concat(allx,ignore_index=True)
    sums=pd.DataFrame(results)
    full=sums[sums.category=='Full']
    for k,rows in dict(implementation_validation=check,spectre_consistency=ref,historical_regression=hist,summary_by_topology=full[full.scope=='All'],summary_by_split=full[full.scope.isin(['train','val','test'])],summary_by_op=full[full.scope.str.contains('Pass|Fail')],summary_by_band=bandrows,summary_regular_difficult_full=sums,per_sample_metrics=frame,frequency_error_statistics=pd.concat(freq),complex_error_decomposition=dec,stability_summary=st,pole_zero_metrics=pd.concat(allz),outlier_analysis=pd.concat(o),worst_samples=pd.concat(worst),correlation_analysis=corr,mask_sensitivity=mask,thresholds=rates,diagnostics=signs,op_bootstrap=effects).items():
        table(Q/(k+'.csv'),rows)
    assert max(abs(v['delta']) for v in hist)<1e-10
    return frame
