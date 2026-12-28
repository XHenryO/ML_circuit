from score01 import *
from statistics_e1 import aux,points
BANDS=['full','low','mid','core','high','link','near28','mask30','mask40','mask50']
MTR=MAIN+['link_complex_pct','high_complex_pct','complex28_pct','interp28_pct','link_delay_rmse']
def scopes(x):
    yield 'All',x
    for k in ['train','val','test']:yield k,x[x.split==k]
    for flag,label in [(True,'Pass'),(False,'Fail')]:
        g=x[x.numeric_op_pass==flag]
        yield label,g
        for s in ['test','val','train']:yield s+'_'+label,g[g.split==s]
def stats(g,k,meta,band='full'):
    pref='' if band=='full' else band+'_'
    raw=g[pref+k].values
    ok=np.isfinite(raw)
    if not ok.any():return
    v=raw[ok]
    if k in points+['cutoff_error_hz','interp28_mag','interp28_phase','interp28_delay']:v=abs(v)
    q=np.quantile(v,[.25,.5,.75,.9,.95,.99])
    mad=np.median(abs(v-q[1]))
    flag=(v>q[2]+1.5*(q[2]-q[0]))|((mad>0)&(.67448975*(v-q[1])>3.5*mad))
    pooled=None
    if k in ['complex_nrmse','complex_pct']:
        pooled=np.sqrt(g[pref+'complex_sse'].sum()/g[pref+'reference_energy'].sum())*(100 if k.endswith('pct') else 1)
    elif k.endswith('_rmse'):pooled=np.sqrt(np.average(v*v,weights=g[pref+'points'].values[ok]))
    elif k.endswith('_nrmse'):pooled=np.sqrt(np.average(v*v,weights=g.reference_energy.values[ok]))
    elif k.endswith('_max'):pooled=v.max()
    elif k.endswith(('_mae','_bias')):pooled=v.mean()
    return dict(**meta,metric=k,n_total=len(raw),n=len(v),mean=v.mean(),median=q[1],std=v.std(),p90=q[3],p95=q[4],p99=q[5],worst=v.max(),pooled=pooled,outlier=flag.sum())
def paired(base,g,old,meta,rng):
    assert g.uid.equals(base.uid)
    for k,thr in zip(MTR,[.05,1.,1.,1.,1.,1.,1.,1.,1.]):
        a=base[k].values;b=g[k].values
        diff=a-b
        ci=[None,None]
        if meta['scope']=='test' and old=='V1':
            ci=np.quantile(rng.choice(diff,size=(C['bootstrap'],len(diff))).mean(1),[.025,.975])
        yield dict(**meta,baseline=old,metric=k,n=len(a),old=a.mean(),new=b.mean(),mean_improvement=diff.mean(),mean_absolute_change=abs(diff).mean(),median_improvement=np.median(diff),improvement_pct=100*diff.mean()/a.mean() if a.mean()>1e-12 else None,better_pct=(diff>0).mean()*100,worse_pct=(diff<0).mean()*100,large_worse=((b>1.5*a)&(-diff>thr)).sum(),new_above_max=(b>a.max()).sum(),ci_lo=ci[0],ci_hi=ci[1])
def outliers(g,k,meta,base):
    y=g[k].values;med=np.median(y);mad=np.median(abs(y-med))
    i,m=flags(y)
    num=g.complex_sse.values if k=='complex_pct' else y*y
    den=g.reference_energy.values if k=='complex_pct' else np.ones(len(g))
    scale=100 if k=='complex_pct' else 1
    f=y**2/(y@y)
    raw=num/num.sum()
    extreme=(y>base[k].max())|(f>=.25)
    out=pd.DataFrame(dict(**meta,uid=g.uid,metric=k,value=y,iqr=i,mad=m,robust_z=.67448975*(y-med)/mad,share=f,raw_share=raw,mean=y.mean(),loo=(y.sum()-y)/(len(y)-1),pooled=scale*np.sqrt(num.sum()/den.sum()),loo_pooled=scale*np.sqrt((num.sum()-num)/(den.sum()-den)),extreme=extreme))
    sums=dict(**meta,metric=k,extreme=extreme.sum(),iqr=i.sum(),mad=m.sum(),outliers=(i|m).sum())
    for n in [1,5,10]:
        sums['top'+str(n)]=np.sort(f)[-n:].sum()
        sums['raw_top'+str(n)]=np.sort(raw)[-n:].sum()
    return out,sums
def pathsets(Q,t):
    return {p.stem:csv(p) for p in sorted((Q/'per_sample_metrics'/t).glob('*.csv'),key=lambda p:('' if p.stem=='V1' else p.stem))}
def summarize(R,Q):
    rng=np.random.default_rng(42)
    results=[];bands=[];pairedrows=[];stab=[];diagrows=[];dec=[];worst=[];tops=[];corr=[];special=[];masks=[];cases=[]
    choices=read(R/'frozen.json')['chosen']
    for t in REG:
        frames=pathsets(Q,t)
        assert len(frames)>=7
        v1=frames['V1']
        base={g:dict(scopes(frames[g])) for g in ['V1','A0']}
        selected=choices[t]['group']
        out_dir=Q/'outlier_analysis'/t
        out_dir.mkdir(parents=True,exist_ok=True)
        for group,frame in frames.items():
            out=[]
            for scope,g in scopes(frame):
                ident=dict(topology=t,group=group,scope=scope)
                prev=base['V1'][scope]
                for k in ['V1','A0']:
                    if group!='V1' and group!=k:pairedrows.extend(paired(base[k][scope],g,k,ident,rng))
                for cat,h in [('Full',g),*g.groupby('difficulty')]:
                    keys=MAIN+['complex_nrmse']
                    if cat=='Full':keys+=list(dict.fromkeys([k for k in aux+points+['complex28_pct','interp28_pct','interp28_phase','interp28_mag','interp28_delay','pred28_pct_vs_interp','cutoff_error_hz','decay_ui','gd_stride2','gd_analytic'] if k not in keys]))
                    for k in keys:
                        a=stats(h,k,dict(**ident,category=cat))
                        if a:results.append(a)
                for band in BANDS:
                    for k in MAIN:bands.append(stats(g,k,dict(**ident,band=band),band))
                    if band.startswith('mask'):
                        rem=1201-g[band+'_points']
                        masks.append(dict(**ident,mask=band,excluded=rem.sum(),pct=100*rem.mean()/1201,affected=(rem>0).sum()))
                dec.append(dict(**ident,n=len(g),amplitude_sse=g.amplitude_sse.sum(),phase_sse=g.phase_sse.sum(),total=g.complex_sse.sum(),phase_share=g.phase_sse.sum()/g.complex_sse.sum(),sample_phase_share=g.phase_share.mean(),phase_dominant=(g.phase_share>.5).sum()))
                stab.append(dict(**ident,n=len(g),stable=int(g.stable.sum()),stable_pct=g.stable.mean()*100,strict=g.strictly_proper.sum(),proper=g.proper.sum(),positive_tau=g.positive_tau.sum(),tau_min=g.tau_s.min(),tau_max=g.tau_s.max(),rhp_poles=g.rhp_poles.sum(),rhp_zeros=g.rhp_zeros.sum(),max_real=g.pole_real_max.max(),near_axis=g.near_axis.sum(),min_damping=g.min_damping.min(),pairs=g.near_pair.sum(),high=(g.high_poles>0).sum(),conjugate=(g.conjugate_poles>0).sum(),root_res=g.root_residual.max(),root_diff=g.root_crosscheck.max(),ui_median=g.decay_ui.median(),ui_p95=g.decay_ui.quantile(.95),ui_max=g.decay_ui.max()))
                diagrows.append(dict(**ident,n=len(g),polarity_pct=g.polarity_ok.mean()*100,phase28=g.phase_28.mean(),positive28_pct=100*(g.phase_28>0).mean(),interp_bias=g.interp28_phase.mean(),interp_abs=g.interp28_phase.abs().mean(),phase_bias=g.phase_bias.mean(),slope_ps=g.delay_slope_ps.median(),r2=g.r2.median(),tau28=g.tau_phase28_deg.median(),unwrap=g.unwrap_warning.sum(),gt170=g.phase_gt170.sum(),max_deg=g.phase_max.max(),min_abs=g.pred_min_abs.min(),max_step=g.step_deg.max(),max_delay=g.delay_rmse.max()))
                if scope not in ['All','test']:continue
                for k in MAIN:
                    o,sums=outliers(g,k,ident,prev)
                    out.append(o);tops.append(sums)
                    worst.append(o.nlargest(10,'value'))
                keys=['mag_rmse','phase_rmse','complex_pct','delay_rmse','link_complex_pct',*REG[t]['order'],'peak_hz','cutoff_hz','drop_v','tau_s','min_damping','nearest_pz_rel','decay_ui']+(['cancel_ratio'] if t=='CTLE-Path' else [])
                for mode in ['pearson','spearman']:
                    mat=g[keys].corr(method=mode)
                    for i,k in enumerate(keys[:5]):
                        for other in keys[i+1:]:corr.append(dict(**ident,x=k,y=other,method=mode,n=g[other].count(),coefficient=mat.loc[k,other]))
                for name,mask in [('near_pair',g.near_pair),('V1_near_pair',prev.near_pair),('V1_weak_damping',prev.min_damping<.35),('high_drop',g.drop_v>.5),('boundary',g.boundary_margin<.01),('slow',g.decay_ui>100)]+([('cancel',g.cancel_ratio<.1),('other',g.cancel_ratio>=.1),('current_cancel',g.model_cancel_ratio<.1)] if t=='CTLE-Path' else []):
                    h=g[mask]
                    if len(h):special.append(dict(**ident,case=name,n=len(h),**h[MAIN+['low_delay_rmse','link_complex_pct','link_delay_rmse','high_complex_pct','decay_ui']].mean(),pass_n=h.numeric_op_pass.sum()))
            table(out_dir/(group+'.csv'),pd.concat(out))
        test=frames[selected].query("split=='test'")
        old=base['V1']['test']
        for label,h in [('All',frames[selected]),('test',test)]:
            orig=base['V1'][label]
            ix=set()
            for group,g in frames.items():
                if label=='test':g=g[g.split=='test']
                for k in MAIN:
                    ix.add(g[k].idxmax())
                    ix.update(g.index[(g[k]>orig[k].max())|((g[k]**2)>.25*(g[k]**2).sum())])
            ix.update(h.index[h.sample_id.isin(['MP_4B_001097','MP_4A_000653'])])
            for group,g in frames.items():
                if label=='test':g=g[g.split=='test']
                sub=g.loc[sorted(ix)].copy()
                sub['scope']=label
                for k in MAIN:
                    sub[k+'_full_mean']=g[k].mean()
                    sub[k+'_loo']=(g[k].sum()-sub[k])/(len(g)-1)
                    sub[k+'_share']=sub[k]**2/(g[k]**2).sum()
                sub['raw_share']=sub.complex_sse/g.complex_sse.sum()
                cases.append(sub)
        print(t,'summaries complete',flush=True)
    res=pd.DataFrame(results)
    full=res[res.category=='Full']
    pr=pd.DataFrame(pairedrows)
    for name,items in dict(summary_regular_difficult_full=res,summary_by_loss_group=full[full.scope.isin(['test','val','All'])],summary_by_topology=full[(full.scope=='test')&full.apply(lambda a:a.group in ['V1',choices[a.topology]['group']],axis=1)],summary_by_split=full[full.scope.isin(['train','val','test'])],summary_by_op=full[full.scope.str.contains('Pass|Fail')],summary_by_band=bands,paired_improvement=pr,v1_v2_comparison=pr[(pr.baseline=='V1')&pr.apply(lambda a:a.group==choices[a.topology]['group'],axis=1)],stability_summary=stab,diagnostics=diagrows,complex_error_decomposition=dec,mask_sensitivity=masks,worst_samples=pd.concat(worst),outlier_summary=tops,correlation_analysis=corr,special_groups=special,case_comparison=pd.concat(cases)).items():table(Q/(name+'.csv'),items)
