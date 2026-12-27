from measure import *
def analytic(n,d,f):
    # d arg(P(jw))/dw = Re(P'(jw)/P(jw)).
    s=2j*np.pi*f
    def rate(a):
        val=a[:,-1,None]
        der=0
        for j in reversed(range(a.shape[1]-1)):
            der=der*s+val
            val=val*s+a[:,j,None]
        return (der/val).real
    return (rate(d)-rate(n))*1e12
def select(g):
    test=g[g.split=='test']
    cases={}
    for code,frac in [('excellent',.02),('median',.50),('p95',.95)]:
        v=test.complex_nrmse
        cases[code]=(v-v.quantile(frac)).abs().idxmin()
    for k in ['complex_nrmse','phase_rmse','delay_rmse']:
        cases['test_worst_'+k]=test[k].idxmax()
        cases['all_worst_'+k]=g[k].idxmax()
    cases['low_mag_high_phase']=test[test.mag_rmse<=cfg['small_mag_db']].phase_rmse.idxmax()
    cases['nearest_pz']=g.nearest_pz_rel.idxmin()
    cases['fastest_pole']=g.highest_pole_hz.idxmax()
    if (~g.stable).any():cases['unstable']=g.pole_real_max.idxmax()
    if 'MP_4B_001097' in set(g.sample_id):cases['historic']=g[g.sample_id=='MP_4B_001097'].index[0]
    return cases
def diagnose(R,Q):
    selected=[];arrays=[];details=[];slopes=[];numeric=[];special=[]
    for t in REG:
        src=R/t
        x=csv(src/'samples.csv')
        info,par,f,r,_=load(t)
        co=np.load(src/'coefficients.npz')
        assert x.uid.equals(info.uid) and np.array_equal(co['uid'],x.uid)
        group=select(x)
        for key,i in group.items():selected.append(dict(topology=t,reason=key,uid=x.uid[i],sample_id=x.sample_id[i],split=x.split[i]))
        want=sorted(set(group.values()))
        ix=np.flatnonzero((f>=1e9)&(f<=6e10))
        omega=2*np.pi*f[ix]/1e12
        for start in range(0,len(x),128):
            sl=slice(start,start+128)
            g=x.iloc[sl]
            v=predict_complex(t,par[sl],f)['H_complex'].numpy()
            rr=r[sl]
            raw=delay(v,f)-delay(rr,f)
            exact=analytic(co['n'][sl],co['full_d'][sl],f)
            assert np.isfinite(exact).all()
            coarse=delay(v[:,::2],f[::2])-delay(rr[:,::2],f[::2])
            ratio=np.unwrap(np.angle(v[:,ix]*rr[:,ix].conj()),axis=1)
            slope=np.sum((omega-omega.mean())*ratio,axis=1)/np.sum((omega-omega.mean())**2)
            centered=ratio-ratio.mean(1,keepdims=True)
            resid=centered-(omega-omega.mean())*slope[:,None]
            r2=1-(rms(resid)/rms(centered))**2
            s=np.argmax(abs(raw),axis=1)
            analytic_delta=rms(exact-delay(v,f))
            alt_rmse=rms(exact-delay(rr,f))
            numeric.append(pd.DataFrame(dict(topology=t,uid=g.uid,split=g.split,gd_num_rmse=rms(raw),gd_analytic_model_rmse=alt_rmse,
                model_num_vs_exact=analytic_delta,gd_stride2_rmse=rms(coarse),stride_change_rmse=rms(raw[:,::2]-coarse),
                worst_gd_hz=f[s],delay_slope_ps=-slope,phase_line_r2=r2,phase_line_residual_deg=np.rad2deg(rms(resid)))))
            for i in want:
                if i in g.index:arrays.append((x.uid[i],r[i],v[i-start]))
        for scope,u in [('test',x[x.split=='test']),('All',x)]:
            def compare(name,a):
                if not len(a):return
                special.append(dict(topology=t,scope=scope,case=name,n=len(a),mag=a.mag_rmse.mean(),phase=a.phase_rmse.mean(),
                    complex_pct=a.complex_pct.mean(),delay=a.delay_rmse.mean(),median_delay=a.delay_rmse.median(),
                    phase_sse_ratio=a.phase_sse.sum()/a.complex_sse.sum(),op_pass=a.numeric_op_pass.sum()))
            compare('Full',u)
            for k in ['mag_rmse','phase_rmse','delay_rmse','complex_nrmse']:
                compare('exclude_max_'+k,u.drop(u[k].idxmax()))
            compare('fast_pole',u[u.high_poles>0])
            compare('near_pair',u[u.near_pair])
            if t=='CTLE-Path':
                compare('cancel<0.1',u[u.cancel_ratio<.1])
                compare('cancel>=0.1',u[u.cancel_ratio>=.1])
                compare('exclude_MP_4B_001097',u[u.sample_id!='MP_4B_001097'])
                compare('exclude_MP_4A_000653',u[u.sample_id!='MP_4A_000653'])
        # numerical audit of suspicious/high-frequency/near-cancelling roots
        idx=(x.high_poles>0)|x.near_pair|(x.near_axis>0)|x.suspect|(~x.stable)
        for i in x.index[idx]:
            p,z=co['poles'][i],co['zeros'][i]
            w=2j*np.pi*f[::10]
            original=np.polynomial.polynomial.polyval(w,co['n'][i])/np.polynomial.polynomial.polyval(w,co['full_d'][i])
            factored=co['n'][i,-1]/co['full_d'][i,-1]*np.prod(w[:,None]-z,1)/np.prod(w[:,None]-p,1)
            diff=np.max(abs(original-factored)/abs(original))
            assert diff<1e-7
            details.append(dict(topology=t,uid=x.uid[i],factorized_max_relative=diff,tau_pole_hz=1/(2*np.pi*co['tau'][i]),high_poles=x.high_poles[i],near_pair=x.near_pair[i]))
    detail=pd.concat(numeric,ignore_index=True)
    for (t,s),g in detail.groupby(['topology','split']):
        slopes.append(dict(topology=t,split=s,slope_median_ps=g.delay_slope_ps.median(),p05=g.delay_slope_ps.quantile(.05),p95=g.delay_slope_ps.quantile(.95),r2_median=g.phase_line_r2.median(),r2_over_09=(g.phase_line_r2>.9).mean(),num=g.gd_num_rmse.mean(),analytic_model=g.gd_analytic_model_rmse.mean(),stride2=g.gd_stride2_rmse.mean(),model_derivative_delta=g.model_num_vs_exact.mean()))
    for name,obj in [('delay_diagnostics',detail),('delay_summary',slopes),('sensitivity',special),('selected',selected),('root_recheck',details)]:
        table(Q/(name+'.csv'),obj)
    ids,r,h=zip(*arrays)
    np.savez_compressed(Q/'representative_responses.npz',uid=np.array(ids),frequency_hz=f,H_ref=np.stack(r),H_pred=np.stack(h))
    # Ordinary CSV alternative for repositories excluding NPZ
    for t in REG:
        folder=Q/'representatives'
        folder.mkdir(exist_ok=True)
        table(folder/(t+'.csv'),pd.concat([pd.DataFrame(dict(uid=u,hz=f,ref_real=a.real,ref_imag=a.imag,pred_real=b.real,pred_imag=b.imag)) for u,a,b in arrays if u.startswith(t+'|')]))
    print('diagnostics PASS',len(detail),len(arrays),flush=True)
