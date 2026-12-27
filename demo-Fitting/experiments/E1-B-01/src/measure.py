from inputs import *
from stability import stability
from time import perf_counter
def rms(a):return np.sqrt((a*a).mean(axis=-1))
def delay(h,f):return -np.gradient(np.unwrap(np.angle(h),axis=1),2*np.pi*f,axis=1,edge_order=2)*1e12
def errors(e,tol):
    a=abs(e)
    return dict(mae=a.mean(),rmse=np.sqrt((e**2).mean()),p95=np.quantile(a,.95),p99=np.quantile(a,.99),max_abs=a.max(),bad_points=int((a>tol).sum()),bad_samples=int((a>tol).any(1).sum()))
def components(h,r,f):
    mag=20*np.log10(abs(h))
    ref=20*np.log10(abs(r))
    phase=np.angle(h*r.conj())
    delta=h-r
    return dict(mag=mag-ref,phase=np.rad2deg(phase),delay=delay(h,f)-delay(r,f),complex=abs(delta),real=delta.real,imag=delta.imag,
         ref=abs(r),amplitude_sse=(abs(h)-abs(r))**2,phase_sse=4*abs(h)*abs(r)*np.sin(phase/2)**2)
def metrics(e,r,h,mask=None):
    data={}
    if mask is None:mask=slice(None)
    if isinstance(mask,slice) or mask.ndim==1:
        def sub(k):return e[k][:,mask]
        valid=None
        n=np.full(len(r),sub('mag').shape[1])
    else:
        def sub(k):return e[k]
        valid=mask
        n=mask.sum(1)
    def sumv(v):return v.sum(1,where=valid) if valid is not None else v.sum(1)
    def div(a,b):return np.divide(a,b,out=np.full(len(r),np.nan),where=b!=0)
    data['points']=n
    for lab in ['mag','phase','delay','complex','real','imag']:
        v=sub(lab)
        vv=abs(v)
        data[lab+'_rmse']=np.sqrt(div(sumv(v*v),n))
        if lab in ['mag','phase','delay','complex']:
            data[lab+'_mae']=div(sumv(vv),n)
            data[lab+'_max']=vv.max(1) if valid is None else np.where(n>0,vv.max(1,where=valid,initial=0),np.nan)
        if lab in ['phase','delay']:
            data[lab+'_bias']=div(sumv(v),n)
            if valid is None:data[lab+'_p95']=np.quantile(vv,.95,axis=1)
            else:
                sel=(n>0)&(n<vv.shape[1])
                q=np.quantile(vv,.95,axis=1)
                for i in np.where(sel)[0]:q[i]=np.quantile(vv[i,valid[i]],.95)
                data[lab+'_p95']=np.where(n>0,q,np.nan)
    for k in ['amplitude_sse','phase_sse']:data[k]=sumv(sub(k))
    data['reference_energy']=sumv(sub('ref')**2)
    data['complex_sse']=sumv(sub('complex')**2)
    np.testing.assert_allclose(data['complex_sse'],data['amplitude_sse']+data['phase_sse'],atol=1e-12,rtol=1e-11)
    data['phase_share']=div(data['phase_sse'],data['complex_sse'])
    data['mag_share']=div(data['amplitude_sse'],data['complex_sse'])
    for lab in ['real','imag','complex']:
        data[lab+'_nrmse']=np.sqrt(div(sumv(sub(lab)**2),data['reference_energy']))
    data['complex_pct']=100*data['complex_nrmse']
    return pd.DataFrame(data)
def frequencies(t,f,info,e):
    blocks=[]
    for s,ix in [('All',slice(None)),('test',info.split.eq('test').values)]:
        for lab in ['mag','phase','delay','complex','real','imag']:
            x=e[lab][ix]
            a,b,c=np.quantile(abs(x),[.5,.95,.99],axis=0)
            blocks.append(pd.DataFrame(dict(topology=t,scope=s,metric=lab,hz=f,median_abs=a,p95_abs=b,p99_abs=c,mean=x.mean(0),rmse=np.sqrt((x*x).mean(0)))))
    return pd.concat(blocks)
def evaluate(t,R):
    tick=perf_counter()
    out=R/t
    out.mkdir()
    info,x,f,r,a=load(t)
    pred=[];coeff=[];orig=[]
    for i in range(0,len(x),cfg['batch']):
        v=x[i:i+cfg['batch']]
        z=predict_complex(t,v,f)
        pred.append(z['H_complex'].numpy())
        orig.append(models.predict_response(t,v,f).numpy())
        coeff.append([z[k].numpy() for k in ['numerator_coefficients','base_denominator','denominator_coefficients','tau']])
    h=np.concatenate(pred)
    n,d,full,tau=[np.concatenate(k) for k in zip(*coeff)]
    assert np.isfinite(h).all() and np.all(abs(h)>0) and np.all(abs(r)>0)
    pm=20*np.log10(abs(h))
    rm=20*np.log10(abs(r))
    internal=errors(pm-np.concatenate(orig),cfg['internal_tol_db'])
    del pred,orig
    ph=a['phase_deg']
    raw=np.angle(r,deg=True)
    refcheck={key+'_'+k:v for key,err in [('db',rm-a['magnitude_db']),('phase',((ph-raw+180)%360)-180)] for k,v in errors(err,cfg['ref_tolerance']).items()}
    refcheck.update(min_deg=ph.min(),max_deg=ph.max(),direct_max=abs(ph-raw).max(),wrap_jumps=int((abs(np.diff(ph,axis=1))>180).sum()),outside_principal=int((abs(ph)>180).sum()),min_ref=abs(r).min(),min_pred=abs(h).min())
    assert internal['bad_points']==refcheck['db_bad_points']==refcheck['phase_bad_points']==0
    print(t,'internal',internal['max_abs'],'AC',refcheck['db_max_abs'],refcheck['phase_max_abs'],flush=True)
    e=components(h,r,f)
    assert all(np.isfinite(q).all() for q in e.values())
    j=int(np.argmin(abs(f-cfg['target_hz'])))
    info['actual28_hz']=f[j]
    for lab in ['mag','phase','delay']:info[lab+'_28']=e[lab][:,j]
    info['lf_gain_error']=e['mag'][:,0]
    info['lf_phase_error']=e['phase'][:,0]
    info['polarity_ok']=np.sign(h[:,0].real)==np.sign(r[:,0].real)
    info['peak_gain_error']=pm.max(1)-rm.max(1)
    info['peak_freq_error_hz']=f[pm.argmax(1)]-f[rm.argmax(1)]
    info['ref_min_db']=rm.min(1)
    info['pred_min_db']=pm.min(1)
    info['ref_min_relative_db']=rm.min(1)-rm.max(1)
    info['pred_min_relative_db']=pm.min(1)-pm.max(1)
    info['ref_28_db']=rm[:,j]
    info['pred_28_db']=pm[:,j]
    info['near_zero_points']=((abs(h)<cfg['near_zero_linear'])|(abs(r)<cfg['near_zero_linear'])).sum(1)
    risk=[]
    for name,y in [('pred',h),('ref',r)]:
        step=abs(np.angle(y[:,1:]*y[:,:-1].conj(),deg=True))
        info[name+'_max_step_deg']=step.max(1)
        suspect=step>=cfg['unwrap_step_deg']
        info[name+'_large_steps']=suspect.sum(1)
        for k,l in zip(*np.where(suspect)):risk.append([info.uid[k],name,'step',f[l],f[l+1]])
        for k,l in zip(*np.where(abs(y)<cfg['near_zero_linear'])):risk.append([info.uid[k],name,'zero',f[l],f[l]])
    info['unwrap_warning']=(info.pred_large_steps+info.ref_large_steps+info.near_zero_points)>0
    table(out/'phase_flags.csv',pd.DataFrame(risk,columns=['uid','curve','reason','hz1','hz2']))
    band={}
    for name,(low,high) in cfg['bands_ghz'].items():
        mask=(f>=low*1e9)&(f<=high*1e9)
        band[name]=metrics(e,r,h,mask)
        band[name]['min_hz']=f[mask].min()
        band[name]['max_hz']=f[mask].max()
    for th in cfg['low_masks_db']:
        mask=rm>=rm.max(1)[:,None]+th
        band['mask'+str(th)]=metrics(e,r,h,mask)
    band['near28']=metrics(e,r,h,slice(j,j+1))
    band['near28']['min_hz']=band['near28']['max_hz']=f[j]
    b=band['full']
    info=pd.concat([info,b],axis=1)
    info['internal_delta_db']=abs(info.mag_rmse-info.old_mag)
    assert info.internal_delta_db.max()<1e-9
    for k,q in band.items():
        q.insert(0,'uid',info.uid)
        table(out/(k+'.csv.gz'),q)
    table(out/'freq.csv',frequencies(t,f,info,e))
    st,poles,zeros=stability(t,info,n,d,full,tau)
    info=info.merge(st.drop(columns=['poles_rad_s','zeros_rad_s']),on=['topology','uid','split'],validate='one_to_one')
    table(out/'roots.csv',st)
    table(out/'samples.csv',info)
    np.savez_compressed(out/'coefficients.npz',uid=info.uid.to_numpy(str),n=n,d=d,full_d=full,tau=tau,poles=poles,zeros=zeros)
    checks=dict(topology=t,internal=internal,reference=refcheck,seconds=perf_counter()-tick)
    save(out/'checks.json',checks)
    print(t,info.groupby('split')[['mag_rmse','phase_rmse','complex_pct','delay_rmse','stable','polarity_ok']].mean().to_string(),flush=True)
    return checks
