from lm import *
import diagnostics as diag
from statistics_e1 import flags
from scipy.stats import rankdata
def roots(a,scale):
    v=a*scale**np.arange(a.shape[1])
    n=v.shape[1]-1
    mats=np.zeros((len(a),n,n))
    mats[:,0,:]=-v[:,n-1::-1]/v[:,n:]
    mats[:,1:,:-1]=np.eye(n-1)
    roots=np.linalg.eigvals(mats)
    fac=roots[:,:,None]**np.arange(n+1)*v[:,None,:]
    return roots*scale,(abs(fac.sum(2))/abs(fac).sum(2)).max(1)
def polecheck(n,d,tau,complete):
    w=2*np.pi*1e10
    p,pr=roots(complete,w);z,zr=roots(n,w)
    alt,_=roots(d,w/10);zz,_=roots(n,w/10)
    alt=np.c_[alt,-1/tau]
    def match(a,b):
        diff=abs(a[:,:,None]-b[:,None,:])/np.maximum(abs(a[:,:,None]),abs(b[:,None,:]))
        return np.maximum(diff.min(1).max(1),diff.min(2).max(1))
    check=np.maximum(match(p,alt),match(z,zz))
    residual=np.maximum(pr,zr)
    assert np.isfinite(check).all() and check.max()<1e-5 and residual.max()<1e-7
    largest=p.real.max(1);decay=1/abs(largest)
    gap=(abs(p[:,:,None]-z[:,None,:])/np.maximum(abs(p[:,:,None]),abs(z[:,None,:]))).min((1,2))
    damp=-p.real/abs(p)
    a=pd.DataFrame(dict(stable=largest<0,tau_s=tau,positive_tau=(tau>0)&np.isfinite(tau),pole_real_max=largest,min_damping=damp.min(1),
        rhp_poles=(p.real>0).sum(1),rhp_zeros=(z.real>0).sum(1),conjugate_poles=(abs(p.imag)>1e-7*abs(p)).sum(1),
        near_axis=(abs(damp)<1e-4).sum(1),high_poles=(abs(p)>2*np.pi*1e12).sum(1),highest_hz=abs(p).max(1)/(2*np.pi),
        nearest_pz_rel=gap,near_pair=gap<.001,proper=p.shape[1]>=z.shape[1],strictly_proper=p.shape[1]>z.shape[1],
        decay_ps=decay*1e12,decay_ui=decay*56e9,root_residual=residual,root_crosscheck=check))
    b=pd.DataFrame({f'{key}{j}_{k}':getattr(v[:,j],k) for key,v in [('p',p),('z',z)] for j in range(v.shape[1]) for k in ['real','imag']})
    return a,b
def cutoff(db,f):
    q=db-db.max(1,keepdims=True)+3
    cross=(q<=0)&(np.arange(len(f))>db.argmax(1)[:,None])
    j=cross.argmax(1)
    k=np.arange(len(j));i=np.maximum(j-1,0)
    a,b=q[k,i],q[k,j]
    return np.where(j==0,np.nan,f[i]+(f[j]-f[i])*a/np.where(j>0,a-b,1))
def inside(t,info,x):
    design=read(D/t/'design.json')
    bounds=np.zeros((*x.shape,2))
    for k,g in info.groupby(['stage','sampling_group']):
        dom=design['sampling'][k[0]]['groups'][k[1]]['bounds_si']
        bounds[g.index]=[dom.get(v['field'],[v['min'],v['max']]) for v in design['parameters']]
    lo,hi=bounds.transpose(2,0,1)
    margin=np.minimum(x-lo,hi-x)/np.where(hi>lo,hi-lo,1)
    return lo,hi,margin.min(1)
def segment(e,mask):
    n=mask.sum(-1)
    def energy(k):return np.sum(e[k]**2,axis=1,where=mask)
    ref=energy('ref');sse=energy('complex')
    return dict(points=np.broadcast_to(n,len(sse)),reference_energy=ref,complex_sse=sse,complex_pct=100*np.sqrt(sse/ref),**{k+'_rmse':np.sqrt(energy(k)/n) for k in ['mag','phase','delay']})
def metrics(t,info,x,f,r,p,group,Q):
    y=evaluate(t,T.tensor(x),T.tensor(f),p)
    h=y['H_complex'].numpy()
    assert np.isfinite(h).all() and abs(h).min()>0
    n,d,tau,full=[y[k].numpy() for k in ['numerator_coefficients','base_denominator','tau','denominator_coefficients']]
    root,coords=polecheck(n,d,tau,full)
    del y
    e=e1.components(h,r,f)
    a=e1.metrics(e,r,h)
    a['complex_pct']=100*a.complex_nrmse
    b=info.copy()
    reg='original' if group=='V1' else Q.name+'_'+t+'_'+group+'_s42'
    b['run_id']=reg;b['group']=group;b['version']='V1' if group=='V1' else 'V2';b['seed']=0 if group=='V1' else 42
    rootinfo=pd.concat([b[['uid','topology','split','group']],root,coords],axis=1)
    table(Q/'pole_zero_metrics'/t/(group+'.csv'),rootinfo)
    j=abs(f-28e9).argmin()
    for k in ['mag','phase','delay']:b[k+'_28']=e[k][:,j]
    b['actual28_hz']=f[j]
    b['complex28_pct']=100*e['complex'][:,j]/abs(r[:,j])
    J=f.searchsorted(28e9)
    def lerp(v):return v[:,J-1]+(v[:,J]-v[:,J-1])*(28e9-f[J-1])/(f[J]-f[J-1])
    hp,rp=lerp(h),lerp(r)
    b['interp28_pct']=100*abs(hp-rp)/abs(rp)
    b['interp28_mag']=20*np.log10(abs(hp)/abs(rp))
    b['interp28_phase']=np.angle(hp*rp.conj(),deg=True)
    b['interp28_delay']=lerp(e['delay'])
    b['pred28_pct_vs_interp']=100*abs(evaluate(t,T.tensor(x),T.tensor([28e9],dtype=T.float64),p)['H_complex'].numpy()[:,0]-rp)/abs(rp)
    b['lf_gain_error']=e['mag'][:,0];b['lf_phase_error']=e['phase'][:,0]
    b['polarity_ok']=np.sign(h[:,0].real)==np.sign(r[:,0].real)
    pm=20*np.log10(abs(h));rm=20*np.log10(abs(r))
    b['peak_gain_error']=pm.max(1)-rm.max(1)
    b['peak_freq_error_hz']=f[pm.argmax(1)]-f[rm.argmax(1)]
    b['cutoff_error_hz']=cutoff(pm,f)-cutoff(rm,f)
    b['ref_min_relative_db']=rm.min(1)-rm.max(1)
    b['ref_min_abs']=abs(r).min(1);b['pred_min_abs']=abs(h).min(1)
    b['step_deg']=np.maximum(*[abs(np.angle(v[:,1:]*v[:,:-1].conj(),deg=True)).max(1) for v in (h,r)])
    b['unwrap_warning']=(b.step_deg>=90)|(b.ref_min_abs<1e-8)|(b.pred_min_abs<1e-8)
    b['phase_gt170']=(abs(e['phase'])>=170).sum(1)
    b['worst_gd_hz']=f[abs(e['delay']).argmax(1)]
    b['gd_stride2']=e1.rms(e1.delay(h[:,::2],f[::2])-e1.delay(r[:,::2],f[::2]))
    b['gd_analytic']=np.concatenate([e1.rms(diag.analytic(n[i:i+250],full[i:i+250],f)-e1.delay(r[i:i+250],f)) for i in range(0,len(x),250)])
    ix=(f>=1e9)&(f<=60e9)
    o=2*np.pi*f[ix]/1e12;o-=o.mean()
    slope=np.unwrap(np.deg2rad(e['phase'][:,ix]),axis=1)
    slope-=slope.mean(1,keepdims=True)
    b['delay_slope_ps']=-(slope@o)/(o@o)
    b['r2']=1-((slope+b.delay_slope_ps.values[:,None]*o)**2).sum(1)/(slope**2).sum(1)
    b['tau_phase28_deg']=-np.rad2deg(np.arctan(2*np.pi*f[j]*tau))
    if t=='CTLE-Path':
        main,aux=M.three.parts(T.tensor(x),p,6)
        gm=main[0].numpy()/(1+x[:,5]*main[0].numpy()/2)
        ga=aux[0].numpy()
        b['model_cancel_ratio']=abs(gm-ga)/(gm+ga)
    A0=pd.concat([b,a,root],axis=1)
    for k in MAIN:
        i,m=flags(A0[k].values)
        A0[k+'_outlier']=i|m
    bands={'full':A0}
    out=[]
    for band,(lo,hi) in e1.cfg['bands_ghz'].items():
        if band!='full':bands[band]=pd.DataFrame(segment(e,(f>=lo*1e9)&(f<=hi*1e9)))
    bands['near28']=pd.DataFrame(segment(e,f==f[j]))
    for cutoff_db in [30,40,50]:
        mask=rm>=rm.max(1,keepdims=True)-cutoff_db
        bands['mask'+str(cutoff_db)]=pd.DataFrame(segment(e,mask))
    for k,g in bands.items():
        if k!='full':out.append(g.add_prefix(k+'_'))
    a=pd.concat([A0,*out],axis=1)
    assert np.isfinite(a[MAIN].values).all()
    table(Q/'per_sample_metrics'/t/(group+'.csv'),a)
    freq=[]
    for scope,s in [('All',slice(None)),('test',info.split.eq('test').values)]:
        for k in ['mag','phase','complex','delay']:
            vals=e[k][s]
            med,p95,p99=np.quantile(abs(vals),[.5,.95,.99],axis=0)
            freq.append(pd.DataFrame(dict(topology=t,group=group,scope=scope,metric=k,hz=f,median=med,p95=p95,p99=p99,mean=vals.mean(0))))
    table(Q/'frequency_error_statistics'/t/(group+'.csv'),pd.concat(freq))
    return a
def score(R):
    m=read(R/'frozen.json')
    assert m['lock_hash']==sha(R/'lock.json')
    verify(read(R/'audit.json'))
    Q=ROOT/'review'/R.name
    Q.mkdir(exist_ok=True)
    assert not (Q/'checksums.sha256').exists()
    summ=csv(R/'training_summary.csv')
    for t in REG:
        for k in ['pole_zero_metrics','per_sample_metrics','frequency_error_statistics']:(Q/k/t).mkdir(parents=True,exist_ok=True)
        info,x,f,r,_=load(t)
        info['boundary_margin']=inside(t,info,x)[2]
        for g in ['V1',*C['groups'],*(['W1'] if m['w1'][t] else [])]:
            folder=R/t/g
            folder.mkdir(exist_ok=True)
            done=folder/'scores.json'
            if done.exists():
                assert all(sha(Q/k)==v for k,v in read(done).items())
                continue
            if g=='V1':p=v1(t)
            else:
                row=summ[(summ.topology==t)&(summ.group==g)&(summ.seed==42)].iloc[0]
                ent=m['runs'][row.run_id]
                assert sha(R/ent['file'])==ent['sha']
                p=T.tensor(read(R/ent['file'])['theta'],dtype=T.float64)
            tick=time.perf_counter()
            a=metrics(t,info,x,f,r,p,g,Q)
            if g!='V1':
                val=a[a.split=='val']
                np.testing.assert_allclose([val.mag_rmse.mean(),val.complex_pct.mean(),val.phase_rmse.mean(),val[val.numeric_op_pass].link_complex_pct.mean()],[row.val_mag,row.val_complex_pct,row.val_phase,row.val_link_pass],atol=1e-8,rtol=1e-9)
            else:
                old=csv(BQ/'per_sample_metrics.csv')
                np.testing.assert_allclose(old.set_index('uid').loc[a.uid,MAIN],a[MAIN],rtol=1e-7,atol=1e-6)
            atomic(done,{f.relative_to(Q).as_posix():sha(f) for f in Q.glob('*/'+t+'/'+g+'.csv')})
            print(t,g,'test',a[a.split=='test'][MAIN].mean().round(5).tolist(),a.stable.sum(),'stable',round(time.perf_counter()-tick,1),flush=True)
    atomic(R/'scored.json',dict(at=now(),freeze_hash=sha(R/'frozen.json'),code=sources()))
