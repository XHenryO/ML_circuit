from train2 import *
def mat(path):
    with np.load(path,allow_pickle=False) as z:return pd.DataFrame(z['data'],columns=z['names'],index=pd.Index(z['uid'],name='uid'))
def storemat(path,b,df):
    np.savez(path,names=np.array(list(df)),uid=b.uid.to_numpy(dtype=str),data=df.to_numpy(dtype=float))
def label(g,k):return g if k=='fixed' else g+'_'+k
def regset(Q,t):
    reg=csv(Q/'experiment_registry.csv')
    reg=reg[reg.topology==t].copy()
    reg['key']=[label(g,k) for g,k in zip(reg.group,reg.protocol)]
    reg['alias']=reg.groupby('theta_sha').key.transform('first')
    return reg
def theta(R,t,row):
    if row.group=='G0':p=v1(t)
    elif row.group=='G1':p=refs(t)[1]
    else:p=tensor(read(R/row.reference)['theta']).cpu()
    assert digest(p)==row.theta_sha
    return p
def retrieve(Q,t,k,kind='per_sample_metrics'):
    reg=regset(Q,t)
    a=reg.loc[reg.key==k,'alias'].item()
    return mat(Q/kind/t/(a+'.npz')).reset_index()
def delay2(v,f):
    diff=(v[:,1:]*v[:,:-1].conj()).angle()
    a=T.cat([v[:,:1].angle(),v[:,:1].angle()+diff.cumsum(1)],1)
    return -T.gradient(a,spacing=(2*T.pi*f,),dim=(1,),edge_order=2)[0]*1e12,diff.abs().amax(1)*180/T.pi
def band(h,r,gd,o=None):
    e=h-r
    ph=T.angle(h*r.conj())
    u,v=h.abs(),r.abs()
    m=G*(u/v).log()
    a=(u-v).square().sum(1)
    d=(4*u*v*(ph*.5).sin().square()).sum(1)
    c=e.abs().square().sum(1)
    rr=v.square().sum(1)
    z=dict(amplitude_sse=a,phase_sse=d,complex_sse=c,reference_energy=rr,complex_pct=100*(c/rr).sqrt(),phase_share=d/c,relative_complex_mae=(e.abs()/v).mean(1))
    for k,w in [('mag',m),('phase',T.rad2deg(ph)),('complex',e.abs()),('real',e.real),('imag',e.imag),('delay',gd)]:
        z[k+'_rmse']=w.square().mean(1).sqrt()
        if k in ['real','imag','complex']:z[k+'_nrmse']=(w.square().sum(1)/rr).sqrt()
        if k in ['real','imag']:continue
        z[k+'_mae']=w.abs().mean(1);z[k+'_max']=w.abs().amax(1)
        if k in ['phase','delay']:
            z[k+'_bias']=w.mean(1)
            z[k+'_p95']=T.quantile(w.abs(),.95,dim=1) if w.shape[1]>1 else w.abs()[:,0]
    if o is not None:
        w=o-o.mean()
        slope=T.cat([ph[:,:1],ph[:,:1]+T.angle((h[:,1:]*r[:,1:].conj())*(h[:,:-1].conj()*r[:,:-1])).cumsum(1)],1)
        z['equiv_delay_ps']=-(slope*w).sum(1)/w.square().sum()*1e12
    else:z['signed_mag']=m[:,0]
    return z
def evaluate_all(t,b,x,F,r,p,q):
    X=T.tensor(x,device=DEV);f=T.tensor(F,device=DEV)
    pred=evaluate(t,X,f,p.to(DEV))
    assert all(T.isfinite(v).all() for v in pred.values())
    h=pred['H_complex']
    n,d,tau,full=[pred[k] for k in ['numerator_coefficients','base_denominator','tau','denominator_coefficients']]
    assert legal(d,tau).all()
    root,coords=polecheck(*[v.cpu().numpy() for v in [n,d,tau,full]])
    assert root.stable.all() and root.strictly_proper.all() and root.positive_tau.all()
    del pred
    dh,sh=delay2(h,f);dr,sr=delay2(r,f);gd=dh-dr
    def deriv(c):
        s=2j*T.pi*f
        return poly(c[:,1:]*T.arange(1,c.shape[1],device=DEV),s)/poly(c,s)
    analytic=(deriv(full)-deriv(n)).real*1e12
    pm=G*h.abs().log();rm=G*r.abs().log()
    jc=int(F.searchsorted(28e9));near=int(abs(F-28e9).argmin())
    def lerp(z):return z[:,jc-1:jc]+(z[:,jc:jc+1]-z[:,jc-1:jc])*(28e9-F[jc-1])/(F[jc]-F[jc-1])
    z=dict(lf_gain_error=pm[:,0]-rm[:,0],lf_phase_error=T.rad2deg((h[:,0]*r[:,0].conj()).angle()),polarity_match=(h[:,0].real*r[:,0].real>0),step_deg=T.maximum(sh,sr),
        peak_gain_error=pm.amax(1)-rm.amax(1),peak_freq_error_hz=f[pm.argmax(1)]-f[rm.argmax(1)],pred_min_abs=h.abs().amin(1),ref_min_abs=r.abs().amin(1),worst_gd_hz=f[gd.abs().argmax(1)],
        gd_diff_rmse=(analytic-dh).square().mean(1).sqrt(),gd_diff_max=(analytic-dh).abs().amax(1),gd_analytic=(analytic-dr).square().mean(1).sqrt(),analytic_rms=analytic.square().mean(1).sqrt())
    z['gd_relative']=z['gd_diff_rmse']/z['analytic_rms']
    del analytic
    for key in BANDS:
        if key=='interp28':block=band(lerp(h),lerp(r),lerp(gd))
        else:
            if key=='near28':sl=slice(near,near+1)
            elif key=='full':sl=slice(None)
            else:
                a,c=read(PLAN)['bands_ghz'][key]
                sl=slice(F.searchsorted(a*1e9),F.searchsorted(c*1e9,side='right'))
            block=band(h[:,sl],r[:,sl],gd[:,sl],2*T.pi*f[sl] if key!='near28' else None)
        z.update({('' if key=='full' else key+'_')+k:v for k,v in block.items()})
    A=pd.DataFrame(T.stack(list(z.values()),1).cpu().numpy(),columns=list(z))
    assert np.isfinite(A.to_numpy()).all()
    A['ref_cutoff_hz']=cutoff(rm.cpu().numpy(),F)
    A['pred_cutoff_hz']=cutoff(pm.cpu().numpy(),F)
    A['cutoff_error_hz']=A.pred_cutoff_hz-A.ref_cutoff_hz
    for key in BANDS:
        k='' if key=='full' else key+'_'
        np.testing.assert_allclose(A[k+'complex_sse'],A[k+'amplitude_sse']+A[k+'phase_sse'],rtol=1e-10,atol=1e-14)
    ix=T.as_tensor(b.index[b.split=='test'].to_numpy(),device=DEV)
    freq={'hz':F}
    for k,v in [('mag',pm[ix]-rm[ix]),('phase',T.rad2deg(T.angle(h[ix]*r[ix].conj()))),('delay',gd[ix]),('complex',(h[ix]-r[ix]).abs()),('relative_pct',100*(h[ix]-r[ix]).abs()/r[ix].abs())]:
        freq[k+'_mean']=v.mean(0).cpu().numpy()
        freq[k+'_rms']=v.square().mean(0).sqrt().cpu().numpy()
        for quant,w in zip([50,95,99],T.quantile(v.abs(),tensor([.5,.95,.99]),dim=0)):freq[k+'_p'+str(quant)]=w.cpu().numpy()
    table(q[2],freq)
    storemat(q[0],b,A)
    storemat(q[1],b,pd.concat([root,coords],axis=1))
    return A
def score(R):
    Q,_=paths(R)
    frozen=read(Q/'frozen.json')
    assert sha(PLAN)==frozen['plan'] and sha(Q/'split_manifest.csv')==frozen['manifest']
    for file,h in frozen['checkpoints'].items():assert sha(R/file)==h
    for file,h in frozen['files'].items():assert sha(Q/file)==h
    selection=csv(Q/'validation_selection.csv')
    combined=[];results=[]
    for t in REG:
        b,x,f,r=dataset(R,t)
        a=regset(Q,t)
        combined.append(a)
        r=T.tensor(r,device=DEV)
        for row in a.drop_duplicates('alias').itertuples():
            st=time.perf_counter();k=row.alias
            outs=[Q/folder/t/(k+ext) for folder,ext in [('per_sample_metrics','.npz'),('pole_zero_metrics','.npz'),('frequency_error_statistics','.csv')]]
            for fn in outs:fn.parent.mkdir(parents=True,exist_ok=True)
            key=R/t/(k+'_eval.json')
            if key.exists() and read(key)==[sha(f) for f in outs]:A=mat(outs[0]).reset_index(drop=True)
            else:
                A=evaluate_all(t,b,x,f,r,theta(R,t,row),outs)
                if k in ['G0','G1']:
                    old=csv(Q1/'per_sample_metrics'/t/('V1.csv' if k=='G0' else 'A4.csv')).set_index('uid').loc[b.uid[:5000]]
                    for col in MAIN:np.testing.assert_allclose(A[col][:5000],old[col],rtol=1e-7,atol=1e-6 if col=='delay_rmse' else 1e-10)
                atomic(key,[sha(fn) for fn in outs])
            for line in a[a.alias==k].itertuples():
                if line.protocol=='fixed':continue
                v=selection[(selection.topology==t)&(selection.group==line.group)&(selection.protocol==line.protocol)&(selection.guard==1.1)].iloc[0]
                mask=(b.split=='val')&((line.protocol=='P2')|(b.domain=='AB'))
                np.testing.assert_allclose([A[mask].mag_rmse.mean(),A[mask&b.numeric_op_pass].link_complex_pct.mean()],[v.mag,v.link_pass],atol=1e-9)
            results.append(dict(topology=t,alias=k,actual_nearest=f[abs(f-28e9).argmin()],**{path.parent.parent.name:sha(path) for path in outs}))
            print(t,k,'PASS',round(time.perf_counter()-st,2),flush=True)
    table(Q/'evaluation_map.csv',pd.concat(combined));table(Q/'evaluation_hash.csv',results)

