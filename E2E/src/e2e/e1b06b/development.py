from .common import *
from .metrics import synchronize,SYNC
from .cdr import ideal,track
from .signals import draw,symbols,white
from .interpolation import sample
def curves(y,k,s,seed):
    out=[]
    times=np.arange(80,16464)
    for p in np.arange(128)/128:
        z=sample(y,times+p)
        u=2*np.digitize(z,[-2,0,2])-3
        edge=sample(y,times[1:]+p-.5)
        for filtered in [True,False]:
            mask=u[1:]==-u[:-1] if filtered else u[1:]*u[:-1]<0
            e=-np.sign(edge*u[1:])*mask
            out.append(dict(case=k,snr=s,seed=seed,filtered=filtered,phase=p,error=e.mean(),
                 valid=(e!=0).mean(),eligible=mask.mean(),early=(e>0).mean(),late=(e<0).mean()))
    return out
def roots(t,ref):
    res=[]
    for (k,s,f),g in t.groupby(['case','snr','filtered']):
        y=g.groupby('phase').error.mean().values
        v=g.groupby('phase').valid.mean().values
        for i in range(128):
            a,b=y[i-1],y[i]
            if a==0 or (a*b>0):continue
            if b==0 and a*y[(i+1)%128]>0:continue
            p=((i-1+a/(a-b))/128)%1
            res.append(dict(case=k,snr=s,filtered=f,phase=p,stable=a>0,
                slope=32*(y[(i+2)%128]-y[i-2]),valid=v[i],bias=diffphase(p-ref[k])))
    return res
def develop(r,d):
    h=grid();q=case_map(r);c=config()
    cal=get(r/'phase','phase_calibration').set_index(['case','receiver'])
    def one(item):
        k,seed=item
        if k=='ideal':
            x=symbols(seed,26624);y=ideal(x);u=white(seed,0,len(x));gain=1
        else:
            x,y,u=draw(seed,0,*c['short'],h[q[k].job_id]);gain=cal.loc[(k,'R0'),'gain']
        sc=[];perf=[]
        for s in ['clean','20']:
            z=gain*(y+noise_scale(s)*u)
            sc.extend(curves(z,k,s,seed))
        if k!='ideal':
            for snr in ['clean','20','15']:
                z=gain*(y+noise_scale(snr)*u)
                for j,(kp,ki) in enumerate(c['kp_ki']):
                    for initial in [0.,.25,.5,.75]:
                        for ppm in [-100,0,100]:
                            t=track(z,24576+48,initial,ppm,kp,ki)
                            a,_,_=synchronize(t,x,*c['short'],1/(1+ppm*1e-6),0.)
                            perf.append(dict(case=k,seed=seed,snr=snr,ppm=ppm,initial=initial,choice=j,**dict(zip(SYNC,a,strict=True))))
        return sc,perf
    start=time.perf_counter();sc=[];perf=[]
    for seed in c['development']:sc.extend(one(('ideal',seed))[0])
    with ThreadPoolExecutor(5) as pool:
        for a,b in pool.map(one,[(k,seed) for k in REP for seed in c['development']]):sc.extend(a);perf.extend(b)
    t=pd.DataFrame(sc);p=pd.DataFrame(perf)
    dump(d,'cdr_scurve',t);dump(d,'development_trials',p)
    ro=roots(t,dict(ideal=.5,**{k:cal.loc[(k,'R1-G'),'time'] for k in REP}))
    dump(d,'scurve_roots',ro)
    score=p.groupby('choice',as_index=False).agg(success=('lock','mean'),trials=('case','size'),jitter=('jitter','mean'),lock_ui=('first_lock','mean'),slips=('slip','sum'))
    score['cost']=score.jitter+score.lock_ui*1e-6
    dump(d,'loop_selection',score)
    print(score.to_string(),time.perf_counter()-start,flush=True)
    assert len(p)==1728 and score.success.max()>.75
def freeze(r,d):
    a=get(r/'develop','loop_selection').sort_values(['success','cost','choice'],ascending=[False,True,True]).iloc[0]
    c=config()
    kp,ki=c['kp_ki'][int(a.choice)]
    # Local linear check, delayed vote in the third state. K is the negative local derivative.
    data=[]
    for t in get(r/'develop','scurve_roots').query("filtered and stable").itertuples():
        K=-t.slope
        F=np.array([[1,16,kp+16*ki],[0,1,ki],[-K,0,0]])
        rho=max(abs(np.linalg.eigvals(F)))
        data.append(dict(case=t.case,snr=t.snr,phase=t.phase,K=K,spectral_radius=rho,linear_stable=rho<1))
    dump(d,'linear_check',data)
    write(d/'cdr_configuration.json',dict(**c,kp=kp,ki=ki,frozen=now(),choice=int(a.choice),selection_sha=sha(r/'develop/loop_selection.csv'),
          rule='min failures, then mean jitter UI + 1e-6 * mean first lock UI',interpolation='32 taps Kaiser beta13,4096 segments,linear'))
    print(kp,ki,flush=True)

