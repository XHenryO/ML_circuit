"""Exchange only static sampling times. Dynamic samples remain a separate observation."""
from .common import *
from .receiver import model

def eye(h,row):
    x,y,n=sig.draw(F['test'][0],0,CAP,STEADY,(FREQ,h))
    z=row.gain*(y+sigmas('20')*n)
    tr=track(z,CAP+STEADY+48,0.,0,conf['kp'],conf['ki'])
    u,delta,val=synchronize(tr,x,CAP,STEADY,1.,row.ag_delay)
    idx=CAP+np.arange(512)
    offsets=np.arange(-32,33)/32
    samples=interpolate(z,(80+idx[:,None]+delta[idx,None]+offsets[None,:]).ravel()).reshape(len(idx),-1)
    np.testing.assert_allclose(samples[:,32],val[idx],rtol=0,atol=1e-7)
    return pd.DataFrame(dict(path=row.path,case=row.case,method=row.method,index=idx,clock_ui=delta[idx],
        symbol=x[80+idx],**{'s'+str(i):samples[:,i] for i in range(65)}))

def static(h,gain,cohort,times):
    c,b,_=sig.spectra(N,(FREQ,h))
    out={k:[] for k in times}
    for seed in F[cohort]:
        x=sig.symbols(seed,N);signal=sig.signal(x,c)
        for rep in range(8):
            z=gain*(signal+sigmas('20')*sig.noise(sig.white(seed,rep,N),b))
            for method,t in times.items():
                error=shift(z,t)[8*(80+CAP):8*(80+CAP+STEADY):8]-x[80+CAP:80+CAP+STEADY]
                out[method].append(np.mean(error**2))
    return {k:np.mean(v) for k,v in out.items()}

def replay(d,bank,offline):
    m=get(d,'receiver_metrics').query('slot==6')
    if offline:m=m[m.path=='P2']
    par=pd.concat([get(d,'baseline_manifest'),get(d,'candidate_manifest')]).set_index('candidate')
    cross=[];isi=[];parts=[];eyes=[]
    for (k,label,path),g in m.groupby(['case','cohort','path']):
        times=g.set_index('method').time_unwrapped.to_dict()
        values={};dynamic=g.set_index('method').mse
        for row in g.itertuples():
            j=par.loc[row.candidate]
            h=model(j) if path=='P2' else bank[row.candidate]
            info=dict(case=k,cohort=label,path=path,method=row.method,candidate=row.candidate,
                      gain=row.gain,dynamic_mse=row.mse,own_lock=row.time_unwrapped,eligible=row.eligible)
            values[row.method]=static(h,row.gain,label,times)
            pulse=a.reference(FREQ,h,None)*row.gain
            for clock,t in times.items():
                mse=values[row.method][clock]
                meta=dict(info,clock=clock,tau=t,static_mse=mse)
                cross.append(meta)
                y=shift(pulse,t)[::8];n=len(y)//2
                pre=5*np.sum(y[n:]**2);post=5*np.sum(y[1:n]**2);main=5*(y[0]-1)**2
                isi.append(dict(meta,main=main,pre=pre,post=post,noise=row.noise_power,coeff=y[0],first_pre=y[-1],
                                first_post=y[1],analytic=pre+post+main+row.noise_power))
            if k=='05_006_05' and label=='test':eyes.append(eye(h,row))
        for method in ['B','C']:
            if method not in values:continue
            w=values['base']['base']-values[method]['base']
            l=values[method]['base']-values[method][method]
            total=dynamic['base']-dynamic[method]
            parts.append(dict(case=k,cohort=label,path=path,method=method,waveform=w,relock=l,
                              dynamic=total,residual=total-w-l))
    dump(d,'case006_cross_phase_replay',cross);dump(d,'case006_isi_decomposition',isi)
    dump(d,'case006_relock',parts);dump(d,'eye_samples',pd.concat(eyes,ignore_index=True))

