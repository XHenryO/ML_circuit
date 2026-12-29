from .steps import vectors
from .plant import *
from .soft import temp
from .feedback import CAP,STEADY,N as total
from ..e1b06b.interpolation import shift
def cross(h,g,times):
    c,b,_=sig.spectra(total,h)
    out={k:[] for k in times}
    for seed in conf['test']:
        x=sig.symbols(seed,total);y=sig.signal(x,c)
        for j in range(8):
            z=g*(y+sigmas('20')*sig.noise(sig.white(seed,j,total),b))
            for k,t in times.items():
                err=shift(z,t)[8*(80+CAP):8*(80+CAP+STEADY):8]-x[80+CAP:80+CAP+STEADY]
                out[k].append(np.mean(err**2))
    return {k:np.mean(v) for k,v in out.items()}
def run006(r,d):
    cal=get(B,'phase_calibration').set_index(['case','receiver'])
    data=reference();bank=grid()
    locks={m:get(r/m,'r3_'+m+'_lock_points').query("snr=='20'").set_index('case') for m in ['hard','soft']}
    tips=core().query("slot==6");obs={};models={};details=[];pulse=[];sums=[];wave=[];pairs=[]
    grad=get(r/'gradients','gradient_components').query("snr=='20'")
    for q in tips.itertuples():
        k=q.case;h=bank[q.job_id]
        u=cal.loc[k,'R0'];w=cal.loc[k,'R1-G'];ag=w.time;v=data.loc[k,'R2','20'];obs[q.iteration]=v
        p=Plant(params(q),temp(r));models[q.iteration]=p
        where={'AG':ag,'R2':v.time_unwrapped,'Hard':locks['hard'].loc[k].tau,'Soft':locks['soft'].loc[k].tau}
        details.append(dict(**meta(q),**where,gain=u.gain,mse=v.mse,r1=data.loc[k,'R1','20'].mse,ideal=data.loc[k,'R1-G','20'].mse,
             model_ag=p.ag[0],model_soft=p.tau,model_loss=p.loss('C'),model_gain=p.g,**vec(params(q))))
        unit_wave=a.reference(*h,None)*u.gain
        add=u.gain**2*u.noise_gain*sigmas('20')**2
        for t in np.arange(-16,65)/8:pulse.append(dict(case=k,step=q.iteration,time=t,value=unit_wave[round(t*8)]))
        if q.iteration in [5,10,50]:
            for i in [5,10,50]:
                key=f'05_006_{i:02}'
                where[str(i)]=data.loc[key,'R2','20'].time_unwrapped
            mc=cross(h,u.gain,{i:t for i,t in where.items() if i.isdigit()})
            for i,t in where.items():
                if i.isdigit():
                    y=[noise06.waveform(noise06.signal_data(),h=h[1])(s) for s in conf['history']]
                    old=np.mean([np.mean((shift(z,t)[640:131712:8]*u.gain-a.sequence(s,1)[80:16464])**2) for z,s in zip(y,conf['history'])])+add
                    pairs.append(dict(case=k,step=q.iteration,lock_step=int(i),tau=t,static_620=mc[i],analytic_405=old,r2=v.mse,own=v.time_unwrapped))
        for label,t in where.items():
            y=shift(unit_wave,t)[::8];m=len(y)//2
            pre=5*np.sum(y[m:]**2);post=5*np.sum(y[1:m]**2);main=5*(y[0]-1)**2
            sums.append(dict(case=k,step=q.iteration,receiver=label,tau=t,coeff=y[0],amplitude_error=y[0]-1,first_pre=y[-1],first_post=y[1],
               pre_isi=pre,post_isi=post,total_isi=pre+post,main_error=main,noise=add,mse_iid=pre+post+main+add))
        if q.iteration in [5,10,50]:
            y=a.reference(*h,CAL)
            for t in np.arange(168,248)/128:
                loss=np.mean((u.gain*shift(y,t)[640:33408:8]-X)**2)+add
                wave.append(dict(case=k,step=q.iteration,tau=t,expected=loss))
    fd=[]
    for i,j in [(5,10),(10,50)]:
        p=models[i];q=models[j];v=norm(q.x)-norm(p.x);k=f'05_006_{i:02}'
        g=vectors(grad[grad.case==k]);G={m:g[m]@v for m in METH}
        for scale in [.0001,.01,.1,.25,.5,.75,1.]:
            x=inverse(norm(p.x)+v*scale)
            b=Plant(x,p.T)
            fd.append(dict(start=i,end=j,scale=scale,length=np.linalg.norm(v)*scale,**{'dz_'+k:v0*scale for k,v0 in vec(v).items()},
                **{'pred_'+m:u*scale for m,u in G.items()},fixed=b.L(p.tau)-p.L(p.tau),relocked=b.loss('C')-p.loss('C'),
                ideal=b.loss('A')-p.loss('A'),tau=b.tau,branch=b.d,base_branch=p.d,**vec(x)))
    for name,table in [('cross_phase_replay',pairs),('isi_decomposition',sums),('pulse',pulse),('phase',wave),('locks',details),('segments',fd)]:
        dump(d,'case006_'+name,table)
    print(pd.DataFrame(pairs).to_string(index=False),pd.DataFrame(fd).query("scale==1")[['start','pred_B','pred_C','fixed','relocked']])

