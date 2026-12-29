"""Exact 06B sampler, closed loop, one frame registration and scoring."""
from .common import *
from ..e1b06b.simulation import track,synchronize,SYNC,score,W,add_stats,diagnose
from ..physical.base import periodic,system
CAP,STEADY=conf['short']
N=sig.length(CAP,STEADY)
def trials(bank,gain,delay,seeds,reps,continuous=None):
    if continuous is None:c,b,_=sig.spectra(N,bank)
    else:
        f=fft.rfftfreq(8*N,1/448e9);u=1j*f/20e9
        pre=1/(1+np.sqrt(2)*u+u**2);pre[-1]=0
        bw=(np.sum(abs(pre)**2)-.5)*56e9/N
        b=a.ac(continuous,f)*pre*np.sqrt(448e9/(2*bw));ss=system(continuous,20)
    out=[]
    for seed in seeds:
        x=sig.symbols(seed,N)
        y=sig.signal(x,c) if continuous is None else periodic(ss,x,8)
        for rep in range(reps):
            z=gain*(y+sig.noise(sig.white(seed,rep,N),b)*sigmas('20'))
            for ph in conf['phases']:
                t=track(z,CAP+STEADY+48,ph,0,conf['kp'],conf['ki'])
                u,delta,data=synchronize(t,x,CAP,STEADY,1.,delay)
                met=score(z,x,delta,data,CAP,STEADY,W,True)
                out.append(dict(seed=seed,rep=rep,initial=ph,**dict(zip(SYNC,u,strict=True)),**add_stats(met),failure=diagnose(u,CAP+STEADY)))
    tab=pd.DataFrame(out)
    assert np.isfinite(tab.mse).all() and (tab.min_spacing>0).all()
    return tab

