"""Periodic Fourier series of the continuous rectangular hold, one period of N symbols."""
from .base import *
from .rx import *
from scipy import fft,interpolate

@lru_cache(None)
def grid(N,fc,lo=80,hi=100):
    r=np.arange(int(N*hi/56)+1)/N
    f=r*RS
    taper=.5+.5*np.cos(np.pi*np.clip((f/1e9-lo)/(hi-lo),0,1))
    return f,ac(channel(fc),f)*np.sinc(r)*np.exp(-1j*np.pi*r)*taper

def response_grid(f,h,g,method='cubic',dc='real'):
    if method=='linear':z=np.interp(g,f,h)
    else:z=interpolate.CubicSpline(f,h)(np.maximum(f[0],g))
    z[0]=0 if dc=='zero' else h[0].real
    return z

@lru_cache(None)
def symbols(seed,split):
    x=sequence(seed,split)
    return x,fft.fft(x)

def synth(h,N,s,X=None):
    # Fourier coefficient X[k mod N]/N; irfft normalizes by 1/(Ns).
    if X is None:return fft.irfft(h*s,n=N*s)
    return fft.irfft(h*s*np.tile(X,2)[:len(h)],n=N*s)

def fits(y,seed,s):
    return calibrate(y,symbols(seed,0)[0][80:4176],s)

def capture(y,p,t,s,fit):
    return measures(y,t,p,s,(fit,))[0][0]

def diagnostics(f,h,pair,fc,seed):
    from ..cascade.receive import Receiver,timing
    m=ac(pair,f)
    a=system(pair,fc)
    x,X=symbols(seed,1)
    N=len(x)
    s=8
    g,w=grid(N,fc)
    exact=ac(pair,g)
    yt=periodic(a,x,s)
    freq=fft.rfft(yt)
    # Spectral direct sum checked against padded real IFFT, no sampled-NRZ FFT.
    g0,w0=grid(len(symbols(seed,0)[0]),fc)
    t=x[80:16464]
    rec={}
    for label,h0 in [('P2',m),('P3',h)]:
        z=response_grid(f,h0,g)
        y=synth(z*w,N,s,X)
        p=synth(z*w,N,s)
        yc=synth(response_grid(f,h0,g0)*w0,len(symbols(seed,0)[0]),s,symbols(seed,0)[1])
        fit=fits(yc,seed,s)
        val=capture(y,p,t,s,fit)
        if label=='P2':
            rec['cubic']=err(z,exact)
            rec['linear']=err(response_grid(f,h0,g,'linear'),exact)
            rec['p1_vs_band']=err(yt,y)
            rec['exact_band']=err(y,synth(exact*w,N,s,X))
            rec['dc_physical']=abs(exact[0]-z[0])
            rec['direct_sum']=max(abs(y[j]-((z*w*np.tile(X,2)[:len(g)])@np.exp(2j*np.pi*np.arange(len(g))*j/(N*s))*2-z[0]*X[0]).real/N) for j in [0,79,640,10001])
            core=z*w
            rec['precursor_energy']=np.sum(p[N*s//2:]**2)/(p@p)
            # Cross-check the periodic inverse with an independent state recursion.
            v=periodic_state(a,x)
            rec['periodic']=err(yt,run(zoh(a,s),np.repeat(x,s),v[0,:-1])[0])
            rec['grid']=err(y,synth(core,N,16,X)[::2])
            rec['heldout_cubic']=err(interpolate.CubicSpline(f[::2],h[::2])(f[1::2]),h[1::2])
            rec['heldout_linear']=err(np.interp(f[1::2],f[::2],h[::2]),h[1::2])
        else:
            for name,lo,hi,method,dc in [('linear',80,100,'linear','real'),('zero_dc',80,100,'cubic','zero'),('edge90',90,100,'cubic','real'),('edge70',70,90,'cubic','real')]:
                g1,w1=grid(N,fc,lo,hi)
                temp=response_grid(f,h,g1,method,dc)*w1
                u=synth(temp,N,s,X)
                rec[name]=err(u,y)
                alt=capture(u,synth(temp,N,s),t,s,fit)
                for k in ['eh','ew','mse','ber','isi']:rec[name+'_'+k]=abs(val[NAMES.index(k)]-alt[NAMES.index(k)])
            cal=timing(yc,symbols(seed,0)[0][80:4176],80,8,dict(max_ui=9))
            rec['cal_check']=max(abs(np.array(cal)-fit))
            q=Receiver(y,t,80,8,p,dict(min_level=100,q=.01,thresholds=[-2,0,2],isi_radius=24,isi_extended=48)).measure(cal)[0]
            rec['rx_check']=max(abs(val[NAMES.index(k)]-q[k]) for k in ['mse','ber','ser','eh','ew','raw_eh','left1','right3'])
            rec['center']=err(y[::8],synth(z*w,N,16,X)[::16])
    return rec

