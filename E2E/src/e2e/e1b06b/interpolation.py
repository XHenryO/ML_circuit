"""Periodic reference and random-access bandlimited reconstruction. All waveforms are 8 SPS."""
import numpy as np
from scipy import fft
from numba import njit
def shift(y,delay):
    return fft.irfft(fft.rfft(y)*np.exp((2j*np.pi*delay)*fft.rfftfreq(len(y),1/8)),n=len(y))
def kernel():
    d=np.arange(-15,17)[None,:]-np.arange(4097)[:,None]/4096
    w=np.sinc(d)*np.i0(13*np.sqrt(np.maximum(0.,1-(d/16)**2)))/np.i0(13.)
    w/=w.sum(1)[:,None]
    w[0]=0;w[0,15]=1;w[-1]=0;w[-1,16]=1
    return w
W=kernel()
@njit(inline='always',fastmath=True)
def at(y,t,w):
    u=t*8
    n=int(u)
    p=(u-n)*4096
    j=int(p);z=p-j
    v=0.
    for k in range(32):v+=y[n+k-15]*(w[j,k]+z*(w[j+1,k]-w[j,k]))
    return v
@njit(cache=True,nogil=True)
def gather(y,t,w):
    v=np.empty(len(t))
    for i in range(len(t)):v[i]=at(y,t[i],w)
    return v
def sample(y,t):
    assert t.min()>2 and t.max()<len(y)/8-3
    return gather(y,t,W)

