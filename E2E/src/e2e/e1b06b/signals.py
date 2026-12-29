"""Independent data and additive noise generators. Only the P3 compact response is read."""
from .common import *
from scipy import fft,interpolate
def symbols(seed,n):
    b=np.random.default_rng([60611,seed,n]).integers(0,2,(n,2),dtype=np.uint8)
    return np.array([-3.,-1.,3.,1.])[2*b[:,0]+b[:,1]]
def white(seed,rep,n):
    return np.random.default_rng([60612,seed,n,rep]).standard_normal(n*8)
def length(cap,steady):return cap+steady+2048
def spectra(n,h):
    f,h=h
    u=np.arange(int(n*100/56)+1)/n
    freq=u*56e9
    z=1j*freq/20e9
    win=(.5+.5*np.cos(np.pi*np.clip((freq-80e9)/20e9,0,1)))
    pre=win/(1+np.sqrt(2)*z+z*z)
    g=interpolate.CubicSpline(f,h)(np.maximum(f[0],freq))
    g[0]=h[0].real
    bw=((abs(pre)**2).sum()-.5)*56e9/n
    return 8*pre*g*np.sinc(u)*np.exp(-1j*np.pi*u),pre*g*np.sqrt(448e9/(2*bw)),bw
def signal(x,g):return fft.irfft(g*np.tile(fft.fft(x),2)[:len(g)],n=len(x)*8)
def noise(w,h):return fft.irfft(h*fft.rfft(w)[:len(h)],n=len(w))
def draw(seed,rep,cap,steady,h):
    n=length(cap,steady)
    a,b,_=spectra(n,h)
    x=symbols(seed,n)
    return x,signal(x,a),noise(white(seed,rep,n),b)

