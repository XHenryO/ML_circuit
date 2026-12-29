"""Single-sided Hz convention. Only the white-noise generator has a random scale."""
from .common import *
from numba import njit
from scipy import fft
from scipy.special import ndtr
from functools import lru_cache
L=N['period']*8
FS=N['fs']
FC=N['fc']
F=np.fft.rfftfreq(L,1/FS)
DF=FS/L
BINF=FC*np.pi/(2*np.sqrt(2))
LEVEL=np.array([-3.,-1.,1.,3.])
VALID=slice(640,131712)
def Q(x):return ndtr(-x)
def reference():
    x=a.sequence(N['power_ref'],1)
    pre=periodic(state(channel(20)),x,8)
    return np.var(pre[VALID]),pre
def ratio(s):return 0. if s=='clean' else 10.**(-float(s)/10.)
@lru_cache(None)
def band(path):
    assert path in ('P1','P2','P3')
    z=1j*F/FC
    b=1/(1+np.sqrt(2)*z+z*z)
    if path!='P1':b*=np.cos(np.pi/2*np.clip((F-80e9)/20e9,0,1))**2
    b[-1]=0
    w=abs(b)**2*DF
    w[0]*=.5
    return b,w.sum(),w/w.sum()
def transfer(path,model):
    if path=='P1':return a.ac(model,F)
    h=np.zeros(len(F),complex)
    h[F<=100e9]=a.response_grid(FREQ,model,F[F<=100e9])
    return h
def factor(h,path):return (abs(h)**2)@band(path)[2]
def loss_torch(clean,gain,complex_h,input_var,power_weights):
    """power_weights are fixed quadrature coefficients; no detach on any learnable argument."""
    return clean+gain.square()*input_var*(complex_h.abs().square()*power_weights).sum()
def white(seed,rep):
    return np.random.default_rng([N['noise_root'],int(seed),int(rep)]).standard_normal(L)
def shape(x,path):
    b,bw,_=band(path)
    return fft.rfft(x)*b*np.sqrt(FS/(2*bw))
def propagate(w,h):return fft.irfft(w*h,n=L)
def fit(Y,x,var):
    cross=Y@x/len(x)
    denom=np.einsum('ij,ij->i',Y,Y)/len(x)+var
    g=cross/denom
    cost=np.mean(x*x)-cross*g
    valid=(g<0)&(denom>1e-24)&np.isfinite(cost)
    assert valid.any()
    i=int(np.argmin(np.where(valid,cost,np.inf)))
    return i,g[i],cost[i]
def calibration(raw,noise):
    rec=choose(raw)
    y=windows(raw);t=a.target(CAL)
    base=fit(y,t,0.)
    assert base[0]==rec['d'] and abs(base[1]-rec['gain'])<1e-11
    for rx in RXS:
        for s in SNR:
            v=noise*ratio(s)
            i,g=(rec['d'],rec['gain']) if rx=='RX0' or s=='clean' else fit(y,t,v)[:2]
            yield rx,s,i,g,np.mean((y[i]*g-t)**2)+g*g*v
@njit(cache=True,nogil=True)
def conditional(y,x,sd):
    # Telescoping Gaussian region masses about the true Gray level (stable erfc tails).
    hamming=((0,1,2,1),(1,0,1,2),(2,1,0,1),(1,2,1,0))
    be=0.;se=0.
    for i in range(len(x)):
        lab=int((x[i]+3)*.5);z=y[i]
        if sd==0.:
            j=int(z>=-2)+int(z>=0)+int(z>=2)
            be+=hamming[lab][j];se+=int(lab!=j)
        else:
            for j in range(3):
                sign=1 if lab<=j else -1
                tail=.5*math.erfc(sign*(2*j-2-z)/(math.sqrt(2.)*sd))
                be+=tail*sign*(hamming[lab][j+1]-hamming[lab][j])
                if j==lab or j==lab-1:se+=tail
    return be/(2*len(x)),se/len(x)

