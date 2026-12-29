"""Independent NumPy/SciPy P1 forward. Exact continuous M3 for signal, 06A quadrature for noise."""
from .common import *
from .hard import N,source,roots,select
from .soft import soft
from ..physical.base import periodic_state,system,rows
from scipy import linalg
from scipy.optimize import brentq
from functools import cached_property
X=a.target(CAL);Y=a.target(GRAD)
F=fft.rfftfreq(N*8,1/448e9)
J=2j*np.pi*F/56e9
@lru_cache(None)
def filtered():
    u=1j*F/20e9
    h=1/(1+np.sqrt(2)*u+u**2);h[-1]=0
    scale=np.sqrt(4*N/(np.sum(abs(h)**2)-.5))
    return fft.rfft(source()[1])*h*scale
def folded(spec,t):
    # Alias the exact shifted two-sided DFT to two phases (data and half-UI edge).
    a=(spec[:,:-1]*np.exp(J[:-1]*t)).reshape(-1,2,2*N).sum(1)
    return (fft.ifft(a,axis=-1).real*.5-spec[:,0:1].real/(8*N))
class Plant:
    def __init__(self,x,T,s='20',branch=None):
        self.x=x;self.T=T;self.amp=sigmas(s)
        self.tf=a.pair(x)
        self.pole=max(np.roots(self.tf[1]).real)*56e9
        if not self.pole<0:raise ValueError('unstable')
        self.ss=system(self.tf,20)
        self.M=np.zeros((7,7));self.M[:6]=np.hstack(self.ss[:2])
        self.R=np.hstack(self.ss[2:])[0]
        self.state=periodic_state(self.ss,a.tx(CAL))
        self.rec=choose((self.state@rows(self.ss,8).T).ravel())
        self.d=self.rec['d'] if branch is None else branch
        q=self.data(self.d/8)
        self.g=(q@X)/(q@q)
        if not np.isfinite(self.g) or not -H['risk_gain']<self.g<0:raise ValueError('invalid gain')
        self.times={}
    @cached_property
    def train(self):return periodic_state(self.ss,a.tx(GRAD))
    @cached_property
    def factor(self):return noise06.factor(noise06.transfer('P1',self.tf),'P1')
    @cached_property
    def power(self):return self.factor*self.amp**2
    @cached_property
    def noise(self):return filtered()*a.ac(self.tf,F)*self.amp
    def data(self,t,grad=False,first=80):
        i=int(np.floor(t));st=self.train if grad else self.state
        r=self.R@linalg.expm(self.M*(t-i))
        return st[first+i:(16464 if grad else 4176)+i]@r
    def L(self,t,g=None):
        g=self.g if g is None else g
        return np.mean((self.data(t,True)*g-Y)**2)+g*g*self.power
    def ideal(self,native):
        # Global 0..9 UI scan from exact sufficient statistics of the held state.
        start=tick()
        idx=np.arange(577);cost=np.empty(len(idx));n=len(X)
        R=rows(self.ss,64)  # 64 readout vectors, no waveform resampling
        stat=[]
        for i in range(10):
            z=self.state[80+i:4176+i]
            U=z.T@z;v=z.T@X;stat.append((U,v))
            xy=R@v;yy=np.sum((R@U)*R,1)
            g=xy/yy if native else self.g
            c=np.where(xy<0 if native else True,(-2*xy+yy*g)*g,np.inf)
            cost[i*64:(i+1)*64]=c[:1 if i==9 else 64]
        def ev(t):
            i=int(np.floor(t));u,v=stat[i];r=self.R@linalg.expm(self.M*(t-i))
            g=(r@v)/(r@u@r) if native else self.g
            return ((g*g*(r@u@r)-2*g*(r@v)+X@X)/n if g<0 else np.inf),g,2*g*((r@self.M)@(u@r*g-v))/n
        cand=[]
        for j in idx[np.isfinite(cost)&(cost<=np.r_[np.inf,cost[:-1]])&(cost<=np.r_[cost[1:],np.inf])]:
            t=j/64;lo=max(t-1/64,0.);hi=min(t+1/64,9.)
            if ev(lo)[2]<0<ev(hi)[2]:t=brentq(lambda u:ev(u)[2],lo,hi,xtol=2e-14)
            c,g,_=ev(t);cand.append((c,t,g))
        _,t,g=min(cand);self.times['A' if native else 'AG']=tick()-start
        return t,g
    @cached_property
    def ag(self):return self.ideal(False)
    @cached_property
    def native(self):return self.ideal(True)
    def vote(self,t):
        y=self.data(t,first=79)[None];e=self.data(t-.5)[None]
        if self.amp:
            z=folded(self.noise,t)
            y=y+z[:,158:8352:2];e=e+z[:,159:8350:2]
        assert e.shape[1]+1==y.shape[1]==4097
        return soft((self.g*y[:,:-1]).ravel(),(self.g*y[:,1:]).ravel(),(self.g*e).ravel(),self.T)
    def root(self,near=None):
        if near is not None:
            f=lambda t:self.vote(t)[0]
            lo,hi=near-.025,near+.025
            if f(lo)>0>f(hi):
                return brentq(f,lo,hi,xtol=2e-14)
        center=self.ag[0];start=tick()
        ts=(np.rint(center*64)+np.arange(-16,17))/64
        val=np.array([self.vote(t) for t in ts])
        rr=roots(ts,*val.T,lambda x,y:brentq(lambda t:self.vote(t)[0],x,y,xtol=2e-14))
        self.sel=select(rr,center);self.times['root']=tick()-start
        return self.sel['tau']
    @cached_property
    def tau(self):return self.root()
    def loss(self,m):
        if m=='A':return self.L(*self.native)
        if m=='AG':return self.L(*self.ag)
        return self.L(self.tau)

