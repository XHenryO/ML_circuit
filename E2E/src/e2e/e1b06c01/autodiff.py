"""Double-precision continuous readout, R0 gain path and local implicit VJP."""
from .plant import *
from .soft import differentiable
from ..e1b04a.model import coefficients,powers,torch_state,RS
def var(x):return torch.tensor(x,dtype=torch.float64,requires_grad=True)
def grad(y,x,create=False):return torch.autograd.grad(y,x,retain_graph=True,create_graph=create)[0]
def npv(y):return y.detach().numpy()
def real(y):return y.detach().item()
def jt(freq):return torch.as_tensor(2j*np.pi*freq/56e9)
class Graph:
    def __init__(self,p):
        self.p=p;self.z=z=var(norm(p.x))
        self.x=torch.as_tensor(LO)*torch.exp(z*torch.as_tensor(SPAN))
        n,d,_=coefficients(T,self.x[None])
        def scale(v):return v*v.new_tensor([RS**i for i in range(v.shape[1])])
        self.n,self.d=scale(n),scale(d)
        A,b,c,_=torch_state(self.n,self.d)
        w=2*np.pi*20/56
        top=A.new_tensor([[-np.sqrt(2)*w,-w*w],[1.,0.]])
        M=A.new_zeros(7,7)
        M[:2,:2]=top;M[2:6,:2]=b[0]@A.new_tensor([[0.,w*w]])
        M[2:6,2:6]=A[0];M[0,6]=1.
        self.M=M;self.R=torch.cat([z.new_zeros(2),c.flatten(),z.new_zeros(1)])
        self.E=torch.matrix_exp(M)
        self.states={}
        y=self.read(p.d/8)
        self.g=self.gain(y)
        self.power=(self.h(noise06.F).abs().square()*torch.as_tensor(noise06.band('P1')[2])).sum()*p.amp**2
        assert abs(real(self.g)-p.g)<1e-9 and abs(real(self.power)-p.power)<1e-10
    def h(self,f):
        arg=jt(f)
        def poly(v):
            u=v[-1]
            for i in reversed(range(len(v)-1)):u=u*arg+v[i]
            return u
        return poly(self.n[0])/poly(self.d[0])
    def state(self,seed):
        if seed not in self.states:
            f=self.E[:6,:6];x=torch.as_tensor(a.tx(seed))
            m=len(x);v=torch.linalg.solve(torch.eye(6,dtype=x.dtype)-torch.linalg.matrix_power(f,m),self.E[:6,6:])
            for q in powers(f,m):v=torch.cat([v,q@v],1)
            impulse=torch.cat([v[:,m-1:m],v[:,:m-1]],1)
            states=torch.fft.irfft(torch.fft.rfft(impulse)*torch.fft.rfft(x),n=m)
            self.states[seed]=torch.cat([states,x[None]])
        return self.states[seed]
    def read(self,t,seed=CAL,first=80):
        i=int(np.floor(real(t) if torch.is_tensor(t) else t))
        row=self.R@torch.matrix_exp(self.M*(t-i))
        return row@self.state(seed)[:,first+i:(16464 if seed==GRAD else 4176)+i]
    def gain(self,y):return (y@torch.as_tensor(X))/(y@y)
    def vote(self,t):
        y=self.read(t,first=79)[None];e=self.read(t-.5)[None]
        if self.p.amp:
            spectrum=self.h(F)*torch.as_tensor(filtered())*self.p.amp
            z=torch.fft.irfft(spectrum*torch.exp(t*torch.as_tensor(J)),n=8*N)
            y=y+z[:,632:33408:8];e=e+z[:,636:33404:8]
        assert e.shape[1]+1==y.shape[1]==4097
        return differentiable(y[:,:-1]*self.g,y[:,1:]*self.g,e*self.g,self.p.T)
    def loss(self,t,g):
        self.wave=self.read(t,GRAD)*g
        return (self.wave-torch.as_tensor(Y)).square().mean()+g.square()*self.power
def implicit(f,t,z):
    slope=real(grad(f,t))
    if not np.isfinite(slope) or slope>=-C['min_slope']:raise ValueError('invalid S slope '+str(slope))
    return -npv(grad(f,z))/slope,slope
def evaluate(p,m,aux=None):
    start=tick();g=Graph(p);z=g.z
    f=None
    if m in ['A','AG']:
        t0,gain=p.native if m=='A' else p.ag;t=var(t0)
        y=g.read(t);amp=g.gain(y) if m=='A' else g.g
        ideal=((amp*y-torch.as_tensor(X))**2).mean()
        f=grad(ideal,t,True)
    else:
        t0=aux if m=='B_R2' else p.tau
        if not np.isfinite(t0):raise ValueError('no root')
        t=var(t0);amp=g.g;gain=p.g
    loss=g.loss(t,amp)
    if m=='C':f=g.vote(t)
    forward=tick()-start
    direct,dt=torch.autograd.grad(loss,[z,t],retain_graph=True)
    direct=npv(direct);dt=real(dt);slope=np.nan;der=np.zeros(7)
    if f is not None:
        assert abs(real(f))<1e-8,real(f)
        if m=='C':
            der,slope=implicit(f,t,z)
            if p.sel['risk']:raise ValueError(str(p.sel))
        elif 0<t0<9:
            slope=real(grad(f,t));assert slope>1e-8,slope
            der=-npv(grad(f,z))/slope
    timing=dt*der;total=direct+timing
    if m=='C':
        # Independent VJP on a zero-value implicit surrogate.
        corrected=loss-(f-f.detach())*(dt/slope)
        np.testing.assert_allclose(npv(grad(corrected,z)),total,atol=1e-10,rtol=1e-10)
    back=tick()-start-forward
    if not np.isfinite(total).all() or np.linalg.norm(total)>=C['norm_limit']:raise ValueError('nonfinite/exploding')
    assert abs(real(loss)-p.L(t0,gain))<1e-9
    assert abs(real(amp)-gain)<1e-9
    return dict(loss=real(loss),tau=t0,gain=real(amp),direct=direct,gradient=total,timing=timing,dt=dt,slope=slope,derivative=der,
        waveform=digest(npv(g.wave)),noise=real(g.power*amp**2),forward_ms=forward*1000,backward_ms=back*1000)
def fair(b,c):
    assert abs(b['loss']-c['loss'])<1e-10 and all(b[k]==c[k] for k in ['tau','gain','waveform','noise'])
    np.testing.assert_array_equal(b['gradient'],c['direct'])

