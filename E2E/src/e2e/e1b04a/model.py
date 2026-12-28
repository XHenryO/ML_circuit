"""One UI-rate state recursion, a fractional readout and a periodic differentiable counterpart."""
from .common import *
from ..e1b03.v2 import coefficients, api
from ..e1b03.grad import powers
from ..physical.base import tf, system, periodic, torch_state, sequence, RS, ac, err
from ..physical.reference import calibrate, measures, NAMES, grid, synth, response_grid
from functools import lru_cache
import torch

torch.set_num_threads(1)
CAL=C['seeds']['cal']
GRAD=C['seeds']['grad']
TEST=C['seeds']['test']
@lru_cache(None)
def tx(seed):
    assert seed in [CAL,GRAD,*TEST]
    return sequence(seed,int(seed!=CAL))
def target(seed):return tx(seed)[80:80+C['valid'][int(seed!=CAL)]]
def streams():
    return {str(seed):hashlib.sha256(tx(seed).astype('<f8').tobytes()).hexdigest() for seed in [CAL,GRAD,*TEST]}
def pair(x):
    n,d,_=coefficients(T,torch.as_tensor(x,dtype=torch.float64).reshape(1,-1))
    return tf(n.numpy()[0],d.numpy()[0])
def frequency(x,f):
    q=pair(x)
    h=ac(q,f)
    ref=api(T)(torch.tensor(x[None]),f)['H_complex'][0].numpy()
    must(err(h,ref)<1e-8,'API')
    poles=np.roots(q[1])*RS
    must(max(poles.real)<0 and np.isfinite(h).all(),'stability')
    return h,poles
def trace(x,seed,s=S):
    u=tx(seed) if seed is not None else np.r_[1.,np.zeros(C['period'][1]-1)]
    return periodic(system(pair(x),FC),u,s)
def reference(f,h,seed):
    # Only the original AC and communication channel enter this branch.
    u=tx(seed) if seed is not None else None
    n=len(u) if u is not None else C['period'][1]
    g,w=grid(n,FC)
    return synth(response_grid(f,h,g)*w,n,S,None if u is None else np.fft.fft(u))
def fit_base(x):return calibrate(trace(x,CAL),target(CAL),S)
def sampled(y,fit,s=S):return y[80*s+fit[0]:16464*s+fit[0]:s]
def objective(x,fit):
    y=sampled(trace(x,GRAD),fit)
    return np.mean((y*fit[1]+fit[2]-target(GRAD))**2)
def physical_grad(z,d,s):
    # Exact ZOH for a whole UI and a fraction, neither step is quantified in samples.
    x=torch.as_tensor(LO)*torch.exp(z*torch.as_tensor(SPAN))
    n,b,_=coefficients(T,x[None])
    def scale(v):return v*v.new_tensor([RS**j for j in range(v.shape[1])])
    a,b,c,_=torch_state(scale(n),scale(b))
    w=2*np.pi*FC/56
    top=a.new_tensor([[-w*np.sqrt(2),-w*w],[1.,0.]])
    A=torch.cat([torch.cat([top,a.new_zeros(2,4)],1),torch.cat([b[0]@a.new_tensor([[0.,w*w]]),a[0]],1)])
    B=a.new_zeros(6,1)
    B[0,0]=1.
    M=torch.cat([torch.cat([A,B],1),a.new_zeros(1,7)])
    j,k=divmod(int(d),s)
    R=torch.cat([a.new_zeros(1,2),c[0],a.new_zeros(1,1)],1)@torch.matrix_exp(M*(k/s))
    e=torch.matrix_exp(M)
    F=e[:6,:6]
    u=torch.as_tensor(tx(GRAD))
    N=len(u)
    v=torch.linalg.solve(torch.eye(6,dtype=z.dtype)-torch.linalg.matrix_power(F,N),e[:6,6:])
    for p in powers(F,N):
        v=torch.cat([v,p@v],1)
    impulse=torch.cat([v[:,N-1:N],v[:,:N-1]],1)
    states=torch.fft.irfft(torch.fft.rfft(impulse)*torch.fft.rfft(u),n=N)
    return (R@torch.cat([states,u[None]]))[0,80+j:16464+j]
def verify_grid(x,fit):
    z=torch.tensor(norm(x))
    return dict(raw=err(trace(x,GRAD,64)[::8],trace(x,GRAD)),
                fractional=err(physical_grad(z,fit[0]*8,64).numpy(),sampled(trace(x,GRAD),fit)))
def derivative(x,fit):
    z=torch.tensor(norm(x),requires_grad=True)
    y=physical_grad(z,fit[0],S)
    v=sampled(trace(x,GRAD),fit)
    with torch.no_grad():diff=err(y.numpy(),v)
    must(diff<1e-8,'periodic forward')
    L=((fit[1]*y+fit[2]-torch.as_tensor(target(GRAD)))**2).mean()
    g=torch.autograd.grad(L,z)[0].numpy()
    must(np.isfinite(g).all() and 1e-10<np.linalg.norm(g)<1e6,'gradient norm')
    checks=[]
    for k,unit in zip(ORDER,np.eye(7)):
        for h in C['fd']:
            a,b=inverse(norm(x)+h*unit),inverse(norm(x)-h*unit)
            must(legal(a,False) and legal(b,False),'FD domain')
            fd=(objective(a,fit)-objective(b,fit))/(2*h)
            ad=g@unit
            delta=abs(fd-ad)
            rel=delta/max(abs(ad),abs(fd),1e-11)
            checks.append(dict(parameter=k,step=h,ad=ad,fd=fd,absolute=delta,scaled=rel,passed=delta<=C['abs_fd'] or rel<=C['rel_fd']))
    return g,L.item(),diff,checks
def rx(y,p,seed,fit):
    values=measures(y,target(seed),p,S,(tuple(fit),))[0][0]
    return dict(zip(NAMES,values))

