"""Continuous SISO systems, q=s/Rs. Read output at the left edge of a hold."""
import numpy as np
from numba import njit
from scipy import linalg,signal
from .audit import C,V,DEP,validate_copy
from ..signals import pam
from ..cascade.physics import polynomials,ac,RS
from functools import lru_cache

def sequence(seed,split):
    g=C['guard']
    n=C['length'][split]+2*g
    return pam(np.random.default_rng([seed,split+1,501]).integers(0,2,(C['period'][split],2),dtype=np.uint8))

def tf(n,d):
    return tuple((v*RS**np.arange(len(v)))[::-1] for v in (n,d))

def state(h):
    a,b,c,d=signal.tf2ss(*h)
    # diagonal similarity, no pole cancellation
    a,(k,_)=linalg.matrix_balance(a,permute=False,separate=True)
    return a,b/k[:,None],c*k,d

def channel(fc):return polynomials(fc,[])[0]

def joint(s,t):
    a,b,c,d=s
    e,f,g,h=t
    return np.block([[a,np.zeros((len(a),len(e)))],[f@c,e]]),np.vstack((b,f@d)),np.hstack((h@c,g)),h@d

def system(h,fc):return joint(state(channel(fc)),state(h))

def response(ss,hz):
    a,b,c,d=ss
    q=2j*np.pi*hz/RS
    return (c@np.linalg.solve(q[:,None,None]*np.eye(len(a))-a,b[None])+d).ravel()

def zoh(ss,s):
    a,b,c,d=ss
    m=np.zeros((len(a)+1,len(a)+1))
    m[:-1,:-1]=a
    m[:-1,-1:]=b
    e=linalg.expm(m/s)
    return e[:-1,:-1].copy(),e[:-1,-1].copy(),c.ravel(),d.item()

@njit(nogil=True,cache=True)
def advance(a,b,c,d,x,v):
    y=np.empty(len(x))
    w=np.empty_like(v)
    for i,u in enumerate(x):
        yi=d*u
        for j in range(len(v)):
            yi+=c[j]*v[j]
            w[j]=b[j]*u
            for k in range(len(v)):
                w[j]+=a[j,k]*v[k]
        v,w=w,v
        y[i]=yi
    return y,v

def run(sys,x,v=None):
    return advance(*sys,x,np.zeros(len(sys[0])) if v is None else v.copy())

@njit(nogil=True,cache=True)
def states(a,b,x,v):
    n=len(v)
    y=np.empty((len(x),n+1))
    w=v.copy()
    for i,u in enumerate(x):
        y[i,n]=u
        for j in range(n):
            y[i,j]=v[j]
            r=b[j]*u
            for k in range(n):r+=a[j,k]*v[k]
            w[j]=r
        v,w=w,v
    return y

def periodic_state(ss,x):
    a,b,c,d=zoh(ss,1)
    _,end=run((a,b,c,d),x)
    v=np.linalg.solve(np.eye(len(a))-np.linalg.matrix_power(a,len(x)),end)
    return states(a,b,x,v)

def rows(ss,s):
    a,b,c,d=zoh(ss,s)
    m=np.empty((s,len(c)+1))
    for i in range(s):
        m[i,:-1],m[i,-1]=c,d
        d,c=d+c@b,c@a
    return m

def periodic(ss,x,s):
    return (periodic_state(ss,x)@rows(ss,s).T).ravel()

def err(x,r):
    return np.linalg.norm(x-r)/max(np.linalg.norm(r),1e-11)

@lru_cache(None)
def frozen():
    import importlib.util,sys
    validate_copy()
    spec=importlib.util.spec_from_file_location('_e1b02_v1',DEP/'__init__.py')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def adapter(topology,model_version,circuit_parameters,frequency_hz,device='cpu',dtype='float64'):
    if model_version in ('Bypass','ideal'):
        h=polynomials(20,[] if model_version=='Bypass' else circuit_parameters)[1]
        return dict(H_complex=ac(h,np.asarray(frequency_hz)),tf=h,model_metadata=model_version)
    if model_version=='Spectre-AC':
        return dict(H_complex=np.asarray(circuit_parameters,dtype=complex),frequency_hz=frequency_hz,model_metadata=model_version)
    if model_version!=V or str(dtype) not in ('float64','torch.float64'):raise ValueError('explicit V1 and float64 required')
    import torch as T
    m=frozen()
    x=T.as_tensor(circuit_parameters,device=device,dtype=T.float64)
    if x.ndim==1:x=x[None]
    if x.shape[1]!=len(m.REGISTRY[topology]['order']) or (x<=0).any() or not x.isfinite().all():raise ValueError('positive SI')
    p=m._load(topology,x.device)
    if topology=='SD-CTLE':
        n,d=m.sd.poly(x,*m.sd.devices(x,p,'C8')).split(3,1)
        tau=m.sd.tau(x,p)
    else:
        n,d,t=m.three.poly(x,*m.three.parts(x,p,6)).split([4,4,1],1)
        tau=t[:,0]
    z=T.zeros_like(tau[:,None])
    full=T.cat([d,z],1)+T.cat([z,d*tau[:,None]],1)
    f=T.as_tensor(frequency_hz,dtype=T.float64,device=device)
    q=2j*T.pi*f/RS
    def scale(v):return v*v.new_tensor([RS**i for i in range(v.shape[1])])
    def poly(v):
        r=0
        for a in reversed(v.split(1,1)):r=r*q+a
        return r
    u,v=scale(n),scale(full)
    h=poly(u)/poly(v)
    a,b,c,d0=torch_state(u,v)
    poles=T.linalg.eigvals(a)
    zeros=T.linalg.eigvals(torch_state(u[:,:-1],u)[0])
    return dict(H_complex=h,H_real=h.real,H_imag=h.imag,magnitude_db=20*T.log10(h.abs()),phase_deg=T.rad2deg(h.angle()),
        numerator_coefficients=n,denominator_coefficients=full,base_denominator=d,tau=tau,
        continuous_state_space=(a,b,c,d0),poles=poles*RS,zeros=zeros*RS,stability_information=(poles.real<0).all(1),
        model_metadata=dict(version=V,topology=topology,**m.REGISTRY[topology]))

def torch_state(n,d):
    import torch as T
    batch,k=n.shape
    eye=T.eye(k,dtype=n.dtype,device=n.device)[None].expand(batch,k,k)
    a=T.cat([(-d[:,:-1].flip(1)/d[:,-1:])[:,None],eye[:,:-1]],1)
    return a,eye[:,:,:1],(n.flip(1)/d[:,-1:])[:,None],n.new_zeros(batch,1,1)

def differentiable(t,x,fc,s,tx):
    """Batch exact hold. Propagate at UI boundaries and read all s fractional phases."""
    import torch as T
    a,b,c,d=adapter(t,V,x,[28e9],x.device)['continuous_state_space']
    w=2*np.pi*fc/56
    h=a.new_tensor([[-np.sqrt(2)*w,-w*w],[1,0]]).expand(len(a),2,2)
    bottom=T.cat([b@a.new_tensor([[0,w*w]]),a],2)
    A=T.cat([T.cat([h,a.new_zeros(len(a),2,a.shape[1])],2),bottom],1)
    B=a.new_zeros(len(a),A.shape[1],1)
    B[:,0,0]=1.
    M=T.cat([T.cat([A,B],2),a.new_zeros(len(a),1,A.shape[1]+1)],1)
    E=T.matrix_exp(M/s)
    U=T.linalg.matrix_power(E,s)
    r=T.cat([a.new_zeros(len(a),1,2),c,d],2)
    obs=[]
    for _ in range(s):
        obs.append(r)
        r=r@E
    v=T.zeros_like(B)
    history=[]
    for value in tx.unbind():
        row=T.cat([v,value.expand(len(a),1,1)],1)
        history.append(row)
        v=U[:,:-1]@row
    return (T.cat(history,2).transpose(1,2)@T.cat(obs,1).transpose(1,2)).flatten(1)

