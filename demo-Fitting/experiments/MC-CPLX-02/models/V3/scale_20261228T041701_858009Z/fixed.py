"""Explicit, differentiable V1/V2 inference. No training dependencies."""
import torch as T, json,hashlib,importlib.util,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=Path(__file__).resolve().parent/'engine'
spec=importlib.util.spec_from_file_location('_mc02_engine',BASE/'__init__.py')
M=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=M
spec.loader.exec_module(M)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def arrays(t,x,p):
    if t=='SD-CTLE':
        n,d=M.sd.poly(x,*M.sd.devices(x,p,'C8')).split(3,1)
        tau=M.sd.tau(x,p)
    else:
        n,d,v=M.three.poly(x,*M.three.parts(x,p,6)).split([4,4,1],1)
        tau=v[:,0]
    return n,d,tau
def expand(d,tau):
    z=T.zeros_like(d[:,:1])
    return T.cat([d,z],1)+T.cat([z,d*tau[:,None]],1)
def poly(c,s):
    v=c[:,-1:]
    for j in reversed(range(c.shape[1]-1)):v=v*s+c[:,j:j+1]
    return v
def evaluate(t,x,f,p):
    n,d,tau=arrays(t,x,p)
    s=2j*T.pi*f
    h=poly(n,s)/(poly(d,s)*(1+s*tau[:,None]))
    return dict(H_complex=h,H_real=h.real,H_imag=h.imag,magnitude_db=20*T.log10(h.abs()),phase_deg=T.rad2deg(h.angle()),numerator_coefficients=n,denominator_coefficients=expand(d,tau),base_denominator=d,tau=tau)
