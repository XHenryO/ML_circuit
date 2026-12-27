"""Frozen Model C, SI inputs. Coefficients always in ascending s powers."""
from pathlib import Path
import importlib.util
import sys
import torch as T
PROJECT=Path(__file__).resolve().parents[3]
base=PROJECT/'models'
spec=importlib.util.spec_from_file_location('_e1b_frozen',base/'__init__.py')
models=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=models
spec.loader.exec_module(models)
for mod in (models,models.sd,models.three):
    if Path(mod.__file__).resolve().parent!=base:raise ImportError('foreign Model C')
def coefficients(topology,circuit_parameters):
    x=T.as_tensor(circuit_parameters,dtype=T.float64)
    if x.ndim==1:x=x[None]
    if x.ndim!=2 or x.shape[-1]!=len(models.REGISTRY[topology]['order']) or not T.isfinite(x).all() or (x<=0).any():
        raise ValueError('expected [batch,parameters] in positive SI units')
    p=models._load(topology,x.device)
    if topology=='SD-CTLE':
        sd=models.sd
        n,d=sd.poly(x,*sd.devices(x,p,'C8')).split(3,1)
        tau=sd.tau(x,p)
    else:
        three=models.three
        n,d,t=three.poly(x,*three.parts(x,p,6)).split([4,4,1],1)
        tau=t[:,0]
    z=T.zeros_like(tau[:,None])
    complete=T.cat([d,z],1)+T.cat([z,d*tau[:,None]],1)
    return n,d,tau,complete

def predict_complex(topology,circuit_parameters,frequency_hz):
    n,d,tau,complete=coefficients(topology,circuit_parameters)
    f=T.as_tensor(frequency_hz,dtype=T.float64,device=n.device)
    if f.ndim!=1 or f.numel()==0 or not T.isfinite(f).all():raise ValueError('finite Hz vector')
    scale=2*T.pi*1e10
    u=1j*(f/1e10)
    def poly(c):
        a=c[:,-1:]*(scale**(c.shape[1]-1))
        for j in reversed(range(c.shape[1]-1)):a=a*u+c[:,j:j+1]*(scale**j)
        return a
    h=poly(n)/(poly(d)*(1+u*(scale*tau[:,None])))
    return dict(H_complex=h,H_real=h.real,H_imag=h.imag,magnitude_db=20*T.log10(h.abs()),
        phase_deg=T.rad2deg(T.angle(h)),numerator_coefficients=n,denominator_coefficients=complete,
        base_denominator=d,tau=tau)
