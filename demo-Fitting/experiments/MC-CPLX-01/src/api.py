"""Explicit, differentiable V1/V2 inference. No training dependencies."""
import torch as T, json,hashlib,importlib.util,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parents[1]/'models'
spec=importlib.util.spec_from_file_location('_mc01_fixed_equations',BASE/'__init__.py')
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
def decode(t,entry,raw):
    if hashlib.sha256(raw).hexdigest()!=entry['coefficient_hash']:raise ValueError('coefficient hash')
    b=json.loads(raw.decode('utf-8-sig'))
    reg=M.REGISTRY[t]
    if b['topology']!=t or entry['topology']!=t or b['run_id']!=entry['run_id'] or entry['architecture_version']!=reg['model'] or entry['parameter_order']!=reg['order'] or entry['original_model_hash']!=reg['sha256']:raise ValueError('model identity')
    p=T.tensor(b['theta'],dtype=T.float64)
    if p.shape!=(reg['count'],) or not T.isfinite(p).all():raise ValueError('invalid coefficients')
    return p
def load_model(topology,version,run_id,registry_path=None):
    t=topology
    if version=='V1' and run_id=='original':
        p=M._load(t,T.device('cpu'))
    elif version=='V2':
        path=Path(registry_path) if registry_path else ROOT/'models/V2/registry.json'
        index=json.loads(path.read_text('utf8'))
        entry=index[run_id]
        if any(digest(BASE/k)!=h for k,h in entry['engine_hash'].items()):raise ValueError('engine hash')
        p=decode(t,entry,(path.parent/entry['file']).read_bytes())
    else:raise ValueError('explicit version + run_id required')
    def predict(circuit_parameters,frequency_hz):
        x=T.as_tensor(circuit_parameters,dtype=T.float64)
        if x.ndim==1:x=x[None]
        f=T.as_tensor(frequency_hz,dtype=T.float64,device=x.device)
        if x.ndim!=2 or x.shape[1]!=len(M.REGISTRY[t]['order']) or not T.isfinite(x).all() or (x<=0).any():raise ValueError('positive SI [B,D]')
        if f.ndim!=1 or not f.numel() or not T.isfinite(f).all():raise ValueError('finite Hz vector')
        return evaluate(t,x,f,p.to(x.device))
    return predict
def predict_complex(topology,circuit_parameters,frequency_hz,*,version,run_id,registry_path=None):
    return load_model(topology,version,run_id,registry_path)(circuit_parameters,frequency_hz)
