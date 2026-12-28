"""Inference from one explicit V3 coefficient registry, no label access."""
from pathlib import Path
import hashlib,json,sys,importlib.util
import torch as T
def load_model(topology,version,run_id,registry_path=None):
    if version!='V3' or not run_id or run_id=='latest':raise ValueError('specify V3 and its full model ID')
    reg=Path(registry_path) if registry_path else Path(__file__).with_name('registry.json')
    entry=json.loads(reg.read_text('utf8'))[run_id]
    d=reg.parent
    if entry['topology']!=topology or entry['model_id']!=run_id:raise ValueError('wrong topology or id')
    for k,v in entry['hashes'].items():
        if hashlib.sha256((d/k).read_bytes()).hexdigest()!=v:raise ValueError(k)
    spec=importlib.util.spec_from_file_location('_mc02_fixed',d/'fixed.py')
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    vals=json.loads((d/entry['file']).read_bytes())
    if vals['model_id']!=run_id or vals['topology']!=topology:raise ValueError('model mismatch')
    p=T.tensor(vals['theta'],dtype=T.float64)
    info=api.M.REGISTRY[topology]
    if info['order']!=entry['order'] or info['count']!=p.numel() or not T.isfinite(p).all():raise ValueError('invalid coefficients')
    def predict(circuit_parameters,frequency_hz):
        x=T.as_tensor(circuit_parameters,dtype=T.float64)
        if x.ndim==1:x=x[None]
        f=T.as_tensor(frequency_hz,dtype=T.float64,device=x.device)
        if x.ndim!=2 or x.shape[1]!=len(info['order']) or not T.isfinite(x).all() or (x<=0).any():raise ValueError('positive SI [B,D]')
        if f.ndim!=1 or not f.numel() or not T.isfinite(f).all() or (f<0).any():raise ValueError('finite Hz vector')
        return api.evaluate(topology,x,f,p.to(x.device))
    return predict
def predict_complex(topology,circuit_parameters,frequency_hz,*,version,run_id,registry_path=None):
    return load_model(topology,version,run_id,registry_path)(circuit_parameters,frequency_hz)
