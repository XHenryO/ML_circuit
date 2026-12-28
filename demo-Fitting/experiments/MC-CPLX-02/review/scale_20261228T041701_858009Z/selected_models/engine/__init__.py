"""Unified SI inference. Only the requested frozen coefficients are loaded."""
import json,functools,hashlib
from pathlib import Path
import torch
from . import sd,three
ROOT=Path(__file__).resolve().parent
REGISTRY=json.loads((ROOT/'model_registry.json').read_text())
@functools.lru_cache(None)
def _load(topology,device):
    info=REGISTRY[topology]
    data=(ROOT/topology/'coefficients.json').read_bytes()
    if hashlib.sha256(data).hexdigest()!=info['sha256']:raise ValueError('Coefficient signature mismatch')
    raw=json.loads(data)
    p=raw['theta']['C8'] if topology=='SD-CTLE' else raw['theta']
    assert len(p)==info['count'] and info['order']==raw.get('order',raw.get('inputs'))
    return torch.tensor(p,dtype=torch.float64,device=device)
def evaluate(topology,x,f):
    p=_load(topology,x.device)
    if topology=='SD-CTLE':return sd.evaluate(x,f,p,'C8')
    return three.evaluate(x,f,p,6)
def predict_response(topology,parameters,frequency_hz):
    if topology not in REGISTRY:raise ValueError(topology)
    x=torch.as_tensor(parameters,dtype=torch.float64)
    if x.ndim==1:x=x[None]
    f=torch.as_tensor(frequency_hz,dtype=torch.float64,device=x.device)
    if x.ndim!=2 or x.shape[1]!=len(REGISTRY[topology]['order']) or not torch.isfinite(x).all() or (x<=0).any():raise ValueError('positive SI [B,D]')
    if f.ndim!=1 or not torch.isfinite(f).all() or (f<1e5).any() or (f>1e11).any():raise ValueError('100 kHz to 100 GHz')
    return evaluate(topology,x,f)
def forward_sd(x,f):return predict_response('SD-CTLE',x,f)
def forward_ind(x,f):return predict_response('CTLE-IND',x,f)
def forward_rc(x,f):return predict_response('CTLE-RC',x,f)
def forward_path(x,f):return predict_response('CTLE-Path',x,f)

