from .common import *
from functools import lru_cache
from ..physical.base import frozen
import importlib.util

@lru_cache(None)
def api(t):
    f=MC/'src/api.py'
    check(f,K['api'])
    check(REG,K['registry'])
    spec=importlib.util.spec_from_file_location('_pinned_mc',f)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_model(t,'V2',model(t)['run_id'],REG)

@lru_cache(None)
def params(t,device):
    import torch
    ent=model(t)
    src=D2/t/'coefficients.json'
    check(src,ent['sha256'])
    return torch.tensor(read(src)['theta'],device=device,dtype=torch.float64)

def coefficients(t,x):
    import torch
    mod=frozen()
    p=params(t,x.device)
    if t=='SD-CTLE':
        n,d=mod.sd.poly(x,*mod.sd.devices(x,p,'C8')).chunk(2,1)
        tau=mod.sd.tau(x,p)
    else:
        n,d,c=mod.three.poly(x,*mod.three.parts(x,p,6)).split([4,4,1],1)
        tau=c[:,0]
    pad=torch.nn.functional.pad
    return n,pad(d,(0,1))+pad(d*tau[:,None],(1,0)),tau

def pairs(t,a,z,ii):
    import torch
    x=torch.tensor(a[model(t)['order']].to_numpy()[ii],dtype=torch.float64)
    n,d,_=coefficients(t,x)
    return [(tf(z['n'][i],z['full_d'][i]),tf(n[j].numpy(),d[j].numpy())) for j,i in enumerate(ii)]

