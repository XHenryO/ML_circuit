from ..e1b06b.common import *
from ..e1b05.common import (a,H,LO,HI,SPAN,ORDER,T,FREQ,SPEC,D2,norm,inverse,legal,param_hash,vec,sample,CAL,GRAD)
from ..e1b05.receiver import choose
from ..e1b06a import noise as noise06
from ..e1b06b import signals as sig
from functools import lru_cache
from time import perf_counter as tick
from scipy import fft
from scipy.stats import spearmanr
import torch
torch.set_num_threads(1)
SRC=Path(__file__).resolve().parent
CODE='e1b06c01'
DOC=ROOT/'docs'/CODE
TESTS=ROOT/'tests'/CODE
CFG=ROOT/'configs'/CODE/'formal.json'
C=read(CFG)
BID=C['parents'][-1]
B=ROOT/'review/e1b06b'/BID
BR=ROOT/'runs/e1b06b'/BID
conf=read(B/'cdr_configuration.json')
PS=read(A/'experiment_manifest.json')['Ps']
METH=['A','AG','B','C']
def keys(k):return [f'05_{int(i):03}_{j:02}' for i,steps in C[k].items() for j in steps]
def core():return get(B,'circuit_index').set_index('case',drop=False).loc[keys('steps')].rename_axis(None)
def params(row):return sample(row._asdict() if hasattr(row,'_asdict') else row)
def uniq():return get(B,'circuit_index').drop_duplicates('job_id',keep='last').sort_values('case')
def meta(q):return dict(case=q.case,slot=q.slot,iteration=q.iteration,job_id=q.job_id,parameter_hash=q.parameter_hash)
def reference():return get(B,'communication_metrics').query("cohort=='test'").set_index(['case','receiver','snr'])
def sigmas(s):return (PS*noise06.ratio(s))**.5
def unit(g):return g/np.linalg.norm(g)
def cosine(x,y):
    if min(np.linalg.norm(x),np.linalg.norm(y))<C['small']:return np.nan
    return np.clip(unit(x)@unit(y),-1.,1.)
def peak():
    import ctypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
    if os.name=='nt':
        m=Counters();m.cb=ctypes.sizeof(m)
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),m.cb)
        return m.peak/2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
def sourcefiles():
    return [ROOT/(CODE+'.py'),CFG,*SRC.glob('*.py'),*TESTS.glob('*.py'),*DOC.glob('*.md')]
def hashes(paths):return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
def timers(name,t,count=1,**kw):return dict(task=name,ms=1000*(tick()-t)/count,peak_MiB=peak(),**kw)

