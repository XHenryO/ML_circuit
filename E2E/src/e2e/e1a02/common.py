from ..e1b06c03pilot.common import *
from ..e1b06c03pilot import common as r2
from ..e1b04b.optimizer import search,boundary
from ..e1b04b.paths import spectrum_stats
from ..e1b03.v2 import coefficients
from ..e1b06c01.compare import margin,tag
from scipy import optimize,stats
from importlib import metadata
CODE='e1a02'
SRC=ROOT/'src/e2e'/CODE
DOC=ROOT/'docs'/CODE
CFG=ROOT/'configs'/CODE/'formal.json'
Q=read(CFG)
PN=PS/100
TH=Q['thresholds']
ROUTE=r2.RUNS/Q['route2']
OTHER=r2.REPORTS/Q['route2']
STAGES=['00_preflight','00_baseline','01_free_equalizer','02_target','03_gradient','003','004','005','006','03_freeze','04_endpoints','04_006','04_others','05_analysis','06_figures','07_reports']
def location(r,k):
    return r/'03_inverse_fit'/k if k.isdigit() else r/k
def vrow(prefix,x,keys=ORDER):return {prefix+k:float(y) for k,y in zip(keys,x,strict=True)}
def poles(tf):
    return dict(poles_q=json.dumps([[p.real,p.imag] for p in np.roots(tf[1])]),
                zeros_q=json.dumps([[p.real,p.imag] for p in np.roots(tf[0])]),
                max_pole_rad_s=max(np.roots(tf[1]).real)*56e9)
def acdata(f,h):
    ph=np.unwrap(np.angle(h))
    return pd.DataFrame(dict(frequency_hz=f,H_real=h.real,H_imag=h.imag,magnitude_db=20*np.log10(abs(h)),
        phase_deg=np.angle(h,deg=True),phase_unwrapped_deg=np.degrees(ph),group_delay_ps=-np.gradient(ph,f)*1e12/(2*np.pi)))
def errors(ad,fd):
    err=abs(ad-fd);rel=err/np.maximum(1e-12,np.maximum(abs(ad),abs(fd)))
    co=cosine(ad,fd)
    return err,rel,co,((err<=TH['abs'])|(rel<=TH['rel']))&((co>=TH['min_cos']) or np.linalg.norm(ad)<C['small'])
def startpoints():return get(SHARED,'initial_candidates').set_index('slot',drop=False)
def validate_input():
    check(SHARED/'load_shared.py',sha(r2.SRC/'load_shared.py'))
    return shared().verify(Q['dataset_sha'])


def physical(z):
    x=torch.as_tensor(LO)*torch.exp(z*torch.as_tensor(SPAN))
    n,d,_=coefficients(T,x[None])
    s=torch.as_tensor(2j*np.pi*FREQ)
    def poly(c):
        y=c[0,-1]
        for u in reversed(c[0,:-1].unbind()):y=y*s+u
        return y
    return poly(n)/poly(d)

