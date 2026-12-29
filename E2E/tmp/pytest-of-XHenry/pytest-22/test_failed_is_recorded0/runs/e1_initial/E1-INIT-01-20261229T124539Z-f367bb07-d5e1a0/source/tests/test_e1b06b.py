import numpy as np
from e2e.e1b06b.common import config,diffphase
def test_b6_plan():
    c=config()
    ids=sum([c[k] for k in ['history','development','test','confirm']],[])
    assert len(set(ids))==len(ids) and c['sps']==8 and c['code_count']==64
    assert abs(diffphase(.01-.99)-.02)<1e-12
def test_b6_interpolation():
    from e2e.e1b06b.interpolation import sample
    t=np.arange(8192)/8
    y=np.sin(2*np.pi*.61*t)
    u=np.linspace(4,1001,3151)
    assert max(abs(sample(y,u)-np.sin(2*np.pi*.61*u)))<1e-4
def test_b6_causality():
    from e2e.e1b06b.cdr import track
    rng=np.random.default_rng(17)
    x=rng.normal(size=8192*8)
    y=x.copy();y[5000*8:]=10.
    a,b=[track(z,4096,.25,0,.02,5e-6) for z in [x,y]]
    np.testing.assert_array_equal(a,b)

