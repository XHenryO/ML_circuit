import os
import numpy as np
from e2e.e1b06a.noise import *
def test_noise():
    assert abs(BINF/1e9-22.21441469)<1e-7
    assert abs(band('P1')[1]-BINF)/BINF<.001
    assert band('P1')[1]>band('P3')[1]==band('P2')[1]
    for k in ('P1','P2','P3'):
        assert abs(factor(np.ones_like(F),k)-1)<1e-13
        assert abs(factor(-2*np.ones_like(F),k)-4)<1e-12
def test_decision():
    for sd in (.04,.5,1.5):
        ber,ser=conditional(LEVEL,LEVEL,sd)
        assert abs(ser-1.5*Q(1/sd))<1e-14
        assert abs(ber-(.75*Q(1/sd)+.5*Q(3/sd)-.25*Q(5/sd)))<1e-14
        assert ber>0
    assert conditional(LEVEL,LEVEL,0)==(0,0)
def test_noise_calibration():
    x=np.tile(LEVEL,1024)
    y=np.stack([-x,-.8*x,x])
    d,g,m=fit(y,x,.1)
    assert d==0 and g<0 and abs(g+5/5.1)<1e-13
def test_common():
    assert np.array_equal(white(40511,1),white(40511,1))
    assert not np.array_equal(white(40511,1),white(40511,2))

