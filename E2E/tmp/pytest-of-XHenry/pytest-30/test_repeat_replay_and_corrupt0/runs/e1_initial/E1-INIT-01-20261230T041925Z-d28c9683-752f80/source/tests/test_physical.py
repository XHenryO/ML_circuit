import numpy as np
import pytest
from e2e.physical.base import *
from e2e.cascade.physics import PathModel,polynomials,stack
from scipy import signal

@pytest.mark.parametrize("order",[1,3,5,6,9])
def test_state(order):
    ss=signal.tf2ss([1],np.poly(-np.arange(1,order+1)))
    x=np.random.default_rng(7).standard_normal(123)
    u=zoh(ss,8)
    ref=signal.dlsim((u[0],u[1][:,None],u[2][None],np.array([[u[3]]]),1/8),x)[1].ravel()
    y,end=run(u,x)
    a,c=run(u,x[:15])
    b,k=run(u,x[15:],c)
    np.testing.assert_allclose(y,ref,atol=1e-11)
    np.testing.assert_array_equal(y,np.r_[a,b])
    np.testing.assert_array_equal(k,end)

@pytest.mark.parametrize("eq",[[],[10,30,55],"R"])
def test_old(eq):
    ch,h=polynomials(20,eq)
    x=np.tile([-3.,3.,-1.,1.],20)
    u=stack(ch,h)
    old=PathModel(20,eq,8,'M3').apply(np.repeat(x,8))
    y,_=run(zoh(u,8),np.repeat(x,8))
    np.testing.assert_allclose(y,old,atol=1e-10)
    if eq:
        v=joint(*[signal.tf2ss(*w) for w in (ch,h)])
        np.testing.assert_allclose(run(zoh(v,8),np.repeat(x,8))[0],old,atol=1e-10)

def test_period():
    u=stack(*polynomials(20,[10,30,55]))
    x=sequence(42,0)
    y=periodic(u,x,8)
    z=periodic(u,x,32)
    np.testing.assert_allclose(y,z[::4],atol=1e-10)
    np.testing.assert_allclose(y,run(zoh(u,8),np.tile(np.repeat(x,8),2))[0][len(y):],atol=1e-10)

def test_pin():
    with pytest.raises(ValueError):
        adapter('SD-CTLE','V2',np.ones(6),[1e6])


def test_frequency_and_receive():
    from e2e.physical.reference import diagnostics
    f=np.geomspace(1e5,1e11,1201)
    pair=polynomials(20,[10,30,55])[1]
    d=diagnostics(f,ac(pair,f),pair,20,42)
    for k in ('grid','center','direct_sum','periodic','cal_check','rx_check'):
        assert d[k]<1e-8
    assert d['cubic']<d['linear']


def test_ties():
    from e2e.physical.study import select_stat
    x=np.array([2.,2.,2.,2.])
    y=np.arange(4.)
    q=select_stat(x,y,2)
    assert q['recall']==.5
    assert q['regret']==pytest.approx(2/3)

def test_fast_receiver():
    from e2e.physical.rx import measures,NAMES
    from e2e.cascade.receive import Receiver
    z=sequence(44,1)
    t=z[80:16464]
    s=8
    p=np.exp(-np.arange(len(z)*s)/4.)
    y=np.repeat(z,s)+np.random.default_rng(12).normal(size=len(z)*s)*.07
    for sign in [1.,-1.]:
        cal=(4,sign,.001)
        a=Receiver(y*sign,t,80,s,p,dict(min_level=100,q=.01,thresholds=[-2,0,2],isi_radius=24,isi_extended=48)).measure(cal)[0]
        b=measures(y*sign,t,p,s,(cal,))[0][0]
        for k in ['eh','ew','left1','right3','ber','mse','raw_eh','ser']:
            assert abs(a[k]-b[NAMES.index(k)])<1e-10

