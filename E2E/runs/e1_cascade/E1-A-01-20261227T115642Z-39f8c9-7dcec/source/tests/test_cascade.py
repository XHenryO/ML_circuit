import numpy as np
import pytest
from scipy import signal
from e2e.store import ROOT,read,sha
from e2e.cascade.inputs import data
from e2e.cascade.physics import (PathModel,discretize,propagate,analytic,exact_pulse,relative,
                                 polynomials,ac,RS,linear_fft)
from e2e.cascade.receive import timing,estimate_delay

C = read(ROOT/'configs/e1_cascade/smoke.json')


@pytest.mark.parametrize('eq',['R',[],[10,30,55],[10,30,30]])
def test_joint(eq):
    x = np.r_[np.ones(12),np.arange(7.),np.zeros(70)]
    s = 8
    ref = analytic(x,exact_pulse(20,eq,s,64),s)
    for method in ['M3','M4']:
        model = PathModel(20,eq,s,method)
        y = model.apply(np.repeat(x,s))
        assert relative(y,ref)<1e-10
        assert abs(y[0])<1e-12
        assert not model.apply(np.zeros(300)).any()


def test_passthrough_delay_and_no_wrap():
    x = np.arange(129,dtype=float)
    assert np.allclose(linear_fft(x,[0.,0.,1.]),np.r_[0.,0.,x[:-2]])
    last = np.zeros(300)
    last[-1] = 1.
    assert max(abs(linear_fft(last,[0.,0.,1.])))<1e-12
    for linear in [False,True]:
        identity = discretize(signal.tf2ss([1.],[1.]),8,linear)
        assert np.array_equal(propagate(x,identity,17),x)


def test_foh_direct_and_block():
    ss = signal.tf2ss(*polynomials(20,'R')[1])
    sys = discretize(ss,8,True)
    x = np.cos(np.arange(200)*.27)
    y = propagate(x,sys,19)
    assert y[0]==4.
    assert np.allclose(y,propagate(x,sys),atol=1e-12)
    _,ref,_ = signal.lsim(ss,U=x,T=np.arange(len(x))/8,interp=True)
    assert np.max(abs(y-ref))<1e-11
    assert abs(propagate(np.ones(400),sys)[-1]-1)<1e-12


def test_inputs(tmp_path):
    x,r = data(C,42,'cal',tmp_path)
    v,b = data(C,42,'test',tmp_path)
    assert np.array_equal(x,data(C,42,'cal',tmp_path)[0])
    assert r['symbol_sha']!=b['symbol_sha'] and not np.array_equal(x,v[:len(x)])
    with pytest.raises(ValueError):
        data(C,42,'cal',tmp_path,b['dataset_id'])
    p = tmp_path/'data/e1_cascade'/r['dataset_id']/'manifest.json'
    p.write_text('{}')
    with pytest.raises(ValueError):
        data(C,42,'cal',tmp_path)


def test_delay():
    s=8
    fine = 64
    g,n = 80,128
    x=np.random.default_rng(17).normal(size=n+2*g)
    truth=analytic(x,exact_pulse(20,[],fine,64),fine)
    y=np.r_[0.,truth[::8][:-1]]
    assert abs(estimate_delay(y,truth,s,fine,g,n,C['rx'])-1/s)<1e-6
    t=x[g:-g]
    z=np.repeat(x,s)
    assert timing(z,t,g,s,C['rx'])[0]==0


@pytest.mark.parametrize('eq',['R',[],[10,30,55]])
def test_dc_and_frequency(eq):
    for kind in ('M1','M2','M3','M4'):
        path = PathModel(20,eq,8,kind)
        hz = np.array([0., 20e9, 28e9, 40e9])
        h = path.frequency(hz)
        assert abs(h[0]-1)<1e-10
        impulse = path.apply(np.r_[1.,np.zeros(1023)])
        assert np.max(abs(signal.freqz(impulse,worN=hz,fs=8*RS)[1]-h))<1e-10
