import numpy as np
import pytest
import torch
from scipy import signal
from e2e.signals import pam,sequence,EXAMPLES,generate
from e2e.receiver import decode,errors,calibrate,predict
from e2e.equalizers import windows,geometry,fit,least_squares
from e2e.channel import lowpass,filter_fir,simple
from e2e.store import ROOT,read
from e2e.checks import basics,transient,gaussian,convergence

C = read(ROOT/'configs/e1_initial/smoke.json')
torch.set_num_threads(2)


@pytest.mark.parametrize('name',EXAMPLES)
def test_prbs(name):
    expected = list(map(int,EXAMPLES[name]))
    assert np.array_equal((pam(sequence(name,len(expected)))+3)/2,expected)
    assert np.array_equal(sequence(name,40,4092),sequence(name,4132)[4092:])
    if name=='prbs13q':
        q = sequence(name,8191*2)
        assert np.array_equal(q[:8191],q[8191:])
        assert np.array_equal(q.ravel()[:8191],q.ravel()[8191:16382])
        assert len(np.unique(q[:8191],axis=0))==4


def test_gray_boundaries():
    bits = np.array([[0,0],[0,1],[1,1],[1,0]],np.uint8)
    assert np.array_equal(pam(bits),[-3,-1,1,3])
    assert np.array_equal(decode(np.array([-2.,0.,2.])),bits[1:])
    assert errors(bits,-pam(bits)).tolist()==[1,1,1,1]
    assert np.mean(pam(bits)**2)==5


def test_channel():
    x = np.r_[1.,np.zeros(201)]
    assert np.array_equal(simple(1,10,-3).apply(x),np.r_[np.zeros(10),-3.,np.zeros(191)])
    a = lowpass(448e9,20e9)
    assert np.allclose(a.apply(x),a.apply(x,17))
    with pytest.raises(ValueError):
        a.response([300e9])


def test_checks(tmp_path):
    checks = []
    basics(C,checks)
    for f in (transient,gaussian,convergence):
        f(C,checks,tmp_path)
    assert not [r for r in checks if r['status']=='FAIL']
    assert any(r['status']=='INCONCLUSIVE' for r in checks if r['test']=='T3')


def test_learning_and_label_independence():
    waves,r = generate(C,20,20,42,'iid')
    records = r['partitions'].values()
    assert len({v[k] for v in records for k in ('bits_seed','noise_seed')})==6
    train,val,test = (waves[k] for k in ['train','val','test'])
    m,d,i = geometry(C)
    x = windows(train,d,m)
    v = windows(val,d,m)
    ls,stats = least_squares(x,train.target)
    assert np.allclose(x@ls,filter_fir(train.rx,ls)[train.idx+d],atol=1e-12)
    def learn():
        w,_,_,history = fit(x,train.target,v,val.target,i,C)
        cal = calibrate(val,filter_fir(val.rx,w),C['sps'],9)
        assert abs(history[-1]['train_mse']-stats['train_mse'])<.01*stats['train_mse']
        return w,cal,predict(filter_fir(test.rx,w),test.idx,cal)
    w,cal,pred = learn()
    test.target[:] *= -1
    test.bits[:] ^= 1
    w2,cal2,pred2 = learn()
    assert cal==cal2 and np.array_equal(w,w2) and np.array_equal(pred,pred2)
