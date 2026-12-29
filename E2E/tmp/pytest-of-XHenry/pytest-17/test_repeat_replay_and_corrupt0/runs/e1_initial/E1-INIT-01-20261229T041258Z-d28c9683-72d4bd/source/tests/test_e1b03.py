import numpy as np
import pytest
from e2e.e1b03.common import *
from e2e.e1b03.v2 import params,api,coefficients

@pytest.mark.parametrize("t",K['expected'])
def test_api(t):
    import torch
    d=designs().query("topology==@t")
    x=torch.tensor(d[model(t)['order']].values[:3],requires_grad=True)
    obj=api(t)(x,[1e5,28e9])
    n,v,tau=coefficients(t,x)
    assert n.shape[1]+1==v.shape[1] and (tau>0).all()
    torch.testing.assert_close(v,obj['denominator_coefficients'],atol=0,rtol=1e-13)
    assert torch.autograd.grad(n.sum()+v.sum(),x)[0].isfinite().all()

def test_source():
    assert locked_inputs(B,K['baseline'])[0].numeric_op_pass.sum()==1472
    with pytest.raises(KeyError):model('V3')


def test_independent_p3_phase():
    from e2e.e1b03.grad import raw_sample
    from e2e.physical.reference import symbols,grid,response_grid,synth
    f=np.geomspace(1e5,1e11,1201)
    h=-2/(1+2j*np.pi*f*1e-11)
    u,U=symbols(42,1)
    grid0,w=grid(len(u),40)
    y=synth(response_grid(f,h,grid0)*w,len(u),64,U)
    for d in (0,57,129,576):
        np.testing.assert_allclose(raw_sample(h,f,40,d),y[5120+d:16464*64+d:64],atol=1e-11,rtol=0)

def test_fractional_ties():
    import itertools
    from e2e.e1b03.recompute import slots,expect
    from e2e.physical.study import select_stat
    from e2e.e1b03.rank import score
    x=np.array([0.,1,1,1,2])
    y=np.array([6.,2,1,1,4])
    for k in (2,3,4):
        exact=np.mean([min([6]+list(a)) for a in itertools.combinations(y[1:4],k-1)])
        for j in [np.arange(5),np.arange(4,-1,-1)]:
            q=select_stat(x[j],y[j],k)
            assert q['regret']==pytest.approx(exact-y.min())
            assert expect(x[j],y[j],k)==pytest.approx(exact)
            assert q['recall']==pytest.approx(slots(x,k)@slots(y,k)/k)
    assert score(np.ones(5),y)['pair_accuracy']==.5

@pytest.mark.parametrize('t',K['expected'])
def test_periodic_objectives(t):
    from e2e.e1b03.grad import forward,T,sequence
    T.set_num_threads(1)
    x=designs().query('topology==@t and numeric_op_pass')[model(t)['order']].values[0]
    q=T.tensor(np.log(x)[None],requires_grad=True)
    n,b,_=coefficients(t,T.tensor(x[None]))
    ss=system(tf(n[0].numpy(),b[0].numpy()),20)
    u=sequence(42,1)
    y=periodic(ss,u,64)
    loss,v,_=forward(t,20,q,99,-1.5,.1,True)
    np.testing.assert_allclose(v.detach().numpy()[0],y[5120+99:16464*64+99:64],atol=1e-9)
    assert loss[0,0].item()==pytest.approx((y[5120:16464*64]**2).mean(),abs=1e-8)
    for val in loss[0]:
        grad=T.autograd.grad(val,q,retain_graph=True)[0]
        assert T.isfinite(grad).all() and grad.norm()>0

