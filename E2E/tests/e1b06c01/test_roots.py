import numpy as np
from e2e.e1b06c01.hard import roots,select,detector
def test_roots():
    z=roots(np.arange(5),[1,0,-1,1,-1],np.ones(5))
    assert len(z)==3 and select(z,1)['risk']=='multiple'
    assert select(z,1)['tau']==1 and select(z,3)['tau']==3.5
    assert np.isnan(select([],1)['tau'])
    assert select(roots([0,1],[.001,-.001],[0,0]),.5)['risk']=='flat|sparse'
def test_hard():
    v=detector(np.array([-3.,-1.,1.,-1.]),np.array([3.,3.,-1.,1.]),np.array([-1.,-1.,1.,0.]))
    assert v==(.5,.5)

def test_no_edge_phase_drift():
    from e2e.e1b06c01.hard import Bank,grid
    b=Bank(next(iter(grid().values())),-1.)
    p,u,e=b.values(1.25,.2)
    assert p.shape==u.shape==e.shape==(8*4096,)
    for i in range(8):
        assert np.array_equal(p.reshape(8,-1)[i,1:],u.reshape(8,-1)[i,:-1])

