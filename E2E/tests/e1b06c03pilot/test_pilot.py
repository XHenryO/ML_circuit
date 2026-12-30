import numpy as np
import pytest
from e2e.e1b06c03pilot.common import *

def test_pilot_config():
    assert P['checkpoints']==[0,1,5,10,20,50] and P['iterations']==50
    assert P['temperature']==.08 and P['method']=='C'
    assert P['test']==C['test'] and P['confirm']==C['confirm']
    assert len(set(P['samples']))==4
    assert len(set(P['test']+P['confirm']+[CAL,GRAD]))==8
    assert tuple(H['inherited_04b']['alpha'])==tuple(.01/2**i for i in range(6))

def test_history_rejection():
    from e2e.e1b04b.optimizer import search
    x=params(core().loc['05_003_00'])
    for step,n in [(1,1),(2,6)]:
        y,attempts=search(x,np.ones(7),1.,step,lambda q:(2.,-1.))
        assert len(attempts)==n and not any(i['accepted'] for i in attempts)
        np.testing.assert_array_equal(y,x)

def test_wrong_digest(tmp_path):
    p=tmp_path/'x'
    p.write_bytes(b'bad')
    with pytest.raises(ValueError):check(p,'0'*64)

