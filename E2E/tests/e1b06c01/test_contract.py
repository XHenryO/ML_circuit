import numpy as np
from e2e.e1b06c01.common import *
def test_counts():
    assert len(keys('steps'))==23 and len(keys('focus'))==9
    assert len(set(sum((C[u] for u in ['dev','test','confirm']),[])))==8
    assert C['sps']==8 and conf['short']==[8192,16384]
def test_space():
    assert list(H['model']['order'])==list(ORDER)
    for q in core().itertuples():
        x=params(q);assert legal(x) and param_hash(x)==q.parameter_hash
        np.testing.assert_allclose(inverse(norm(x)),x,atol=0,rtol=2e-14)
def test_wrap():
    assert abs(diffphase(.998)+.002)<1e-12
def test_gate():
    assert C['abs']==1e-6 and C['min_cos']==.999

