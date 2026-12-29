import pytest,os
from e2e.e1b06c01.common import *
def test_significance():
    from e2e.e1b06c01.compare import tag
    assert [tag(v,.1,.2) for v in [.1,.11,.4,-.4]]==['tie','uncertain','improved','worse']
def test_project():
    from e2e.e1b04b.optimizer import move
    for q in core().itertuples():
        for g in [np.ones(7),-np.ones(7)]:
            _,y,_=move(params(q),g,.01);assert legal(y)
def test_formal():
    from e2e.e1b06c01.recheck import verify_release
    if 'E1B06C01_REVIEW' not in os.environ:pytest.skip('requires explicit released data')
    v=Path(os.environ['E1B06C01_REVIEW'])
    assert verify_release(v)['forward']==480

