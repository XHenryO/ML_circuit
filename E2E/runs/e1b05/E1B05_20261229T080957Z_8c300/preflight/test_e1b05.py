import pytest
from e2e.e1b05.common import *
from e2e.e1b05.receiver import choose, verify_ls, derivative, evaluate

def test_origin():
    x=sample(csv(CV/'initial_candidates.csv').iloc[0])
    raw=a.trace(x,CAL)
    rec=choose(raw)
    assert rec['gain']<0 and rec['bias']==0 and rec['d']==8*rec['integer']+8*rec['phase']
    verify_ls(raw,rec)
    with pytest.raises(Exception):choose(np.zeros_like(raw))
    with pytest.raises(Exception):choose(raw,GRAD)
    g,diag=derivative(x,evaluate(x))
    assert np.isfinite(g).all() and diag['gain_path_norm']>0

def test_scope():
    assert len(MATRIX)==46 and len(set(MATRIX))==46
    assert set(MATRIX)=={j['candidate_uid'] for j in load_jobs(CR)}
    assert len({CAL,GRAD,*TEST,*CONFIRM,*H['fresh']})==11

@pytest.mark.skipif(not os.getenv('E1B05_RUN'),reason='requires sealed matrix')
def test_frozen():
    from e2e.e1b05.bridge import validate
    r=ROOT/'runs/e1b05'/os.environ['E1B05_RUN']
    assert 0<len(validate(r))<=40
    z=csv(r/'trajectories/optimization_trajectory.csv')
    assert len(z)==306 and (z.bias==0).all() and z.stable.all()
    assert (z.groupby('slot').train_mse.diff().dropna()<=0).all()
    assert csv(r/'trajectories/gradient_validation.csv').passed.all()
    assert len(csv(r/'trajectories/trial_recheck.csv'))==z.attempts.sum()
    assert not set(map(str,H['fresh']))&set(read(r/'manifest/experiment_manifest.json')['streams'])
