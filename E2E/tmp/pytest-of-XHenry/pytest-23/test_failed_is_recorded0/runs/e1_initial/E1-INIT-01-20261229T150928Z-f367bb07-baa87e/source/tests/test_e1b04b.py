"""Offline only. Never contact a Worker from pytest."""
import pytest
from e2e.e1b04b.common import *
from e2e.e1b04b.optimizer import move, search

def test_projection_and_quantization():
    x = quant(inverse(np.full(7,.5)))
    for t in (LO, HI, x):
        assert legal(t)
        for sign in (-1,1):
            u,q,mask = move(t,sign*np.ones(7),.01)
            assert legal(q) and np.array_equal(u[2:],q[2:])
            assert np.allclose(q[:2]/STEP[:2],np.rint(q[:2]/STEP[:2]))
    assert move(LO,np.ones(7),.01)[2].all()

def test_backoff_and_rejection():
    x = quant(inverse(np.full(7,.5)))
    def loss(q):
        return (1.1 if np.linalg.norm(norm(q)-norm(x))>.006 else .999, -1.)
    g = np.eye(7)[2]
    y,trials = search(x,g,1.,2,loss)
    assert len(trials)==2 and trials[1]['alpha']==.005 and not np.array_equal(x,y)
    for reason,trial in [('no_decrease',lambda p:(1.-1e-14,-1.)),('unstable',lambda p:(.9,1.))]:
        y,trials = search(x,g,1.,2,trial)
        assert np.array_equal(y,x) and len(trials)==6 and trials[-1]['reason']==reason
    y,trials=search(LO,g,1.,2,loss)
    assert np.array_equal(y,LO) and trials[-1]['reason']=='unchanged'
    with pytest.raises(ValueError):search(x,g*np.nan,1.,2,loss)

def test_stream_split():
    assert len(set([CAL,GRAD,*PAST,*TEST]))==8
    assert all(np.array_equal(stream(k),a.tx(k)) for k in [CAL,GRAD,*PAST])
    assert all(len(stream(k))==18432 for k in TEST)


from e2e.e1b04b.bridge import validate_jobs,decide,fresh,valid_cli
from e2e.e1b04b.paths import validate_plan

def test_ledger_and_failures(tmp_path):
    assert decide(False,False,False,False)=='run'
    for flag in range(3):
        assert decide(False,*(n==flag for n in range(3)))=='collect'
    assert decide(True,True,True,True)=='verify'
    with pytest.raises(ValueError):fresh(tmp_path)
    fresh(tmp_path/'new')
    j=dict(experiment_id='TEST_ONLY',candidate_id='x',job_id='a'*32,parameter_hash='b'*64,deck_sha256='c'*64)
    rows=[dict(action='check',can_submit=True,environment=dict(backend='spectre')),
          dict(action='accepted',job_id=j['job_id']),dict(action='result',status='SUCCEEDED',points=1201,**j)]
    valid_cli(j,0,rows,'run')
    valid_cli(j,0,rows[-1:],'collect')
    for code,ev in [(0,rows[:-1]),(2,rows),(0,[rows[-1]]),(0,[dict(rows[-1],status='FAILED')])]:
        with pytest.raises(AssertionError):valid_cli(j,code,ev,'run')
    with pytest.raises(AssertionError):valid_cli(j,0,[dict(rows[-1],job_id='z')],'collect')

@pytest.mark.skipif(not os.environ.get('E1B04B_RUN'),reason='requires frozen offline run')
def test_frozen_run():
    r=ROOT/'runs/e1b04b'/os.environ['E1B04B_RUN']
    for path in ['manifest','trajectories','checkpoints']:verify_stage(r,path)
    jobs=validate_jobs(r)
    assert len(jobs)==30
    tr=r/'trajectories'
    states=csv(tr/'optimization_trajectory.csv')
    assert len(states)==states.candidate_uid.nunique()==126
    for i,g in states.groupby('slot'):
        assert g.iteration.tolist()==list(range(21)) and g.stable.all()
        assert g[['time','gain','bias']].drop_duplicates().shape[0]==1
        assert np.array_equal(g.accepted.values[1:],np.diff(g.train_mse)<0)
        assert np.all(np.diff(g.train_mse)<=0)
        for q in g.to_dict('records'):assert legal(sample(q)) and param_hash(sample(q))==q['parameter_hash']
    replay=csv(tr/'optimization_replay.csv')
    assert len(replay)==12 and replay.param_max.max()==0 and replay.loss_diff.max()<1e-11
    fd=csv(tr/'gradient_validation.csv')
    assert len(fd)==126 and fd.passed.all()
    assert csv(r/'checkpoints/model_replay.csv').mse_diff.abs().max()<1e-10
    met=csv(r/'checkpoints/trajectory_prediction_metrics.csv')
    assert len(met)==756 and set(met.seed)==set(TEST)
    assert met[met['mode']=='F'].groupby('slot')[['time','gain','bias']].nunique().eq(1).all().all()
    assert read(r/'manifest/experiment_manifest.json')['start']<read(r/'checkpoints/checkpoint_manifest.json')['created']
    assert not any(k in (SRC/'optimizer.py').read_text() for k in ('TEST','40511','signals(','waveforms('))
    for j in jobs:
        assert set(read(r/'checkpoints/parameters'/(j['candidate_id']+'.json')))==set(ORDER)
    bad=dict(jobs[0],parameter_hash='0'*64)
    with pytest.raises(AssertionError):validate_plan(dict(bad,action='plan'),r,dict(**jobs[0],**jobs[0]['parameters']))


def test_protocol_two_returns_ids():
    from e2e.e1b04b.bridge import check_ids
    jobs=[dict(job_id=v) for v in ['abc','def']]
    check_ids(['def','abc'],jobs)
    with pytest.raises(AssertionError):check_ids(['abc','abc'],jobs)
    with pytest.raises(AssertionError):check_ids(['abc'],jobs)

