"""No test submits, collects or probes Spectre."""
import pytest
from e2e.e1b04c.common import *
from e2e.e1b04b.optimizer import gradient,search,score
from e2e.e1b04b.bridge import check_ids,decide,fresh,valid_cli
from e2e.e1b04c.convergence import stop
from e2e.e1b04c.paths import calibration

@pytest.fixture(scope='module')
def run():
    if 'E1B04C_RUN' not in os.environ:pytest.skip('requires sealed offline run')
    return ROOT/'runs/e1b04c'/os.environ['E1B04C_RUN']

def test_parent(run):
    parent_inputs()
    for s in STAGES[:4]:verify_stage(run,s)
    assert csv(run/'manifest/initial_candidates.csv').sample_id.tolist()==B['anchors']
    assert csv(run/'replay/continuation_check.csv').parameter_max.max()==0

def test_steps(run):
    t=csv(run/'trajectories/optimization_trajectory.csv')
    assert len(t)==t.candidate_uid.nunique()==306
    for i,g in t.groupby('slot'):
        assert g.iteration.tolist()==list(range(51)) and g.stable.all()
        assert g[['time','gain','bias']].drop_duplicates().shape[0]==1
        assert np.array_equal(g.accepted.to_numpy()[1:],np.diff(g.train_mse)<0)
        for q in g.to_dict('records'):assert legal(sample(q)) and param_hash(sample(q))==q['parameter_hash']
        h=g.iloc[20]
        fit=(int(h.time*8),h.gain,h.bias)
        u=sample(h)
        x,z=search(u,gradient(u,fit)[0],h.train_mse,21,lambda p:score(p,fit))
        assert z[0]['alpha']==.01 and param_hash(x)==g.iloc[21].parameter_hash
    fd=csv(run/'trajectories/gradient_validation.csv')
    assert len(fd)==252 and fd.query('step<=1e-5 or iteration==0').passed.all()
    assert fd.query('iteration==20').richardson_abs.max()<1e-8
    for key in ('CONFIRM','TEST','F_AC0','P3','40611','40511'):
        assert key not in (SRC/'optimizer.py').read_text('utf8')

def test_grid(run):
    from e2e.e1b04c.bridge import validate
    jobs=validate(run)
    assert [q['candidate_uid'] for q in jobs]==[cid(i,t) for t,idx in [(15,[5]),(30,range(1,7)),(40,[1,2,5]),(50,range(1,7))] for i in idx]
    assert len(load_jobs(run))==len({q['job_id'] for q in load_jobs(run)})==46
    assert all(j['experiment_id']==run.name!=PARENT for j in jobs)
    assert all(j['experiment_id']==PARENT for j in load_jobs(run) if j not in jobs)
    x=csv(V/'optimization_trajectory.csv').set_index('candidate_uid').loc['A005_S015']
    assert jobs[0]['parameters']==vec(sample(x))

def test_modes(run):
    t=csv(run/'replay/receiver_history.csv')
    w=t.query("slot==5 and iteration==20").set_index('mode')
    np.testing.assert_allclose(w.loc[MODES].mse,[.415499,.286037,.287185],atol=1e-6)
    assert list(w.loc[MODES].time)==[1.625,1.5,1.5]
    assert len(set([CAL,GRAD,*TEST,*CONFIRM,*PAST]))==11
    with pytest.raises(ValueError):calibration(None,TEST[0])

def test_no_future():
    df=pd.DataFrame(dict(train_mse=np.ones(51),g_norm=[1.]+[.05]*50,backtracks=np.ones(51)))
    for method in ['E','F']:
        it,hit=stop(df,method,.005)
        assert hit and it==12
        df.loc[13:,'train_mse']=np.arange(38)+2.
        assert stop(df,method,.005)==(12,True)
    df['backtracks']=0
    assert not stop(df,'F',.005)[1]

def test_gates(tmp_path):
    with pytest.raises(AssertionError):check_ids(['a','a'],[{'job_id':'a'},{'job_id':'b'}])
    assert decide(False,True,True,False)=='collect'
    assert decide(False,False,True,False)=='collect'
    assert decide(True,True,True,True)=='verify'
    for rc,records in [(1,[{'error':'TIMEOUT_CHECK_ORIGINAL'}]),(0,[]),(0,[{'action':'result','status':'FAILED'}])]:
        with pytest.raises(AssertionError):valid_cli({},rc,records,'collect')
    with stage(tmp_path,'sample') as p:(p/'audit').write_text('abc')
    with pytest.raises(ValueError):
        with stage(tmp_path,'sample'):pass
    (tmp_path/'sample/audit').write_text('def')
    with pytest.raises(ValueError):verify_stage(tmp_path,'sample')

