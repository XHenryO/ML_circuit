import pytest
from e2e.e1b06c03pilot.common import *
from e2e.e1b06c03pilot.analysis import paired
from e2e.e1b04b.optimizer import move

@pytest.fixture(scope='module')
def active():
    key=os.environ.get('PILOT_RUN')
    if not key:pytest.skip('requires a specific pilot run')
    r=RUNS/key
    for k in ['prepare','train','ends','middle','analysis']:locked(r,k)
    return r

def test_arrays(active):
    s=shared()
    s.verify(read(active/'prepare/inputs.json')['shared_sha256'])
    for z in get(CV,'streams').itertuples():
        if z.seed not in [CAL,GRAD,*P['test'],*P['confirm']]:continue
        bits,x,w=s.stream(z.seed)
        assert digest(x)==z.symbols and digest(w[z.rep])==z.white
        assert not w.flags.writeable and not x.flags.writeable
    np.testing.assert_array_equal(np.load(SHARED/'frequency.npy'),FREQ)

def test_every_update(active):
    g=get(active/'train','gradient_history').set_index(['slot','iteration'])
    t=get(active/'train','trajectory').set_index(['slot','iteration'])
    attempts=get(active/'train','attempts')
    for q in attempts.itertuples():
        u=t.loc[q.slot,q.iteration-1];grad=g.loc[q.slot,q.iteration]
        d=np.array([grad['gradient_'+k] for k in ORDER])
        _,y,_=move(params(u),d,q.alpha)
        np.testing.assert_array_equal(y,params(q))
        assert u.parameter_hash==q.at_hash and param_hash(y)==q.candidate
        assert np.isclose(q.previous_loss,u.loss,rtol=0,atol=1e-12)

def test_full_frames(active):
    for stage in ['ends','middle']:
        metrics=get(active/stage,'receiver_metrics')
        for z in metrics.itertuples():
            g=get(active/stage/'trials',f'{z.route}_{z.slot:03}_{z.iteration:02}')
            g=g[g.cohort==z.cohort]
            assert set(g.seed)==set(P[z.cohort]) and len(g)==192
            assert g.groupby(['seed','rep']).initial.apply(lambda x:list(x)==conf['phases']).all()
            assert abs(g.mse.mean()-z.mse)<1e-12 and z.success==g.lock.sum()
            assert g.bit_errors.sum()==z.bit_errors and g.total_bits.sum()==z.total_bits

def test_recovery_clock(active):
    z=get(active/'analysis','eye_data')
    np.testing.assert_allclose(z['sample'],z.v32,rtol=0,atol=1e-7)
    assert len(z)==8192
    assert get(active/'middle','receiver_regression').max_error.max()<=P['metrics_atol']

