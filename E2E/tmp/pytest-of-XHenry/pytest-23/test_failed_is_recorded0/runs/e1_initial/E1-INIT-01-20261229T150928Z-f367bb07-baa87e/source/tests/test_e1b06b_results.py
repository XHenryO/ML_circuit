import pytest,os
from e2e.e1b06b.common import *
from e2e.e1b06b.metrics import synchronize
from e2e.e1b06b.cdr import track,ideal
from e2e.e1b06b.signals import symbols
@pytest.fixture(scope='module')
def r():
    if 'E1B06B_RUN' not in os.environ:pytest.skip('requires formal B6 run')
    return ROOT/'runs/e1b06b'/os.environ['E1B06B_RUN']
def test_grid(r):
    assert len(index(r))==64 and index(r).job_id.nunique()==60
    a=get(r/'phase','phase_calibration').pivot(index='case',columns='receiver',values='gain')
    assert (a.R0==a['R1-G']).all()
    assert get(r/'phase','interpolation_validation').rms_rel.max()<1e-4
def test_pairing(r):
    t=get(r/'analysis','communication_metrics')
    assert (t.mse>0).all() and (t.total_bits>0).all()
    assert (abs(t.ber*t.total_bits-t.bit_errors)<1e-5).all()
    a=t.query("iteration==0").sort_values(['slot','receiver','cohort','snr'])
    np.testing.assert_array_equal(a[a.design=='04C'].mse,a[a.design=='05'].mse)
    assert t.query("receiver=='R2' and cohort=='test' and snr=='20'").attempts.eq(192).all()
def test_slip_not_wrap():
    x=symbols(61002,26624)
    t=track(ideal(x),24576+48,.3,100,.03125,.000012)
    a=synchronize(t,x,8192,16384,1/1.0001,.5)[0]
    assert a[6]==0 and a[10]>=2
    t[750:,16]+=1.
    a=synchronize(t,x,8192,16384,1/1.0001,.5)[0]
    assert a[6]==a[7]==1 and a[2]==0
    t[750:,16]-=2.
    a=synchronize(t,x,8192,16384,1/1.0001,.5)[0]
    assert a[6]==a[8]==1 and a[2]==0
def test_sizes(r):
    t=get(r/'analysis','scale').query("receiver=='R2'")
    assert t.runs.sum()==106752 and (t.runs-t.accepted).sum()==len(get(r/'analysis','failure_cases'))

