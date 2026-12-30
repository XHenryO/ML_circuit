import os,pytest
from e2e.e1b06a.common import *

@pytest.fixture(scope='module')
def r():
    if not os.environ.get('E1B06A_RUN'):pytest.skip('requires offline noise dataset')
    return ROOT/'runs/e1b06a'/os.environ['E1B06A_RUN']

def test_identity(r):
    t=get(r/'manifest','circuit_index')
    assert len(t)==92 and t.job_id.nunique()==86
    assert set(t.candidate_uid)==set(MATRIX)
    for home,d in [(HR,HV),(CR,CV)]:verify(d)
    assert get(r/'baseline','noise_validation').passed.all()
    assert not get(r/'manifest','input_audit').query("required and status!='OK'").shape[0]
    assert get(r/'baseline','noise_seeds').white_hash.nunique()==288

def test_pairing(r):
    a=get(r/'analysis','communication_metrics')
    assert len(a)==11592 and not a.duplicated(KEY+['cohort']).any()
    assert (a.gain<0).all() and (a.bias==0).all()
    assert a[a.rx=='RX0'].groupby(IP).gain.nunique().max()==1
    zero=a[a.iteration==0].copy()
    keys=['slot','path','cohort','snr','rx']
    def part(k):return zero[zero.design==k].set_index(keys).sort_index()
    for key in ['mc_mse','mc_ber','expected','ber_theory','noisy_eh','noisy_ew','time','gain','input_ms','output_ms']:
        np.testing.assert_array_equal(part('04C')[key],part('05')[key])
    assert len(get(r/'analytic','clean_regression'))==7164
    assert max(abs(a.expected-a.clean_mse-a.noise_mse))<1e-12
    assert a[(a.snr!='clean')&(a.path=='P3')&(a.iteration==50)].total_bits.min()==3145728

def test_rx_and_accuracy(r):
    a=get(r/'analytic','receiver_calibration')
    i=IP+['snr']
    diff=a[a.rx=='RX1'].set_index(i).cal_mse-a[a.rx=='RX0'].set_index(i).cal_mse
    assert diff.max()<1e-12
    assert max(abs(get(r/'analysis','crossing_snr').gap_at))<1e-8
    assert get(r/'analysis','analytical_vs_monte_carlo').mse_rel.abs().max()<N['mse_rel_gate']
    assert (get(r/'analysis','leave_one_out').remaining==get(r/'analysis','leave_one_out').n-1).all()

