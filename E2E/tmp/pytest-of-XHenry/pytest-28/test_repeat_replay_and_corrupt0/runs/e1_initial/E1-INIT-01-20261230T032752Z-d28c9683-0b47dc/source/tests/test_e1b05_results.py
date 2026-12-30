import pytest
from e2e.e1b05.common import *
import pandas as pd

@pytest.fixture(scope='module')
def run():
    if not os.getenv('CHECK_05_OUTPUT'):pytest.skip('requires validated exports')
    return ROOT/'runs/e1b05'/os.environ['E1B05_RUN']

def test_ledger(run):
    ledger=read(run/'returns/ledger.json')
    assert ledger['max_simulations']==ledger['completed_count']==ledger['submitted_count']==ledger['started_count']==40
    assert ledger['failed_count']==ledger['unresolved_count']==0
    q=csv(run/'evaluation/spectre_job_manifest.csv')
    assert len(q)==92 and q.job_id.nunique()==86
    assert (q.status=='SUCCEEDED').all() and (q.points==1201).all()
    assert set(q[q.new_simulation].job_id)==set(read(run/'returns/jobs.json'))
    controls=[read(p)['conditions'] for p in (run/'evaluation/spectre_receipts').rglob('*.json')]
    assert len(controls)==92 and all(c==controls[0] for c in controls)
    for k,h in read(run/'returns/evidence.json').items():check(run/k,h)

def test_history(run):
    e=run/'evaluation'
    t=csv(e/'communication_metrics.csv')
    assert len(t)==3588 and set(t.cohort)==set(COHORTS)
    old=csv(CV/'communication_metrics.csv')
    keys=['candidate_uid','path','cohort','mode']
    common=t[(t.design=='04C')&t['mode'].isin(['F','R','F_AC0'])&(t.cohort!='fresh')]
    np.testing.assert_allclose(old.set_index(keys)[a.NAMES].sort_index(),common.set_index(keys)[a.NAMES].sort_index(),atol=1e-11,rtol=0)
    base=t[t.iteration==0]
    np.testing.assert_array_equal(base[base.design=='04C'].set_index(keys)[a.NAMES].sort_index(),
                                  base[base.design=='05'].set_index(keys)[a.NAMES].sort_index())
    setting=csv(e/'receiver_settings.csv')
    zero=setting[setting['mode'].str.startswith('C_')]
    assert (zero.bias==0).all() and (zero.gain<0).all()
    m=read(e/'experiment_manifest.json')
    assert m['fresh_generated']>read(run/'checkpoints/checkpoint_manifest.json')['created']

def test_cross(run):
    d=run/'analysis'
    t=csv(d/'paired_04c_05_comparison.csv')
    assert len(t)==46*3*4
    g=csv(d/'calibration_gain_decomposition.csv')
    np.testing.assert_allclose(g.total,g.receiver+g.strategy,rtol=0,atol=1e-13)
    for row in g.itertuples():
        assert row.candidate_uid in MATRIX
    z=csv(d/'receiver_transfer.csv')
    np.testing.assert_allclose(z.same_rx_error+z.transfer_cost,z.e,rtol=0,atol=1e-12)
    assert (csv(d/'accuracy_summary.csv').n==6).all()
    loo=csv(d/'leave_one_out.csv')
    assert (loo.remaining==loo.n-1).all()

