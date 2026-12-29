"""Immutable export regression for the completed batch. Never contacts the worker."""
from e2e.e1b04c.common import *
from e2e.e1b04c.convergence import stop
import pytest

@pytest.fixture(scope='module')
def r():
    if not os.getenv('CHECK_C_OUTPUT'):pytest.skip('requires real data already returned')
    p=ROOT/'runs/e1b04c'/os.environ['E1B04C_RUN']
    for k in STAGES[:8]:verify_stage(p,k)
    return p

def test_events(r):
    d=r/'returns'
    for k,h in read(d/'evidence.json').items():check(r/k,h)
    assert len(read(d/'jobs.json'))==len(set(read(d/'jobs.json')))==16
    a=read(d/'ledger.json')
    assert a['completed_count']==a['started_count']==a['submitted_count']==16 and not a['unresolved_count']
    s=csv(r/'evaluation/spectre_status.csv')
    assert len(s)==46 and s.accepted.eq(1).all() and s.job_id.nunique()==46
    assert s.new_simulation.sum()==16 and s.status.eq('SUCCEEDED').all()
    assert len(list((r/'spectre/logs').glob('*.jsonl')))==16

def test_links(r):
    d=r/'evaluation'
    rows=csv(d/'per_seed_metrics.csv')
    assert len(rows)==828
    assert rows.groupby(['candidate_uid','mode','cohort']).size().eq(3).all()
    assert set(rows[rows.cohort=='confirm'].seed)==set(CONFIRM)
    assert set(rows[rows.cohort=='test'].seed)==set(TEST)
    assert set(rows[rows.source=='new_04C'].candidate_uid)==set(NEW)
    assert len(csv(d/'trajectory_prediction_metrics.csv'))==306*18
    settings=csv(d/'receiver_settings.csv')
    for mode in ['F','F_AC0']:
        sel=settings[settings['mode']==mode]
        assert sel.groupby('slot')[['time','gain','bias']].nunique().eq(1).all().all()
        origin='P3' if mode=='F_AC0' else 'P1'
        at0=settings.query("iteration==0 and mode=='R' and path==@origin").set_index('slot')
        for i,g in sel.groupby('slot'):
            assert g.iloc[0][['time','gain','bias']].tolist()==at0.loc[i,['time','gain','bias']].tolist()
    tr=csv(r/'trajectories/optimization_trajectory.csv')
    obs=csv(d/'per_seed_metrics.csv').query("source=='historical_04B' and cohort=='test' and mode!='F_AC0'")
    before=csv(V/'per_seed_metrics.csv')
    ix=['candidate_uid','mode','seed']
    pd.testing.assert_frame_equal(obs.set_index(ix)[a.NAMES].sort_index(),before.set_index(ix)[a.NAMES].sort_index(),check_exact=True)

def test_groups_and_missing(r):
    d=r/'analysis'
    s=csv(d/'summary_regular_difficult_full.csv')
    full=s.query("scope=='intact' and group=='Full'")
    assert len(full)==42 and full.anchors.eq(6).all() and set(full.iteration)==set(SHARED)
    assert s.query("scope=='intact' and iteration==40").anchors.eq(3).all()
    assert s.query("empty==True").mean_mse.isna().all()
    early=csv(d/'early_stopping_analysis.csv')
    assert early.loc[~early.verified,'P3'].isna().all()
    assert early.loc[~early.verified,'delta_final'].isna().all()
    t=csv(d/'iteration_improvement.csv')
    for x in full.itertuples():
        g=t[(t.cohort==x.cohort)&(t['mode']==x.mode)&(t.iteration==x.iteration)]
        assert abs(g.P3.mean()-x.mean_mse)<1e-12 and abs(g.P3_pct0.mean()-x.mean_pct)<1e-10
    for slot,g in csv(r/'trajectories/optimization_trajectory.csv').groupby('slot'):
        for method in 'EF':
            k,hit=stop(g,method,.005)
            assert stop(g.iloc[:k+1],method,.005)==(k,hit)

