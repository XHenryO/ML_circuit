"""All bridge tests use local fixtures only."""
from e2e.e1b06c02a import bridge as b,statistics as st,spectra as spec
from e2e.e1b06c02a.common import *
import pytest
from types import SimpleNamespace

def test_no_implicit_submit(monkeypatch):
    def forbid(*a,**kw):pytest.fail('unexpected process')
    monkeypatch.setattr(subprocess,'run',forbid)
    for sub in ['run','collect','submit','close']:
        with pytest.raises(ValueError):b.offline([sub,'--execute'])
    with pytest.raises(ValueError):b.simulate(None,False)

def test_budget_foreign_and_pending(tmp_path):
    j={'job_id':'old','candidate_uid':'fixture','base':False}
    sm=SimpleNamespace()
    exp=dict(topology=T,experiment_id=tmp_path.name,max_simulations=16,submitted_count=0,
             started_count=0,unresolved_count=0,run_id='local')
    c=SimpleNamespace(get_experiment=lambda k:exp,list_jobs=lambda k:[],journal=tmp_path)
    write(tmp_path/'old.json',{})
    with pytest.raises(ValueError,match='intent exists'):b.dispatch(c,sm,tmp_path,j,{'old'})
    exp['max_simulations']=17
    with pytest.raises(ValueError):b.ledger(c,sm,tmp_path,{'old'})
    exp.update(max_simulations=16,submitted_count=1)
    c.list_jobs=lambda k:['other']
    with pytest.raises(ValueError):b.ledger(c,sm,tmp_path,{'old'})
    c.list_jobs=lambda k:['old']
    exp['unresolved_count']=1
    with pytest.raises(ValueError):b.ledger(c,sm,tmp_path,{'old'})

def test_collect_exact_identity(tmp_path):
    j=dict(job_id='a',candidate_uid='u',candidate_id='u',experiment_id=tmp_path.name,base=False,
           parameters={},parameter_hash='x',topology=T)
    exp=dict(topology=T,experiment_id=tmp_path.name,max_simulations=16,submitted_count=1,
             started_count=1,unresolved_count=0,run_id='local')
    rc=dict(b.request(j),run_id='local',status='FAILED')
    c=SimpleNamespace(get_experiment=lambda k:exp,list_jobs=lambda k:['a'],journal=tmp_path,wait=lambda *a,**kw:rc)
    (tmp_path/'spectre/results').mkdir(parents=True)
    assert b.dispatch(c,None,tmp_path,j,{'a'})=='FAILED'
    c.wait=None
    assert b.dispatch(c,None,tmp_path,j,{'a'})=='FAILED'
    write(tmp_path/'spectre/results/u/job_receipt.json',{})
    with pytest.raises(ValueError):b.outcome(tmp_path,j)

def test_ci_thresholds_and_outliers():
    assert tag(.001,.001,0)=='tie' and tag(2,1,2)=='uncertain' and tag(-2,1,.1)=='worse'
    assert tag(1,0,0)=='improved' and tag(np.nan,0,0)=='invalid'
    assert ci(np.zeros(8))==0
    with pytest.raises(AssertionError):ci(np.zeros(192))
    z=list(st.robust(pd.DataFrame(dict(case=CASES,q=[0]*7+[1])),'q'))
    assert z[-1]['flagged'] and z[-1]['contribution']==1 and np.isnan(z[0]['robust_z'])

def test_phase_wrap():
    z=np.exp(1j*np.linspace(3,4,1201))
    q=dict.fromkeys(['case','slot','iteration','method','parameter_hash','candidate'],'fixture')
    s=spec.errors(q,z,z*np.exp(1j*.1))
    assert len(s)==4 and abs(s[0]['phase_rmse_deg']-np.degrees(.1))<1e-12
    assert sum(x['n'] for x in s[1:])==1201

@pytest.mark.parametrize('missing',[0,1,16])
def test_transfer_arithmetic(tmp_path,monkeypatch,missing):
    # Pure numerical controls. No worker imports, exports, AC or experiment folders.
    monkeypatch.setattr(st,'case_tables',lambda *a:None)
    rows=[]
    for path in ['P2','P3']:
        for label in COHORTS:
            for i,k in enumerate(CASES):
                for m,method in enumerate(METHODS):
                    if path=='P3' and m and i*2+m<=missing:continue
                    for rep in range(8):
                        v=1-m*.01 if path=='P2' else 1+m*.01
                        rows.append(dict(case=k,path=path,cohort=label,method=method,eligible=True,delta_time_unwrapped=0.,
                            mse=v,rep=rep,**dict.fromkeys(st.AUX,0.)))
    dump(tmp_path,'paired_draws',rows)
    dump(tmp_path,'receiver_metrics',[z for z in rows if z['rep']==0])
    st.compare(tmp_path,False)
    ranks=get(tmp_path,'ranking_consistency')
    assert (ranks.n==8-(missing+1)//2).all()
    assert (ranks.reversal_count==ranks.n).all()
    valid=get(tmp_path,'optimization_transfer').query('valid==True')
    np.testing.assert_allclose(valid.Adv_Error,2.)


def test_reject_wrong_receipt():
    from e2e.e1b06c02a import ingest
    rc=read(HV/'spectre_receipts/05/A003_S000.json')
    # Negative identity test only. No connection and no new simulation.
    j=dict(case='fixture',method='fixture',base=False,candidate=rc['parameter_hash'],**rc,**rc['parameters'])
    ingest.match(j,rc)
    for k in ['experiment_id','job_id','code_sha256','parameter_hash','candidate_id']:
        with pytest.raises(ValueError):ingest.match(j,dict(rc,**{k:'different'}))

def test_authenticated_archived_export(tmp_path):
    from e2e.e1b06c02a import ingest
    import shutil
    # Re-export a real prior result in a private test directory under its ORIGINAL identity.
    j=next(x for x in b.selection()
           if x['case']=='05_006_05' and x['base'])
    folder,raw=ingest.paths(tmp_path,j)
    target=tmp_path/'archive'
    shutil.copytree(folder,target)
    for n in ['ac.tsv','dc.tsv','response.csv']:
        if not (target/n).exists():shutil.copyfile(raw/n,target/n)
    # Hermetic subprocess avoids reusing any legacy protocol module loaded by historical tests.
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'))
    script="""import sys
from e2e.e1b06c02a.ingest import load,Path,read
d=Path(sys.argv[1])
j=read(d/'fixture.json')
assert load(d,j,d)[-1]['physical_valid']
(d/'ac.tsv').write_bytes(b'broken')
try:load(d,j,d)
except (ValueError,KeyError,AssertionError):pass
else:raise AssertionError('undetected damaged AC')
"""
    write(target/'fixture.json',j)
    subprocess.run([sys.executable,'-B','-c',script,str(target)],check=True,cwd=ROOT,env=env)

