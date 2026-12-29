"""Offline only. Never launch the Cadence entrypoint."""
import pytest
from e2e.e1b04a.common import *
from e2e.e1b04a.model import streams, verify_grid, derivative, fit_base, frequency, trace
from e2e.e1b04a.selection import pool, distort
def test_identity():
    from e2e.e1b04a.audit import audit
    assert len(audit())>90
    assert ORDER==['w_finger_m','l_m','rl_ohm','rs_ohm','cs_f','ibias_a','ind_h']
    assert [p['netlist'] for p in SPEC]==['W','L','RL','Rs','CS','ibias','IND']
    assert [p['unit'] for p in SPEC]==['m','m','ohm','ohm','F','A','H']
def test_domain():
    assert np.array_equal(STEP,[1e-8,1e-9,0,0,0,0,0])
    x=inverse(np.full(7,.5))
    np.testing.assert_allclose(norm(x),.5)
    assert legal(quant(x)) and not legal(LO*.99) and not legal(HI*1.01)
    assert np.array_equal(quant(x)[2:],x[2:])
    zero=distort(LO,np.full(7,-1/np.sqrt(7)))
    assert not zero['valid']
def test_signals():
    assert len(set(streams().values()))==5
    assert streams()==streams()
def test_gradient():
    row=pool().query("sample_id=='IND_4B_001841'").iloc[0]
    x=row[ORDER].values.astype(float)
    f=fit_base(x)
    result=derivative(x,f)
    assert result[2]<1e-8 and all(a['passed'] for a in result[3] if a['step']==1e-5)
    assert max(verify_grid(x,f).values())<1e-8


def formal():
    if not os.getenv('E1B04A_RUN'):
        pytest.skip('set E1B04A_RUN for release tests')
    return ROOT/'runs/e1b04a'/os.environ['E1B04A_RUN']

def test_plan_and_receiver():
    from e2e.e1b04a.spectre_export import render,folder
    from e2e.e1b04a.model import S,TEST
    r=formal()
    items=read(r/'predictions/candidate_manifest.json')['candidates']
    assert len(items)==24 and len(set(q['simulation_uid'] for q in items))==24
    decks=render(folder(r))
    assert len(set(decks.values()))==24
    raw=csv(DB/'dataset.csv').set_index('uid')
    m=csv(r/'predictions/prediction_metrics.csv').set_index(['candidate_uid','mode','seed'])
    assert len(m)==144
    for j,q in enumerate(items):
        x=np.array([q['parameters_si'][k] for k in ORDER])
        assert legal(x)
        if j%4==0:np.testing.assert_array_equal(x,raw.loc[q['anchor_uid'],ORDER].values)
        assert q['fixed']==items[j//4*4]['fixed']
        assert (r/'spectre_export/decks'/(q['simulation_uid']+'.scs')).read_bytes()==decks[q['simulation_uid']].encode()
        fit=fit_base(x)
        for seed in TEST:
            for mode,ref in [('F',q['fixed']),('R',fit)]:
                row=m.loc[q['candidate_uid'],mode,seed]
                np.testing.assert_allclose([row.time*S,row.gain,row.bias],ref,rtol=1e-12)
    assert len(set(tuple(v['parameters_si'].values()) for v in items))==24

def test_recovery_and_ingest(monkeypatch,tmp_path):
    """Synthetic PSF envelope and simulated data writer. Never run the Linux entrypoint."""
    from e2e.e1b04a.spectre_export import export,folder,prepare_offline,PLAN,DRIVER
    from e2e.e1b04a.spectre_import import ingest,validate_return
    from e2e.e1b04a.evaluate import evaluate
    from e2e.e1b04a.model import TEST
    import tempfile
    live=formal()
    r=tmp_path/'TEST_ONLY_E1B04A'
    assert not r.is_relative_to(ROOT/'runs')
    # No fixture has a real experiment ID or matching manifest/driver digest.
    for sub in ['predictions','candidates']:
        shutil.copytree(live/sub,r/sub,ignore=shutil.ignore_patterns('test_waveforms.npz','checksums.sha256'))
    for p in [r/'predictions/candidate_manifest.json',r/'candidates/plan.json',*list((r/'predictions').glob('*.csv'))]:
        p.write_text(p.read_text('utf8').replace(live.name,r.name),'utf8')
    export(r)
    core,d,items=prepare_offline(folder(r))
    d.out=r/'MOCK_VM'
    d.out.mkdir()
    (r/'incoming').mkdir()
    (r/'spectre_import').mkdir()
    (r/'evaluation').mkdir()
    called=[]
    def forbidden(*args,**kw):raise AssertionError('subprocess forbidden')
    monkeypatch.setattr(subprocess,'Popen',forbidden)
    samples=csv(DB/'dataset.csv').set_index('uid')
    opera=csv(DB/'op_data.csv').set_index('uid')
    mos=csv(DB/'mos_op.csv')
    with np.load(DB/'ac_response.npz',allow_pickle=False) as src:
        idx=pd.Index(src['sample_ids']).get_indexer([v['anchor_uid'] for v in items[::4]])
        responses=src['H_real'][idx]+1j*src['H_imag'][idx]
    def mock_spectre(path,out):
        called.append(path.name)
        assert path.is_relative_to(r)
        for f in ['spectre.log','console.log']:(path/f).write_text('TEST_ONLY')
        if path.name==items[-1]['simulation_uid']:
            core.save(path/'execution.json',dict(status='sim_error',returncode=1,seconds=.01))
            return
        core.save(path/'execution.json',dict(status='completed',returncode=0,seconds=.01))
        psf=path/'psf';psf.mkdir()
        (psf/'logFile').write_text('TEST_ONLY '+' '.join(core.PSF[1:])+' END')
        for name in core.PSF[1:]:(psf/name).write_bytes(b'TEST_ONLY'*20+b'Clarissa'+(1).to_bytes(4,'big'))
    def mock_ocean(driver,path,lock):
        assert path.is_relative_to(tmp_path)
        for f in ['fixed.ocn','ocean_console.log','ac.tsv','dc.tsv']:(path/f).write_text('TEST_ONLY')
        (path/'extracted.txt').write_text('pass')
        (path/'extraction.log').write_text('')
        core.save(path/'ocean_done.json',dict(marker=core.sha(path/'extracted.txt'),files=core.hash_files(path,['ac.tsv','dc.tsv','extraction.log'])))
    def mock_collector(path,topology):
        point=read(path/'parameters.json')
        sid=point['sample_id']
        a=next(v for v in items if v['simulation_uid']==sid)
        uid=a['anchor_uid']
        def clean(rec):
            return {k:('' if pd.isna(v) else v) for k,v in dict(rec,sample_id=sid).items() if k!='uid'}
        devices=[clean(m) for m in mos[mos.uid==uid].to_dict('records')]
        circuit=clean(opera.loc[uid].to_dict())
        valid=dict.fromkeys(d.adapter.core.OP_CHECKS,'pass')
        valid.update(sample_id=sid,region_pass='unknown',run_status='completed',failure_reason='',frequency_grid_pass='pass',ac_data_pass='pass')
        if a['slot']==2 and a['version']=='RAND':valid['saturation_pass']='fail'
        return point,devices,circuit,valid,responses[a['slot']-1]
    mk=tempfile.mkdtemp
    def mock_tmp(*args,**kwargs):
        if kwargs.get('dir')=='/tmp':kwargs['dir']=str(tmp_path)
        return mk(*args,**kwargs)
    monkeypatch.setattr(tempfile,'mkdtemp',mock_tmp)
    monkeypatch.setattr(d.adapter,'simulate',mock_spectre)
    monkeypatch.setattr(d.adapter,'collect',mock_collector)
    def outage(*a):raise RuntimeError('MOCK interrupted OCEAN')
    monkeypatch.setattr(core,'extract',outage)
    with pytest.raises(RuntimeError,match='MOCK interrupted'):core.execute(d,'fixed',items[0],None)
    loc=d.raw('fixed',items[0]['simulation_uid'])
    assert core.recoverable(loc) and len(called)==1
    monkeypatch.setattr(core,'extract',mock_ocean)
    core.process(d,items,None,True)
    assert len(called)==1 and not core.recoverable(loc)
    attempts=core.process(d,items,None)
    assert len(called)==25 and len(attempts['retry'])==1 and len(set(called))==24
    assert core.process(d,items,None)==attempts and len(called)==25
    core.publish(d,items,attempts,core.DIGEST)
    shutil.copytree(d.out/'data',r/'incoming/data')
    data=r/'incoming/data'
    with pytest.raises((ValueError,RuntimeError,AssertionError,KeyError)):validate_return(live,data)
    with pytest.raises((ValueError,RuntimeError,AssertionError,KeyError)):validate_return(live,HIST/'data')
    with pytest.raises((ValueError,RuntimeError,AssertionError,KeyError,FileNotFoundError)):validate_return(r,r/'missing')
    original=(data/'summary.json').read_bytes()
    bad=read(data/'summary.json')
    bad['run_id']='TEST_ONLY_BAD'
    write(data/'summary.json',bad)
    with pytest.raises((ValueError,RuntimeError)):validate_return(r,data)
    (data/'summary.json').write_bytes(original)
    bad=data/'parameters.csv'
    raw=bad.read_bytes()
    bad.write_bytes(raw+b'bad')
    with pytest.raises((ValueError,RuntimeError)):validate_return(r,data)
    bad.write_bytes(raw)
    # A mismatched candidate ID must also fail semantic verification with a fresh CSV digest.
    bad.write_bytes(raw.replace(items[0]['simulation_uid'].encode(),b'TEST_ONLY_WRONG_UID',1))
    summary=read(data/'summary.json')
    summary['data_sha256']['parameters.csv']=sha(bad)
    write(data/'summary.json',summary)
    with pytest.raises((ValueError,RuntimeError)):validate_return(r,data)
    bad.write_bytes(raw)
    (data/'summary.json').write_bytes(original)
    ingest(r)
    evaluate(r)
    out=r/'evaluation'
    assert csv(out/'base_consistency.csv').environment_ok.all()
    hw=csv(out/'power_op_summary.csv')
    assert hw.technical_success.sum()==23 and hw.op_ok.sum()==22
    assert len(csv(out/'gradient_transfer.csv'))==36
    metrics=csv(out/'communication_metrics.csv')
    dropped=metrics[metrics.simulation_uid==items[-1]['simulation_uid']]
    assert len(dropped)==6 and dropped[['phase','mse','bit_errors','ac_ptp']].isna().all().all()
    assert dropped[['model_mse','model_phase','model_ptp']].notna().all().all()
    np.testing.assert_allclose(metrics.ac_mse-metrics.model_mse,metrics.ac_minus_model_mse,equal_nan=True)
    slopes=csv(out/'central_derivatives.csv')
    assert slopes.strict.sum()==2 and slopes.observed_gradient_stream.notna().equals(slopes.strict)
    # Fixture clones each historical BASE response within the same anchor.
    assert slopes.loc[slopes.strict,'observed_gradient_stream'].eq(0).all()
    assert 'TEST_ONLY' in (out/'final_report.md').read_text('utf8')
    assert not (ROOT/'review/e1b04a'/r.name).exists()

