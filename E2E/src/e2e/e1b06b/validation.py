from .common import *
from .analysis import verify_parts
from .signals import draw
from .cdr import track
from .simulation import trials
from .recompute import run
def collect(r,v):
    for name in ['audit','baseline','phase','build','develop','freeze','frequency','analysis','diagnostic_replay','validation']:
        if not (r/name).exists():continue
        for p in (r/name).iterdir():
            if p.name in ['code.json','checksums.sha256','inputs.json','source.sha','development_trials.csv'] or p.name.endswith('_parts.csv'):continue
            assert not (v/p.name).exists(),p.name
            shutil.copyfile(p,v/p.name)
    shutil.copyfile(SRC/'recompute.py',v/'recompute.py')
def build_cases(r,d):
    ids=case_map(r);h=grid();c=read(r/'freeze/cdr_configuration.json')
    cal=get(r/'phase','phase_calibration').set_index(['case','receiver'])
    unique=index(r).job_id.unique()
    dump(d,'verification_ac',pd.concat([pd.DataFrame(dict(job_id=k,frequency_hz=h[k][0],re=h[k][1].real,im=h[k][1].imag)) for k in unique]))
    tests=[]
    for key in REP:
        df0=trials(r,key)
        tests.append(df0.query("receiver=='R2' and seed==62011 and rep==0 and initial==0 and snr=='20'").assign(panel='short'))
    for name in ['cdr_acquisition','cdr_frequency_tracking']:
        a=get(r/'analysis',name)
        tests.append(a.query("seed==62011 and rep==0 and initial==0.5 and snr=='20'").assign(panel='long'))
    tests.append(get(r/'analysis','failure_cases'))
    info=[]
    for j in pd.concat(tests,ignore_index=True).itertuples():
        cap,ss=c['long' if j.panel=='long' else 'short']
        x,y,u=draw(j.seed,j.rep,cap,ss,h[ids[j.case].job_id])
        gain=cal.loc[(j.case,'R0'),'gain']
        t=track(gain*(y+noise_scale(j.snr)*u),cap+ss+48,j.initial,j.ppm,c['kp'],c['ki'])
        info.append(dict(case=j.case,cap=cap,steady=ss,seed=j.seed,rep=j.rep,snr=j.snr,initial=j.initial,ppm=j.ppm,gain=gain,
           mse=j.mse,bit_errors=j.bit_errors,symbol_errors=j.symbol_errors,total_bits=j.total_bits,ber=j.ber,lag=j.lag,lock=j.lock,word_hash=digest(t[:,19].astype('<i8'))))
    assert len(info)==59
    dump(d,'replay_trials',info)
def validation(r,d):
    verify_parts(r)
    p=r/'diagnostic_replay'
    if not p.exists():
        from .diagnostics import collect as diag,eyes
        temp=r/('diag_'+uuid.uuid4().hex[:6]);temp.mkdir()
        diag(r,temp);eyes(r,temp);txt(temp/'source.sha',sha(SRC/'diagnostics.py'));seal(temp)
        temp.rename(p);txt(r/'diagnostic_replay.sha256',sha(p/'checksums.sha256'))
    check(p/'checksums.sha256',(r/'diagnostic_replay.sha256').read_text());verify(p)
    check(SRC/'diagnostics.py',(p/'source.sha').read_text())
    write(d/'experiment_manifest.json',dict(**read(r/'audit/environment.json'),representatives=REP,formal=True,stages={q.stem:q.read_text() for q in r.glob('*.sha256')}))
    write(d/'resolved_config.json',dict(**read(r/'freeze/cdr_configuration.json'),historical=read(A/'resolved_config.json'),Ps=read(A/'experiment_manifest.json')['Ps'],
          phase_grid=64,delay_interpolation='Kaiser32 4096 linear',eye_counts=[1024,1024],guard_before_clock=64,acquisition_margin=16,tail_margin=32))
    build_cases(r,d)
    a=read(A/'resolved_config.json')
    b=read(ROOT/'configs/e1b04c/formal.json')
    env=dict(os.environ,E1B04A_RUN=a['conditions']['prior'],E1B04B_RUN=b['parent_run_id'],E1B04C_RUN=a['arms']['04C'][0],E1B05_RUN=a['arms']['05'][0],
        CHECK_C_OUTPUT='yes',CHECK_05_OUTPUT='yes',E1B06A_RUN=AID,E1B06B_RUN=r.name)
    cmd=[sys.executable,'-B','-m','pytest','-q','-p','e2e.e1b05.historical_tests']
    t=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True)
    txt(d/'pytest.log',' '.join(cmd)+'\n'+t.stdout+t.stderr)
    print(t.stdout[-1400:],t.stderr[-400:],flush=True);t.check_returncode()
    tmp=r/('independent_'+uuid.uuid4().hex[:5]);tmp.mkdir()
    collect(r,tmp)
    for f in files(d):
        if f.name!='code.json':shutil.copyfile(f,tmp/f.name)
    result=run(tmp)
    dump(d,'independent_recheck',result)
    outcomes=get(r/'build','controller_tests').to_dict('records')
    def bound(name,x,limit):outcomes.append(dict(test=name,passed=x<=limit,value=x,limit=limit))
    iv=get(r/'phase','interpolation_validation');b=get(r/'baseline','baseline_regression')
    bound('phase_rms',iv.rms_rel.max(),1e-4)
    bound('decision_difference',iv.decision_diff.sum(),0)
    bound('interpolation_mse',abs(iv.mse_ref-iv.mse_fast).max(),1e-6)
    for k,g in iv.dropna().groupby('signal'):bound('ranking_'+k,abs(g.mse_ref.rank()-g.mse_fast.rank()).max(),0.)
    for n in b.filter(regex='_delta$').columns:bound(n,b[n].abs().max(),0 if n in ['time_delta','bits_delta','symbols_delta'] else 1e-10)
    bound('standalone',result.filter(regex='_abs$').max().max(),1e-8)
    dump(d,'numerical_validation',outcomes)
    assert all(x['passed'] for x in outcomes)

