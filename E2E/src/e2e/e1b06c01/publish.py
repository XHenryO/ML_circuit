from .compare import *
from .recheck import verify_release
def corrected(r,v):
    # Read the scalar booleans back as numeric before reduction. Object+NaN can short-circuit sum.
    f=get(v,'one_step_comparison')
    for k in ['prediction_hit','proxy_hit']:f[k]=f[k].astype(float)
    summary(r,v,get(v,'lock_point_comparison'),f,get(v,'method_pairs'))
    u=get(v,'parameter_perturbations')
    g=get(v,'gradient_comparison')
    gt=get(v,'gradient_losses')
    info=[]
    for q in core().itertuples():
        a=u[u.case==q.case];b=g[(g.case==q.case)&(g.snr=='20')].iloc[0]
        z=f[(f.case==q.case)&(f.cohort=='test')&(f['mode']=='unit')]
        gg=gt[gt.case==q.case]
        count=a.hit.notna().sum()
        info.append(dict(case=q.case,slot=q.slot,boundary=count,frequent=count>=len(a)*.2,attempts=len(a),clamps=a.clamped.notna().sum(),
             grid_zeros=a.zero_grid.notna().sum(),no_moves=a.no_move.sum(),switches=a.switched.eq(True).sum(),
             nonphysical=(a.pole>=0).sum(),excess_gain=bool((gg.gain.abs()>=H['risk_gain']).any()),min_gain=gg.gain.min(),
             opposed=b.cos_B_C<0,explosion=gg.norm.max()>=1e6,weak=abs(b.slope)<C['min_slope'],branch_risks=a.risk.notna().sum(),
             B_wrong=z[z.method=='B'].wrong_descent.sum(),C_wrong=z[z.method=='C'].wrong_descent.sum(),ideal_wrong=z.ideal_failure.sum()))
    dump(v,'risk_flags',info)
def prepare(r,v):
    v.mkdir(exist_ok=False)
    for name in ['init','baseline','hard','soft','fd','gradients','steps','closed','analysis']:
        for p in (r/name).glob('*.csv'):
            if p.stem in ['trials','parts'] or (p.stem in ['scurve_roots','scurve_samples'] and name!='analysis'):continue
            shutil.copyfile(p,v/p.name)
    for name in ['environment.json','resolved_config.json','protocol.md']:shutil.copyfile(r/'init'/name,v/name)
    shutil.copyfile(r/'soft/selection.json',v/'temperature_selection.json')
    for f in ['recheck.py','figures.py']:
        if (SRC/f).exists():shutil.copyfile(SRC/f,v/f)
    for p in sorted(DOC.glob('*.md')):
        if p.name!='findings.md':shutil.copyfile(p,v/p.name)
    corrected(r,v)
    res=verify_release(v)
    print(res,flush=True)
    return res
def tests(r,v):
    a=read(A/'resolved_config.json'); b=read(ROOT/'configs/e1b04c/formal.json')
    env=dict(os.environ,E1B04A_RUN=a['conditions']['prior'],E1B04B_RUN=b['parent_run_id'],E1B04C_RUN=a['arms']['04C'][0],E1B05_RUN=a['arms']['05'][0],CHECK_C_OUTPUT='yes',CHECK_05_OUTPUT='yes',E1B06A_RUN=AID,E1B06B_RUN=BID,E1B06C01_REVIEW=str(v))
    cmd=[sys.executable,'-B','-m','pytest','-q','-p','e2e.e1b05.historical_tests']
    p=subprocess.run(cmd,capture_output=True,text=True,env=env,cwd=ROOT)
    txt(v/'pytest.log',' '.join(cmd)+'\n'+p.stdout+p.stderr);print(p.stdout[-1000:],flush=True);p.check_returncode()

def cold(r,v):
    cache=r/('compile_'+uuid.uuid4().hex[:5]);cache.mkdir()
    out=[]
    for flag in ['cold','cached']:
        p=subprocess.run([sys.executable,'-B','-m','e2e.e1b06c01.cachetest'],cwd=ROOT,
           capture_output=True,text=True,env=dict(os.environ,NUMBA_CACHE_DIR=str(cache)))
        if p.returncode:raise RuntimeError(p.stderr)
        out.extend(dict(cache=flag,**q) for q in json.loads(p.stdout))
    dump(v,'cache_cost',out)

def supplemental(r,v):
    t=get(v,'lock_point_comparison')
    rr=get(v,'scurve_roots')
    rows=[]
    for q in t[t.full_count.notna()].itertuples():
        mask=(rr.case==q.case)&(rr.method==q.method)&(rr.snr==q.snr)&rr.stable
        vals=rr.loc[mask,'root'].values
        for dx in [-.1875,-.125,0,.125,.1875]:
            center=(round(q.center*64)/64)+dx
            zn=vals[(vals>=center-.25)&(vals<=center+.25)]
            rows.append(dict(case=q.case,snr=q.snr,method=q.method,offset=dx,center=center,count=len(zn),
                captures=int(np.any(abs(zn-q.tau)<1e-8))))
    dump(v,'center_sensitivity',rows)
    buf=[]
    for q in get(r/'closed','parts').itertuples():
        p=r/'pieces'/(q.path+'_'+q.candidate[:24]);check(p/'checksums.sha256',q.receipt);verify(p)
    for m,group in get(v,'gradient_components').query("snr=='20'").groupby('method'):
        for k,q in group.groupby('case'):
            u=q.gradient.values;w=q.direct.values
            buf.append(dict(case=k,method=m,direct=np.linalg.norm(w),correction=np.linalg.norm(u-w),relative=np.linalg.norm(u-w)/np.linalg.norm(w),cos=cosine(u,w)))
    dump(v,'calibration_gradient',buf)
    # Verify every registration and trial code, including both cohorts of the 23 bases.
    g=get(v,'gradient_comparison')
    assert g.valid.all() and (g.loss_delta.abs()<1e-10).all()
    assert not get(v,'branch_changes').jump.any()
    assert get(v,'circuit_index').job_id.nunique()==60
    y=get(v,'parameter_perturbations')
    assert y.pole.lt(0).all()
    for q in y.itertuples():
        x=params(q)
        assert legal(x) and param_hash(x)==q.candidate
        np.testing.assert_allclose(norm(x)-norm(params(core().loc[q.case])),json.loads(q.delta_z),atol=1e-13)
    m=get(v,'one_step_receiver_metrics')
    assert m.groupby(['candidate','path']).size().eq(2).all()
    assert set(y.candidate)<=set(m.query("path=='P2'").candidate)
    assert m.runs.eq(192).all() and m.total_bits.eq(192*32768).all()
    assert set(get(v,'candidate_registry').parameter_hash)==set(m.query("path=='P2'").candidate)
    # Numeric results irrespective of the number of failures.
    rates=[]
    q=get(v,'one_step_comparison')
    for (name,mode,scale,label),p in q.groupby(['method','mode','scale','cohort']):
        rates.append(dict(method=name,cohort=label,mode=mode,scale=scale,total=len(p),failures=int((p.runs-p.success).sum()),runs=int(p.runs.sum()),
                          rejects=p.result.eq('rejected').sum(),nonfinite=(~np.isfinite(p.mse)).sum(),unchanged=p.result.eq('unchanged').sum()))
    dump(v,'method_failures',rates)

