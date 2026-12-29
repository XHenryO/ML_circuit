from .common import *
from importlib.metadata import version
def run(r,d):
    check(B/'checksums.sha256',C['B_sha']);check(BR/'review_receipt.json',C['B_receipt'])
    rows=[]
    def add(p,h,source):
        ok=p.is_file() and sha(p)==h
        rows.append(dict(path=p.relative_to(ROOT.parent).as_posix(),source=source,sha256=h,status='OK' if ok else 'INVALID'))
    for u in get(B,'input_audit').itertuples():add(ROOT.parent/u.path,u.sha256,u.source)
    for u in get(B,'source_manifest').itertuples():add(ROOT/u.path,u.sha256,'06B code')
    for k,h in read(BR/'review_receipt.json')['files'].items():add(B/k,h,'06B')
    add(BR/'review_receipt.json',C['B_receipt'],'receipt')
    p=ROOT/'review/e1b04a'/H['inherited_04b']['prior']/'A3/frequency.npy'
    add(p,sha(p),'frequency')
    dump(d,'input_audit',rows)
    assert all(q['status']=='OK' for q in rows)
    verify(B)
    assert C['parents']==[H['parent'],noise06.HR.name,AID,read(B/'experiment_manifest.json')['run_id']]
    assert T==C['topology'] and C['model']==H['model']['run_id'] and SPEC==H['bounds'] and H['model']['version']=='V2'
    check(D2/T/'coefficients.json',H['model']['sha256'])
    assert conf['choice']==2 and conf['kp']==1/32 and conf['ki']==.000012 and conf['sps']==8 and PS==noise06.reference()[0]
    assert not set(C['test']+C['confirm']+C['dev'])&set(conf['test']+conf['confirm']+conf['development']+noise06.SEEDS)
    hist=noise06.both().set_index(['design','slot','iteration'])
    bank=grid();idx=get(B,'circuit_index')
    acs=get(B,'verification_ac').groupby('job_id')
    for q in idx.itertuples():
        x=params(q)
        assert legal(x) and param_hash(x)==q.parameter_hash==hist.loc[signature(q)].parameter_hash
        ac=acs.get_group(q.job_id);f,h=bank[q.job_id]
        assert np.array_equal(FREQ,f) and np.array_equal(f,ac.frequency_hz) and np.array_equal(h,ac.re+1j*ac.im)
    assert len(idx)==64 and idx.job_id.nunique()==idx.parameter_hash.nunique()==60
    assert core().parameter_hash.nunique()==core().job_id.nunique()==23
    dump(d,'circuit_index',idx)
    write(d/'inputs.json',{q['path']:q['sha256'] for q in rows})
    write(d/'resolved_config.json',dict(C,receiver=conf,optimizer=H,Ps=PS))
    write(d/'environment.json',dict(run_id=r.name,utc=now(),git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,platform=platform.platform(),cpu=os.cpu_count(),device='cpu',cuda=torch.cuda.is_available(),
        packages={k:version(k) for k in ['numpy','torch','scipy','numba','pandas','matplotlib','markdown','pytest']}))
    shutil.copyfile(DOC/'protocol.md',d/'protocol.md')
    t=subprocess.run([sys.executable,'-B','-m','pytest','-q',str(TESTS)],capture_output=True,text=True,cwd=ROOT)
    txt(d/'pytest.log',t.stdout+t.stderr);print(len(rows),t.stdout[-800:]);t.check_returncode()
