from .common import *
from importlib.metadata import version
def audit(r,d):
    check(A/'checksums.sha256','69e551a42724571253e58c2817f00df5c7c58e978511eb6d2c92b157d121ac76')
    check(AR/'review_receipt.json','5ef3579736cca0a8d0e373de2b45dc1cf650d10f463f308827173e4e0da927b4')
    rows={}
    def add(p,source):
        path=p.relative_to(ROOT.parent).as_posix()
        rows[path]=dict(path=path,source=source,size=p.stat().st_size,sha256=sha(p),status='OK')
    m=read(A/'experiment_manifest.json')
    assert [v[0] for v in m['parents'].values()]==['E1B04C_20261229T035351Z_44cd8','E1B05_20261229T080957Z_8c300']
    for arm,(rid,c,h) in m['parents'].items():
        v=ROOT/'review'/('e1b'+arm.lower())/rid
        f=ROOT/'runs'/v.parent.name/rid/'review_receipt.json'
        check(f,h);check(v/'checksums.sha256',c);verify(v)
        for p in files(v)+[f]:add(p,arm)
    verify(A)
    for row in read(AR/'review_receipt.json')['files']:
        p=A/row['path'];check(p,row['sha256']);add(p,'06A')
    add(AR/'review_receipt.json','06A')
    for name in ['manifest','baseline','analytic','mc','analysis','validation']:
        p=AR/name
        check(p/'checksums.sha256',(AR/(name+'.sha256')).read_text().strip());verify(p)
        for f in files(p)+[AR/(name+'.sha256')]:add(f,'06A run')
    for row in get(A,'source_manifest').itertuples():check(ROOT/row.path,row.sha256);add(ROOT/row.path,'06A source')
    for p in [ROOT.parent/'AGENTS.md',ROOT/'AGENTS.md',ROOT/'README.md',*ROOT.glob('src/e2e/**/*.py'),*ROOT.glob('configs/**/*.json')]:
        if 'e1b06b' not in p.parts:add(p,'repository')
    a=get(A,'input_audit')
    assert a.status.eq('OK').all() and len(a)==795
    for item in a[a.path.str.startswith('E2E/')&a.required].itertuples():
        p=ROOT.parent/item.path;check(p,item.sha256);add(p,item.source)
    q=selections()
    assert len(q)==64 and q.job_id.nunique()==60 and len(q[q.slot>=3])==60 and set(REP)<=set(q.case)
    assert q.groupby('job_id').parameter_hash.nunique().max()==1 and q.case.is_unique
    hs=grid();assert len(hs)==86
    for u in q.itertuples():
        f,h=hs[u.job_id]
        assert len(f)==1201 and np.isfinite(h).all() and np.all(np.diff(f)>0) and h[0].real<0
    print(q.groupby('slot').sample_id.first(),flush=True)
    assert get(A,'receiver_calibration').query("path=='P3' and rx=='RX0'").groupby('candidate_uid').size().min()>0
    assert len(historical())==368 and all(get(A,k).size for k in ['best_checkpoint_by_snr','crossing_snr','surrogate_summary'])
    assert (A/'final_report.html').read_text('utf8').count('<img ')==34
    dump(d,'circuit_index',q);dump(d,'input_audit',list(rows.values()))
    write(d/'inputs.json',{k:u['sha256'] for k,u in rows.items()})
    write(d/'environment.json',dict(run_id=r.name,created=now(),git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        parents=m['parents'],source=AID,Ps=m['Ps'],python=sys.version,platform=platform.platform(),packages={k:version(k) for k in ['numpy','numba','scipy','pandas','matplotlib','pytest','markdown']}))
    print('inputs',len(rows),'jobs',q.job_id.nunique())

