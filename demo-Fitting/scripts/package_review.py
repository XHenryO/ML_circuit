"""Explicit text/graphic allowlist. Independently test the extracted ZIP."""
import sys,subprocess,csv as csvlib,zipfile,tempfile,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inverse/step_c3a'))
from base import *
def curves():
    dest=R/'curves'
    dest.mkdir(exist_ok=True)
    def split(name,ids,targets,data,n=80):
        assert data.shape==(len(ids),200) and np.isfinite(data).all()
        for i in range(0,len(ids),n):
            with (dest/f'{name}-{i//n+1:02}.csv').open('w',encoding='utf8',newline='') as fp:
                out=csvlib.writer(fp)
                out.writerow(['candidate_uid','target_uid']+[f'db_{j:03d}' for j in range(200)])
                for j in range(i,min(i+n,len(ids))):out.writerow([ids[j],targets[j],*data[j].tolist()])
    t=read_npz(R/'targets.npz')
    split('targets',t['target_uid'],t['target_uid'],t['target_db'],10)
    x=load('combined_results')
    a=read_npz(R/'combined.npz')
    assert np.array_equal(x.candidate_uid,a['uid'])
    for tag,l,r in [('C','mc','gnn'),('GNN','gnn','mc')]:
        h=x[x.method.str.endswith('_'+tag)]
        assert len(h)==640
        for name,model in [('self',l),('cross',r)]:
            split(tag+'_'+name,h.candidate_uid.to_list(),h.target_uid.to_list(),a[model][h.index])
def package():
    assert jread(R/'verification.json')['status']=='PASS'
    curves()
    out=HOME/'review'
    out.mkdir(exist_ok=True)
    dest=out/(R.name+'.zip')
    files={}
    def add(p,k=None):
        assert p.is_file() and p.suffix.lower() in ['.md','.py','.ps1','.yaml','.csv','.json','.html','.png','.txt']
        assert p.stat().st_size<20*1024**2
        key=k or p.relative_to(HOME).as_posix()
        assert key not in files
        files[key]=p
    for f in ['README.md','migration_report.md','migration_manifest.csv','requirements.txt','tests/migration.py']:add(HOME/f)
    for folder,pattern in [('models','**/*.py'),('models','**/*.json'),('scripts','*.py'),('configs','*.yaml'),('inverse/step_c3a','*.py'),('reports/forward','*/formula.md')]:
        for p in (HOME/folder).glob(pattern):add(p)
    for f in ['before.json','after.json','retained.csv','excluded.csv','replay.txt']:add(HOME/'archive/migration'/f)
    for p in REPORT.rglob('*'):
        if p.is_file() and p.suffix in ['.md','.html','.csv','.png']:add(p)
    for p in list(R.iterdir())+list((R/'curves').glob('*.csv')):
        if p.suffix in ['.csv','.json','.yaml']:add(p)
    for f in ['candidate_results.csv','candidate_parameters.csv','all_starts.csv','snapshots.csv','verification.json','experiment_config.yaml','support_reference.csv']:
        if f=='verification.json':assert jread(G/f)==jread(R/'history.json')['verified']
        else:assert sha(G/f)==jread(R/'history.json')['verified']['signatures'][f]
        add(G/f,'historical/'+f)
    listing=io.StringIO(newline='')
    w=csvlib.writer(listing)
    w.writerow(['path','bytes','sha256'])
    for k,p in sorted(files.items()):w.writerow([k,p.stat().st_size,sha(p)])
    (out/'FILES.csv').write_bytes(listing.getvalue().encode())
    check=subprocess.run(['git','check-ignore','--no-index','--stdin'],input=''.join('demo-Fitting/'+k+'\n' for k in files),cwd=HOME.parent,text=True,capture_output=True)
    assert check.returncode in [0,1],check.stderr
    tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for k,p in sorted(files.items()):z.write(p,k)
        z.write(out/'FILES.csv','FILES.csv')
    with tempfile.TemporaryDirectory() as td,zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)|{'FILES.csv'}
        assert not any(k.endswith(('.npz','.pt','.zip','.pkl','.pyc')) or '/batches/' in k for k in z.namelist())
        assert len([k for k in files if k.endswith('/coefficients.json')])==4
        assert len([k for k in files if '/curves/' in k])==36
        for k in files:
            with z.open(k) as fp:assert not fp.read(100).startswith(b'version https://git-lfs')
        z.extractall(td)
        res=subprocess.run([sys.executable,'-I','-B','scripts/recompute.py','--forward'],cwd=td,text=True,encoding='utf8',capture_output=True)
        print(res.stdout,res.stderr,flush=True)
        assert res.returncode==0
    tmp.replace(dest)
    record=dict(archive=dest.name,sha256=sha(dest),bytes=dest.stat().st_size,files=len(files)+1,csv_curve_parts=36,ignored_relative_paths=check.stdout.splitlines(),torch_replay=res.stdout.strip(),zip_crc='PASS',status='PASS')
    write(out/'package_check.json',record)
    print(record)
if __name__=='__main__':package()
