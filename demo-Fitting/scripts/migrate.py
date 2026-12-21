from pathlib import Path
import hashlib,shutil,sys,os,csv,json,subprocess,re,collections
R=Path(__file__).resolve().parents[1]
os.chdir(R)
A=Path('archive/migration')
old=['demo-ModelC','demo-ModelC-Step2']
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dest(i,p):
    t='SD-CTLE' if not i else 'common'
    if i and p.parts[0] in ('CTLE-IND','CTLE-RC','CTLE-Path','summary'):
        t=p.parts[0];p=Path(*p.parts[1:])
    if '__pycache__' in p.parts:return None
    if p.name=='coefficients.json':return Path('models',t,p)
    if p.suffix in ['.py','.ps1','.txt'] and p.name not in ['archive_check.txt','all_sha256.txt']:return Path('fitting',t,p)
    if p.suffix in ['.md','.html','.png']:return Path('reports/forward',t,p)
    if p.suffix in ['.zip','.log','.txt']:return Path('archive',t,p)
    return Path('results/forward',t,p)
def prepare():
    ignored=set(subprocess.check_output(['git','ls-files','-oi','--exclude-standard','--',*old],cwd=R.parent,text=True).splitlines())
    rows=[];deps={};names=collections.defaultdict(set)
    for i,folder in enumerate(old):
        base=R.parent/folder
        checks={p:h for h,p in (r.split('  ',1) for r in (base/'all_sha256.txt').read_text().splitlines())}
        for p in sorted(base.rglob('*')):
            assert not p.is_symlink() and not p.is_junction()
            if not p.is_file():continue
            rel=p.relative_to(base);key=p.relative_to(R.parent).as_posix()
            out=dest(i,rel);h=sha(p)
            if rel.as_posix() in checks:assert checks.pop(rel.as_posix())==h,key
            names[p.name].add(h)
            rows.append([key,p.stat().st_size,h,str(out.as_posix()) if out else '', 'ignored' if key in ignored else 'untracked','retain' if out else 'drop_pyc'])
            if p.suffix in ['.py','.ps1']:
                src=p.read_text('utf-8-sig')
                deps[key]=[s.strip() for s in src.splitlines() if re.search(r'import |Path\(|\.\./|\.\.[\\]|demo-|\.(json|npz|csv|yaml|py|ps1)|__file__|chdir',s)]
        assert not checks,checks
    with open('migration_manifest.csv','x',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow('source bytes sha256 destination git action collision'.split())
        for row in rows:w.writerow(row+[len(names[Path(row[0]).name])>1])
    (A/'dependencies.json').write_text(json.dumps(deps,indent=1,ensure_ascii=False),'utf8')
    print('manifest',len(rows),sum(r[1] for r in rows),'ignored',len(ignored),flush=True)
    for src,_,h,out,*rest in rows:
        if not out:continue
        q=Path(out);q.parent.mkdir(parents=True,exist_ok=True)
        assert not q.exists(),out
        shutil.copy2(R.parent/src,q)
        assert sha(q)==h
    for part,file,marker in [('SD-CTLE','sd','def forward('),('common','three','@functools.lru_cache')]:
        src=Path('fitting',part,'forward.py').read_text('utf8')
        Path('models',file+'.py').write_text(src[:src.index(marker)],'utf8')
    reg={}
    for t,k,n in zip(['SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path'],[8,6,6,6],[68,91,91,168]):
        file=Path('models',t,'coefficients.json')
        c=json.loads(file.read_text())
        assert str(c['selected']).lstrip('C')==str(k)
        params=c['theta']['C8'] if k==8 else c['theta']
        assert len(params)==n
        reg[t]=dict(model='C'+str(k),count=n,order=c.get('order',c.get('inputs')),sha256=sha(file),engine='sd' if k==8 else 'three')
    Path('models/model_registry.json').write_text(json.dumps(reg,indent=2))
def check():
    rows=list(csv.DictReader(open('migration_manifest.csv')))
    srcs={r['source'] for r in rows}
    assert srcs=={p.relative_to(R.parent).as_posix() for b in old for p in (R.parent/b).rglob('*') if p.is_file()}
    for r in rows:
        assert sha(R.parent/r['source'])==r['sha256']
        if r['destination']:assert sha(r['destination'])==r['sha256']
    print('all sources unchanged, destinations verified',len(rows))
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    if sys.argv[1]=='check':check()

