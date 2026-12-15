from pathlib import Path
import hashlib,sys,subprocess,json,platform,importlib.metadata as md,datetime
root=Path(__file__).resolve().parents[2]
out=root/'demo/reports/independent_audit'
out.mkdir(exist_ok=True,parents=True)
def git(*args):
    return subprocess.check_output(['git',*args],cwd=root).decode('utf8')
d=dict(time=datetime.datetime.now().astimezone().isoformat(),cwd=str(Path.cwd()),python=sys.version,executable=sys.executable,os=platform.platform(),versions={p.name:p.version for p in md.distributions()},commit=git('rev-parse','HEAD'),status=git('status','--short'),files={})
for dirname in ['falcon_code','Inverse-main','demo']:
    for p in (root/dirname).rglob('*'):
        rel=p.relative_to(root).as_posix()
        if p.name.startswith("~$") or not p.is_file() or rel.startswith(('demo/.venv/','demo/audit/','demo/reports/independent_audit/')):continue
        with p.open('rb') as f:d['files'][rel]=[p.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest()]
if sys.argv[1]=='after':
    a=json.loads((out/'before.json').read_text())
    print({k:a[k]==d[k] for k in ('commit','status','files')})
    print([k for k in a['files'].keys()|d['files'].keys() if a['files'].get(k)!=d['files'].get(k)][:20])
print(len(d['files']),sum(x[0] for x in d['files'].values()))
with (out/(sys.argv[1]+'.json')).open('x',encoding='utf8') as f:json.dump(d,f,indent=1)
