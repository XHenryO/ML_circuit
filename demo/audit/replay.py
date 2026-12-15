"""Rebuild only in a newly allocated scratch directory. Run with -B."""
import os, sys, json, subprocess, tempfile, shutil, hashlib, time
from pathlib import Path
A=Path(__file__).resolve().parent
D=A.parent
dest=D/'reports/independent_audit/runtime_tests.json'
if dest.exists():dest=A/('replay-%d.json'%time.time_ns())
log=[]
def run(cwd,*args):
    cmd=[sys.executable,'-B','-X','utf8',*map(str,args)]
    t=time.monotonic()
    p=subprocess.run(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
    log.append(dict(command=cmd,cwd=str(cwd),seconds=time.monotonic()-t,exit=p.returncode,stdout=p.stdout[-2500:]))
    print(p.returncode,p.stdout[-500:],flush=True)
    p.check_returncode()
try:
    with tempfile.TemporaryDirectory(dir=A,prefix='isolated-') as tmp:
        base=Path(tmp)
        root=base/'portable/dataset'
        for cwd in [D.parent,D]:
            run(cwd,os.path.relpath(D/'prepare_dataset.py',cwd),'--source-root',os.path.relpath(D.parent/'Inverse-main',cwd),'--dataset-root',os.path.relpath(root,cwd))
        for name in ['models','utils','data_modules']:
            shutil.copytree(D/name,root.parent/name,ignore=shutil.ignore_patterns('__pycache__'))
        for f in [*D.glob('*.py'),D/'config.yaml']:shutil.copyfile(f,root.parent/f.name)
        run(base,'portable/preprocess.py','all','--dataset-root','portable/dataset')
        for step in ['splits','mlp','gnn']:
            run(base,'portable/preprocess.py',step)
        run(base,'-c',"""import sys,torch,numpy as np,joblib
from pathlib import Path
sys.path.insert(0,'portable')
import preprocess as p
ref=Path(sys.argv[1])
root=p.DATA
assert (root/'manifest.json').read_bytes()==(ref/'manifest.json').read_bytes()
for f in p.old.jread(root/'manifest.json')['files']:
    assert p.old.sha(root/f)==p.old.sha(ref/f),f
for f in ['splits.csv','data_splits.npz']:
    assert p.old.sha(root/f)==p.old.sha(ref/f)
for kind in ['mlp','gnn']:
    a,s,m=p.load_bundle(kind)
    b,r,n=p.load_bundle(kind,ref)
    for k in m:
        if k!='files':assert m[k]==n[k]
    for x,y in zip(s,r,strict=True):
        for key in ('mean_','var_','scale_','n_samples_seen_','n_features_in_'):
            assert np.array_equal(getattr(x,key),getattr(y,key))
    for part in a:
        if kind=='mlp':
            assert all(torch.equal(x,y) and i==j for (x,i),(y,j) in zip(a[part],b[part],strict=True))
        else:
            x,y=a[part],b[part]
            assert np.array_equal(x.indices,y.indices) and torch.equal(x.normalized,y.normalized)
            x,y=x.base_dataset,y.base_dataset
            assert x.records==y.records and torch.equal(x.targets,y.targets) and x.param_templates==y.param_templates
            for t in x.params:
                assert x.params[t][0]==y.params[t][0] and torch.equal(x.params[t][1],y.params[t][1])
                assert x.graphs[t][2]==y.graphs[t][2] and all(torch.equal(u,v) for u,v in zip(x.graphs[t][:2],y.graphs[t][:2]))
    print(kind,'all split contents equal')
for kind in ['mlp','gnn']:
    cfg=p.yaml.safe_load((root.parent/'config.yaml').read_text())
    cfg[kind]['points']=400
    for fn in [lambda:p.load_bundle(kind,root,cfg),lambda:p.build(root,kind,cfg)]:
        try:fn()
        except ValueError as e:print('expected',e)
        else:raise AssertionError
    # substitute in memory a different file digest when testing the guard
    real=p.old.sha
    p.old.sha=lambda f: 'changed' if str(f).endswith('.pkl') else real(f)
    try:p.load_bundle(kind)
    except ValueError as e:print('expected',e)
    else:raise AssertionError
    finally:p.old.sha=real
""",D/'dataset')
finally:
    with dest.open('x',encoding='utf8') as f:json.dump(log,f,indent=2)
