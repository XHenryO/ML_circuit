"""Execute a new immutable measurement or complete its analysis."""
import sys,os
from pathlib import Path
sys.dont_write_bytecode=True
E=Path(__file__).resolve().parent
sys.path[:0]=[str(E/k) for k in ['src','tests']]
from measure import *
from checks import check
import shutil,subprocess,platform
def sources():
    return {p.relative_to(E).as_posix():sha(p) for p in [E/'run.py',*E.glob('src/*.py'),*E.glob('tests/*.py'),CFG]}
def measure():
    tick=perf_counter()
    name=datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    R=E/'runs'/name
    R.mkdir()
    print(name,flush=True)
    T.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    assert __debug__ and cfg['basis_hz']==1e10 and cfg['device']=='cpu'
    shutil.copyfile(CFG,R/CFG.name)
    m=dict(run_id=name,start=now(),seed=cfg['seed'],commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=E,text=True).strip(),python=sys.version,torch=T.__version__,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform(),gpu=T.cuda.get_device_name() if T.cuda.is_available() else None,source=sources())
    save(R/'start.json',m)
    m.update(audit())
    save(R/'inputs.json',m)
    checks=[];grad=[]
    for t in REG:
        c,g=check(t)
        checks.append(c);grad.extend(g)
    table(R/'pilot.csv',checks)
    table(R/'gradient_validation.csv',grad)
    save(R/'pilot_pass.json',dict(at=now(),status='PASS'))
    for t in REG:evaluate(t,R)
    assert all(sha(REPO/k)==v for k,v in m['files'].items())
    m.update(end=now(),seconds=perf_counter()-tick,states=20000,points=24020000,measurement='PASS',outputs={q.relative_to(R).as_posix():sha(q) for q in R.rglob('*') if q.is_file()})
    save(R/'measurement.json',m)
    print('PASS',name,m['seconds'],flush=True)
    return name
if __name__=='__main__':
    if sys.flags.optimize:raise RuntimeError('Do not use -O')
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    if mode in ('all','measure'):name=measure()
    elif mode=='review':name=sys.argv[2]
    else:raise ValueError('all | measure | review RUN_ID')
    if mode!='measure':
        from review import finish
        finish(name)
