"""Local only. Each stage is atomically sealed, with immutable inputs and prior code."""
import os,sys,time
from pathlib import Path
t0=time.perf_counter()
root=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
for k,v in [('NUMBA_CACHE_DIR','.cache/numba'),('MPLCONFIGDIR','.cache/mpl'),('TEMP','tmp'),('TMP','tmp')]:
    (root/v).mkdir(exist_ok=True,parents=True);os.environ[k]=str(root/v)
sys.path.insert(0,str(root/'src'))
os.environ.update(PYTHONPATH=sys.path[0],PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
sys.dont_write_bytecode=True
from e2e.e1b06c01.common import *
import argparse,traceback,importlib,re
order='init baseline hard soft fd gradients steps closed analysis report'.split()
def verify_stage(r,k):
    d=r/k
    check(d/'checksums.sha256',(r/(k+'.sha256')).read_text().strip());verify(d)
    for p,h in read(d/'source.json').items():check(ROOT/p,h)
    if k=='init':
        for p,h in read(d/'inputs.json').items():check(ROOT.parent/p,h)
    if k=='report':
        v=ROOT/'review'/CODE/r.name
        check(v/'checksums.sha256',read(d/'receipt.json')['sha']);verify(v)
def main():
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=order+['verify']);p.add_argument('--run');p.add_argument('--parent')
    args=p.parse_args();k=args.stage
    runs=ROOT/'runs'/CODE
    if k=='init':
        assert not args.run and (not args.parent or (re.fullmatch('E1B06C01_[0-9TZ]+_[a-f0-9]{6}',args.parent) and (runs/args.parent).is_dir()))
        r=runs/('E1B06C01_'+now()+'_'+uuid.uuid4().hex[:6]);r.mkdir(parents=True)
        write(r/'origin.json',dict(parent=args.parent,run_id=r.name,init_s=tick()-t0))
    else:
        assert re.fullmatch('E1B06C01_[0-9TZ]+_[a-f0-9]{6}',args.run)
        r=runs/args.run;assert r.is_dir()
    print(r.name,k,flush=True)
    with (r/'commands.log').open('a',encoding='utf8') as log:
        print(now(),sys.executable,*sys.argv,file=log,flush=True)
        try:
            for u in order:
                if u==k:break
                verify_stage(r,u)
            if k=='verify':
                from e2e.e1b06c01.report import validate
                validate(ROOT/'review'/CODE/r.name)
            else:
                assert not (r/k).exists()
                d=r/('pending_'+k+'_'+uuid.uuid4().hex[:6]);d.mkdir()
                initial=hashes(sourcefiles())
                mod=importlib.import_module('e2e.e1b06c01.'+k)
                start=tick();out=mod.run(r,d)
                elapsed=tick()-start
                used=[Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m,'__file__',None) and str(SRC) in str(m.__file__) and m.__file__.endswith('.py')]
                others=[CFG,ROOT/(CODE+'.py'),DOC/'protocol.md',*TESTS.glob('*.py')]
                paths=hashes(used+others if k!='report' else sourcefiles())
                assert all(initial[f]==h for f,h in paths.items())
                write(d/'source.json',paths)
                write(d/'status.json',dict(stage=k,completed=now(),seconds=elapsed,peak_MiB=peak(),startup=tick()-t0-elapsed,status=out or 'PASS'))
                seal(d);verify(d);d.rename(r/k)
                with (r/(k+'.sha256')).open('x') as f:f.write(sha(r/k/'checksums.sha256'))
                print(k,out or 'PASS',round(elapsed,2),'seconds')
            print(now(),'OK',k,file=log);print('OK',k)
        except Exception:
            traceback.print_exc(file=log);raise
if __name__=='__main__':main()
