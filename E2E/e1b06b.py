"""Stage runner. Historical data are never opened for writing."""
from pathlib import Path
import sys,os,importlib,argparse,traceback,re
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
sys.dont_write_bytecode=True
for key in ['TEMP','TMP','TMPDIR']:os.environ[key]=str(root/'tmp')
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONPATH=str(root/'src'),MPLCONFIGDIR=str(root/'.cache/mpl'),NUMBA_CACHE_DIR=str(root/'.cache/numba'))
from e2e.e1b06b.common import *
steps='audit plan baseline phase build develop freeze acquisition frequency noisy matrix analysis validation report verify'.split()
modules='audit protocol baseline receiver tests development development simulation simulation simulation simulation analysis validation report verify'.split()
def run():
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['init',*steps[1:]])
    p.add_argument('--run');p.add_argument('--parent')
    args=p.parse_args()
    if not __debug__:raise ValueError('Assertions required')
    if args.action=='init':
        if args.run:p.error('init assigns ID')
        rid='E1B06B_'+now()+'_'+uuid.uuid4().hex[:5]
        k=0
    else:rid=args.run;k=steps.index(args.action)
    if not re.fullmatch('E1B06B_[0-9]{8}T[0-9]{6}Z_[a-f0-9]{5}',rid or ''):p.error('run id')
    r=root/'runs/e1b06b'/rid
    if k==0:
        r.mkdir(parents=True)
        write(r/'origin.json',dict(run_id=rid,parent=args.parent))
    print(rid,args.action,flush=True)
    def log(s):
        with (r/'commands.log').open('a',encoding='utf8') as f:f.write(now()+' '+s+'\n')
    log(subprocess.list2cmdline([sys.executable,'-B',*sys.argv]))
    try:
        for s in steps[:min(k,13)]:
            check(r/s/'checksums.sha256',(r/(s+'.sha256')).read_text().strip())
            verify(r/s)
            for key,h in read(r/s/'code.json').items():check(root/key,h)
        if k:
            for key,h in read(r/'audit/inputs.json').items():check(root.parent/key,h)
        dest=r/steps[k] if k<13 else root/'review/e1b06b'/rid
        if k==14:
            for key,h in read(r/'review_receipt.json')['files'].items():check(dest/key,h)
            verify(dest)
            for key,h in read(dest/'code.json').items():check(root/key,h)
            subprocess.run([sys.executable,'-B',str(dest/'recompute.py')],check=True)
        else:
            if dest.exists():raise FileExistsError(dest)
            tmp=r/('pending_'+steps[k]+'_'+uuid.uuid4().hex[:5]);tmp.mkdir()
            write(tmp/'code.json',sources())
            mod=importlib.import_module('e2e.e1b06b.'+modules[k])
            getattr(mod,steps[k])(r,tmp)
            for key,h in read(tmp/'code.json').items():check(root/key,h)
            seal(tmp);verify(tmp)
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp.rename(dest)
            if k<13:txt(r/(steps[k]+'.sha256'),sha(dest/'checksums.sha256'))
            else:write(r/'review_receipt.json',dict(run_id=rid,files={p.relative_to(dest).as_posix():sha(p) for p in files(dest)}))
        log('completed '+steps[k]);print('OK',steps[k],flush=True)
    except BaseException:
        log(traceback.format_exc());raise
if __name__=='__main__':run()

