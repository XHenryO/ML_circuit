"""Offline only, no simulation or training actions."""
import sys,os,argparse,re,traceback,subprocess,importlib
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
sys.dont_write_bytecode=True
for k in ['TEMP','TMP','TMPDIR']:os.environ[k]=str(root/'tmp')
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(root/'.cache/mpl'),NUMBA_CACHE_DIR=str(root/'.cache/numba'))
def main():
    from e2e.e1b06a.common import now,uuid,STAGES,verify_stage,verify,check_inputs,read,check
    if not __debug__:raise ValueError('Assertions required')
    tasks=dict(init='audit',baseline='baseline',analytic='evaluate',mc='monte',analysis='analysis',validation='validation',report='report',verify='')
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('action',choices=tasks)
    p.add_argument('--run')
    x=p.parse_args()
    if x.action=='init':
        if x.run:p.error('init assigns a fresh ID')
        r=root/'runs/e1b06a'/('E1B06A_'+now()[:15]+'Z_'+uuid.uuid4().hex[:5])
        r.mkdir(parents=True)
    else:
        if not re.fullmatch('E1B06A_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{5}',x.run or ''):p.error('specify run ID')
        r=root/'runs/e1b06a'/x.run
    print(r.name,flush=True)
    def log(file,line):
        with (r/file).open('a',encoding='utf8') as f:f.write(now()+' '+line+'\n')
    log('commands.log',subprocess.list2cmdline([sys.executable,'-B',*sys.argv]))
    try:
        i=list(tasks).index(x.action)
        for name in STAGES[:i]:verify_stage(r,name)
        if i:check_inputs(r)
        if x.action=='verify':
            v=root/'review/e1b06a'/r.name
            verify(v)
            for row in read(r/'review_receipt.json')['files']:check(v/row['path'],row['sha256'])
            subprocess.run([sys.executable,'-B',str(v/'recompute.py')],check=True)
        else:getattr(importlib.import_module('e2e.e1b06a.'+tasks[x.action]),x.action)(r)
        log('commands.log','completed '+x.action)
    except BaseException:
        log('errors.log',traceback.format_exc())
        raise
if __name__=='__main__':main()

