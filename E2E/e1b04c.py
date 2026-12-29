"""04C only. No real jobs except the explicitly guarded run action."""
import sys,os,argparse,re,subprocess,traceback
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
sys.dont_write_bytecode=True
for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(root/'tmp')
os.environ.update(MPLCONFIGDIR=str(root/'.cache/mpl'),NUMBA_CACHE_DIR=str(root/'.cache/numba'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')

def main():
    from e2e.e1b04c.common import STAGES,now,uuid,verify_stage,parent_inputs,read,sha,check,CFG,DOC,verify
    import importlib
    if not __debug__:raise RuntimeError('Use normal Python')
    tasks=dict(init='audit.audit',replay='audit.replay',optimize='optimizer.optimize',plan='paths.plan',
        preflight='bridge.preflight',run='bridge.batch',evaluate='evaluation.evaluate',analyze='diagnostics.analyze',
        validate='validation.validate',report='report.report',verify='')
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('action',choices=tasks)
    p.add_argument('--run')
    p.add_argument('--execute',action='store_true')
    x=p.parse_args()
    if x.execute!=(x.action=='run'):p.error('only run --execute')
    if x.action=='init':
        if x.run:p.error('ID assigned by init')
        r=root/'runs/e1b04c'/('E1B04C_'+now()[:15]+'Z_'+uuid.uuid4().hex[:5])
        r.mkdir(parents=True)
    else:
        if not re.fullmatch(r'E1B04C_[0-9]{8}T[0-9]{6}Z_[a-f0-9]{5}',x.run or ''):p.error('ID required')
        r=root/'runs/e1b04c'/x.run
    print(r.name,flush=True)
    def log(k,t):
        with (r/k).open('a',encoding='utf8') as f:f.write(now()+' '+t+'\n')
    log('commands.log',subprocess.list2cmdline([sys.executable,*sys.argv]))
    try:
        i=list(tasks).index(x.action)
        for name in STAGES[:i]:verify_stage(r,name)
        if i:
            for k,h in read(r/'manifest/inputs.json').items():check(root.parent/k,h)
        if x.action in ('init','replay','preflight','run','evaluate','validate','verify'):parent_inputs()
        if x.action=='verify':
            v=root/'review/e1b04c'/r.name
            verify(v)
            subprocess.run([sys.executable,'-B',str(v/'recompute.py')],check=True)
        else:
            module,fn=tasks[x.action].split('.')
            getattr(importlib.import_module('e2e.e1b04c.'+module),fn)(r)
        log('commands.log','completed '+x.action)
    except BaseException:
        log('errors.log',traceback.format_exc())
        raise
if __name__=='__main__':main()

