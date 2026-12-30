"""Offline single-run pilot. No service endpoints."""
from pathlib import Path
import os,sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
sys.dont_write_bytecode=True
os.environ.update(MPLCONFIGDIR=str(root/'.cache/mpl'),NUMBA_CACHE_DIR=str(root/'.cache/numba'),TEMP=str(root/'tmp'),TMP=str(root/'tmp'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from e2e.e1a02.common import *
import argparse,traceback,importlib,re
def command():
    if not __debug__:raise RuntimeError('requires assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--run');p.add_argument('--until',choices=STAGES,default=STAGES[-1])
    p.add_argument('--verify',action='store_true')
    x=p.parse_args()
    if x.run:assert re.fullmatch('E1A02_[0-9]{8}T[0-9]{6}Z_[a-f0-9]{6}',x.run)
    r=ROOT/'runs/e1a02'/(x.run or ('E1A02_'+now()+'_'+uuid.uuid4().hex[:6]))
    print(r,flush=True)
    if not x.run:
        r.mkdir(parents=True)
        write(r/'experiment_manifest.json',dict(run_id=r.name,created=now(),config_sha=sha(CFG),git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),inputs=Q['dataset_sha'],route2=Q['route2'],stages=STAGES))
    check(CFG,read(r/'experiment_manifest.json')['config_sha'])
    validate_input()
    def log(s):
        with (r/'history.log').open('a',encoding='utf8') as f:f.write(now()+' '+s+'\n')
    log(subprocess.list2cmdline([sys.executable,'-B',*sys.argv]))
    if x.verify:
        verify(r)
        for n,h in read(r/'input_manifest.json')['source_sha'].items():check(ROOT.parent/n,h)
        for k in STAGES:verify(location(r,k))
        v=ROOT/'review/e1a02'/r.name
        check(v/'checksums.sha256',read(r/'receipt.json')['sha256'])
        verify(v);subprocess.run([sys.executable,'-B',str(v/'recheck.py')],check=True)
        print('VERIFIED');return
    modules=['preflight','dynamic','free','target','fit',*['fit']*5,*['dynamic']*3,'analysis','figures','report']
    for k,mod in zip(STAGES,modules,strict=True):
        dest=location(r,k);part=r/(k+'.json')
        if dest.exists():
            check(dest/'checksums.sha256',read(part)['sha256']);verify(dest)
            if k=='00_preflight':
                for n,h in read(dest/'input_manifest.json')['source_sha'].items():check(ROOT.parent/n,h)
        else:
            t=tick()
            tmp=r/(k+'_work_'+uuid.uuid4().hex[:6]);tmp.mkdir()
            log('start '+k);write(r/'status.json',dict(stage=k,state='running',start=now()))
            try:
                module=importlib.import_module('e2e.e1a02.'+mod)
                module.run(r,tmp) if k=='00_preflight' else module.run(r,tmp,k)
                seal(tmp);verify(tmp)
                dest.parent.mkdir(exist_ok=True)
                write(part,dict(stage=k,sha256=sha(tmp/'checksums.sha256'),seconds=tick()-t,utc=now(),source=hashes([*SRC.glob('*.py'),CFG,Path(__file__).resolve()])))
                tmp.rename(dest)
                log(f'done {k} {tick()-t:.3f}s')
                write(r/'status.json',dict(stage=k,state='complete',utc=now()))
                print(k,round(tick()-t,2),'s',flush=True)
            except BaseException:
                log(traceback.format_exc())
                write(r/'status.json',dict(stage=k,state='interrupted',utc=now()))
                raise
        if k==x.until:break
    if x.until==STAGES[-1]:
        from e2e.e1a02.report import publish
        publish(r)
if __name__=='__main__':command()

