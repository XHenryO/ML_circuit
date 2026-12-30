"""E1-B-06C-03-PILOT. Local model and receiver only."""
from pathlib import Path
import os,sys,argparse
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'src'))
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Python -O not supported')
for key,value in dict(PYTHONPATH=base/'src',PYTHONUTF8=1,PYTHONDONTWRITEBYTECODE=1,TEMP=base/'tmp',TMP=base/'tmp',
        MPLCONFIGDIR=base/'.cache/mpl',NUMBA_CACHE_DIR=base/'.cache/numba',OPENBLAS_NUM_THREADS=1,
        OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,PYTEST_DISABLE_PLUGIN_AUTOLOAD=1).items():os.environ[key]=str(value)
from e2e.e1b06c03pilot.common import *
import re,traceback,importlib
STAGES={'prepare':'shared_inputs','train':'optimize','ends':'evaluate','middle':'evaluate','analysis':'analysis','report':'report'}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=[*STAGES,'verify'])
    p.add_argument('--run');p.add_argument('--parent')
    z=p.parse_args();name=z.stage
    if name=='prepare':
        need(not z.run,'new run only')
        if z.parent:need((RUNS/z.parent/'run.json').is_file(),'parent')
        r=RUNS/('E1B06C03PILOT_'+now()+'_'+uuid.uuid4().hex[:6])
        r.mkdir(parents=True);print(r.name,flush=True)
        pin={k:h for k,h in source_map().items() if Path(k).name in ['protocol.md','common.py','shared_inputs.py','formal.json','shared.md','load_shared.py','e1b06c03pilot.py']}
        write(r/'run.json',dict(run_id=r.name,utc=now(),parent=z.parent,pinned=pin,config=P,python=sys.version,numpy=np.__version__,torch=torch.__version__))
    else:
        need(z.run and re.fullmatch(r'E1B06C03PILOT_\d{8}T\d{6}Z_[0-9a-f]{6}',z.run),'explicit --run')
        r=RUNS/z.run;check_core(r)
    with (r/'commands.log').open('a',encoding='utf8') as log:
        print(now(),sys.argv,file=log,flush=True)
        try:
            for key in STAGES:
                if key==name:break
                locked(r,key)
                for k,h in read(r/key/'sources.json').items():check(ROOT/k,h)
            if name=='verify':
                verify(REPORTS/r.name);check(REPORTS/r.name/'checksums.sha256',read(r/'report/review.json')['sha256'])
                print('All seals PASS',r.name);return
            if (r/name).exists():locked(r,name);print('Verified',name);return
            d=r/('tmp_'+name+'_'+uuid.uuid4().hex[:6]);d.mkdir()
            write(d/'sources.json',source_map())
            start=tick()
            module=importlib.import_module('e2e.'+CODE+'.'+STAGES[name])
            getattr(module,name)(r,d)
            write(d/'time.json',dict(utc=now(),seconds=tick()-start,peak_MiB=peak()))
            seal(d);verify(d);d.rename(r/name)
            write(r/(name+'.seal.json'),dict(run_id=r.name,stage=name,sha256=sha(r/name/'checksums.sha256')))
            print('PASS',name,r.name,flush=True)
        except BaseException:
            traceback.print_exc(file=log);raise
if __name__=='__main__':main()

