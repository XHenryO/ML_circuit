from .common import *
from .recompute import run as independent
from .bridge import tests

def collect(r,v):
    for name in ('manifest','replay','trajectories','checkpoints','preflight','returns','evaluation','analysis'):
        for p in (r/name).iterdir():
            if not p.is_file() or p.name=='checksums.sha256':continue
            if name=='preflight' and p.name not in ['approved.json','health.json','pytest_preflight.log']:continue
            if name=='returns' and p.name not in ['ledger.json','final_health.json','jobs.json','evidence.json']:continue
            if name=='manifest' and p.name=='experiment_manifest.json':continue
            if p.suffix not in ['.md','.json','.csv','.log']:continue
            assert not (v/p.name).exists(),p
            shutil.copyfile(p,v/p.name)
    shutil.copytree(r/'evaluation/spectre_receipts',v/'spectre_receipts')
    shutil.copyfile(SRC/'recompute.py',v/'recompute.py')

def validate(r):
    with stage(r,'validation') as d:
        v=r/('raw_check_'+uuid.uuid4().hex[:8])
        v.mkdir()
        collect(r,v)
        result=independent(v,dict(historical_04B=R/'spectre/raw',new_04C=CR/'spectre/raw',new_05=r/'spectre/raw'))
        save(result,d/'independent_recheck.csv')
        write(d/'recheck.json',dict(script=sha(SRC/'recompute.py'),rows=len(result),maxima=result.filter(regex='_abs').max().to_dict()))
        os.environ['E1B04A_RUN']=B['prior']
        os.environ['CHECK_05_OUTPUT']='yes'
        tests(r,d,'final')

