"""E1-B-04B. Only run --execute can request a simulation."""
import sys,os,argparse,re,traceback,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(root/'src'))
for key in ('TEMP','TMP','TMPDIR'):os.environ[key]=str(root/'tmp')
os.environ.update(NUMBA_CACHE_DIR=str(root/'.cache/numba'),MPLCONFIGDIR=str(root/'.cache/mpl'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')

def main():
    from e2e.e1b04b.common import now,uuid,verify_stage,read,check,SKILL,verify
    if not __debug__:raise RuntimeError('Use normal Python')
    p=argparse.ArgumentParser(allow_abbrev=False)
    actions=['init','optimize','plan','preflight','run','evaluate','report','verify']
    p.add_argument('action',choices=actions)
    p.add_argument('--run')
    p.add_argument('--execute',action='store_true')
    x=p.parse_args()
    if x.execute!=(x.action=='run'):p.error('run requires --execute exclusively')
    base=root/'runs/e1b04b'
    if x.action=='init':
        if x.run:p.error('init assigns new ID')
        r=base/('E1B04B_'+now()[:15]+'Z_'+uuid.uuid4().hex[:5])
        r.mkdir(parents=True)
    else:
        if not re.fullmatch('E1B04B_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{5}',x.run or ''):p.error('--run required')
        r=base/x.run
    print(r.name,flush=True)
    def log(name,data):
        with (r/name).open('a',encoding='utf8') as f:f.write(now()+' '+data+'\n')
    log('commands.log',subprocess.list2cmdline([sys.executable]+sys.argv))
    try:
        for d in ['manifest','trajectories','checkpoints','preflight','returns','evaluation'][:actions.index(x.action)]:
            verify_stage(r,d)
        if x.action!='init':
            inverse=root.parent/'Inverse-main'
            release_paths=set(read(inverse/'infra/E1-INFRA-03/configs/release.json')['source'].values())
            for k,h in read(r/'manifest/inputs.json').items():
                check((inverse if k in release_paths else root.parent)/k,h)
            for k,h in read(r/'manifest/environment.json')['skill_sha256'].items():check(SKILL/k,h)
        if x.action=='init':from e2e.e1b04b.audit import audit as job
        elif x.action=='optimize':from e2e.e1b04b.optimizer import optimize as job
        elif x.action=='plan':from e2e.e1b04b.paths import plan as job
        elif x.action=='preflight':from e2e.e1b04b.bridge import preflight as job
        elif x.action=='run':from e2e.e1b04b.bridge import batch as job
        elif x.action=='evaluate':from e2e.e1b04b.evaluation import evaluate as job
        elif x.action=='report':from e2e.e1b04b.report import report as job
        else:
            v=root/'review/e1b04b'/r.name
            verify(v)
            subprocess.run([sys.executable,'-B',str(v/'recompute.py')],check=True)
            return
        job(r)
        log('commands.log','complete '+x.action)
    except BaseException:
        log('errors.log',traceback.format_exc())
        raise

if __name__=='__main__':main()
