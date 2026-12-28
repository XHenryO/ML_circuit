import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.dont_write_bytecode=True
from datetime import datetime,timezone
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/d) for d in ('src','tests')]
from base01 import *
def main():
    if not __debug__:raise RuntimeError('requires assertions')
    T.use_deterministic_algorithms(True)
    stage=sys.argv[1]
    if stage in ['audit','all']:
        name=datetime.now(timezone.utc).strftime('mc_%Y%m%dT%H%M%S_%fZ')
        R=ROOT/'runs'/name
        R.mkdir()
        print(name,flush=True)
    else:
        name=sys.argv[2]
        assert name.startswith('mc_') and Path(name).name==name
        R=ROOT/'runs'/name
    for k in ['audit','smoke','train','score','publish']:
        if stage not in [k,'all']:continue
        with (R/'commands.log').open('a',encoding='utf8') as f:print(now(),k,sys.executable,sys.argv,file=f)
        if k=='audit':baseline(R)
        elif k=='smoke':
            from checks01 import smoke
            smoke(R)
        elif k=='train':
            from fit01 import fit
            fit(R)
        elif k=='score':
            from score01 import score
            score(R)
        else:
            from publish01 import publish
            publish(R)
if __name__=='__main__':main()
