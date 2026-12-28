from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
sys.dont_write_bytecode=True
for key in ['TMP','TEMP','TMPDIR']:os.environ[key]=str(ROOT/'tmp')
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'.cache/mpl'),NUMBA_CACHE_DIR=str(ROOT/'.cache/numba'))
if 'A' in sys.argv and (ROOT.parent/'demo/.venv/Lib/site-packages/torch').is_dir():
    import numpy
    sys.path.insert(0,str(ROOT.parent/'demo/.venv/Lib/site-packages'))
    import torch
    sys.path.pop(0)
from e2e.physical.store import start,verify,where,read
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['audit','smoke','formal','review','verify','post'])
    p.add_argument('target',nargs='?')
    p.add_argument('--parent')
    p.add_argument('--a')
    p.add_argument('--workers',type=int,default=8)
    arg=p.parse_args()
    if arg.mode=='audit':
        from e2e.physical.audit import audit
        audit()
    elif arg.mode=='verify':
        verify(where(arg.target))
        if where(arg.target,'review').exists():verify(where(arg.target,'review'))
        print('PASS',arg.target)
    elif arg.mode in ['review','post']:
        from e2e.physical.publish import publish
        publish(arg.target,arg.mode)
    elif arg.target=='A':
        from e2e.physical.stage_a import experiment
        start('A',experiment,arg.mode,arg.parent)
    elif arg.target=='B':
        from e2e.physical.stage_b import experiment
        verify(where(arg.a))
        gate=read(where(arg.a)/'run_manifest.json')
        assert gate['status']=='completed' and gate['gate'] and gate['profile']==arg.mode
        start('B',lambda o,r:experiment(o,r,arg.workers),arg.mode,arg.parent,arg.a)
    else:p.error('specify A or B')

