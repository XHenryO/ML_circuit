import sys,os
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from common2 import *
def main():
    assert __debug__
    if sys.flags.optimize:raise ValueError('run with assertions enabled')
    T.use_deterministic_algorithms(True)
    action=sys.argv[1]
    if len(sys.argv)<3:
        assert action in ['audit','all']
        R=HOME/'runs'/datetime.now(timezone.utc).strftime('scale_%Y%m%dT%H%M%S_%fZ')
        R.mkdir()
    else:
        name=sys.argv[2]
        assert name.startswith('scale_') and Path(name).name==name
        R=HOME/'runs'/name
    print(R.name,flush=True)
    import importlib
    for k,mod,fn in [('audit','audit2','audit2'),('baseline','baseline2','regress'),('fit','train2','fit'),('score','score2','score'),('stats','stats2','summarize'),('models','export2','export'),('plots','plots2','plot'),('report','report2','report'),('verify','finish2','finish')]:
        if action in ['all',k]:
            with (R/'commands.log').open('a',encoding='utf8') as f:print(now(),sys.executable,sys.argv,'stage',k,file=f)
            getattr(importlib.import_module(mod),fn)(R)
if __name__=='__main__':main()
