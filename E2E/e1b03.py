from pathlib import Path
import os,sys
root=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(root/'src'))
for k in ['TMP','TEMP','TMPDIR']:os.environ[k]=str(root/'tmp')
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(root/'.cache/mpl'),NUMBA_CACHE_DIR=str(root/'.cache/numba'))
if __name__=='__main__':
    if 'A' in sys.argv and (root.parent/'demo/.venv/Lib/site-packages/torch').exists():
        import numpy
        sys.path.insert(0,str(root.parent/'demo/.venv/Lib/site-packages'))
        import torch
        sys.path.pop(0)
    from e2e.e1b03.manage import main
    main()

