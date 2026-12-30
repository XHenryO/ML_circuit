"""Offline by default. Only simulate --execute is allowed to submit."""
from pathlib import Path
import sys,os
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'src'))
sys.dont_write_bytecode=True
for key,value in dict(PYTHONPATH=base/'src',PYTHONUTF8=1,PYTHONDONTWRITEBYTECODE=1,TEMP=base/'tmp',TMP=base/'tmp',
        MPLCONFIGDIR=base/'.cache/mpl',NUMBA_CACHE_DIR=base/'.cache/numba',OPENBLAS_NUM_THREADS=1,
        OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,PYTEST_DISABLE_PLUGIN_AUTOLOAD=1).items():os.environ[key]=str(value)
if not __debug__:raise RuntimeError('Python -O is unsupported')
from e2e.e1b06c02a.main import main
if __name__=='__main__':main()

