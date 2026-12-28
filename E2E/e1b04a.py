"""E1-B-04A local, offline entry point. No Cadence command is reachable here."""
import sys,os
from pathlib import Path
root=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(root/'src'))
for key in ('TEMP','TMP','TMPDIR'):os.environ[key]=str(root/'tmp')
os.environ.update(NUMBA_CACHE_DIR=str(root/'.cache/numba'),MPLCONFIGDIR=str(root/'.cache/mpl'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
if __name__=='__main__':
    from e2e.e1b04a.manage import main
    main()
