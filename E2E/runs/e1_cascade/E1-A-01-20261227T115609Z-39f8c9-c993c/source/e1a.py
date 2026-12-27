from pathlib import Path
import os
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root/'src'))
(root/'tmp').mkdir(exist_ok=True)
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[k] = '1'
os.environ.update(MPLCONFIGDIR=str(root/'.cache/mpl'), MPLBACKEND='Agg',
                  TMP=str(root/'tmp'), TEMP=str(root/'tmp'), TMPDIR=str(root/'tmp'))
if __name__ == '__main__':
    from e2e.cascade.runner import main
    main()
