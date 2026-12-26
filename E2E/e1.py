"""Run from any working directory with python /path/to/E2E/e1.py."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', MPLCONFIGDIR=str(ROOT / '.cache/mpl'),
                  MPLBACKEND='Agg', TMP=str(ROOT / 'tmp'), TEMP=str(ROOT / 'tmp'), TMPDIR=str(ROOT / 'tmp'))
(ROOT / 'tmp').mkdir(exist_ok=True)
if __name__ == '__main__':
    from e2e.cli import main
    main()
