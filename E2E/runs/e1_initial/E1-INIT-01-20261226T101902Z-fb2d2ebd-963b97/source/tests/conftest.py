import os
from pathlib import Path
root = Path(__file__).resolve().parents[1]
(root/'tmp').mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(root/'tmp'),TEMP=str(root/'tmp'),TMP=str(root/'tmp'),
                  MPLCONFIGDIR=str(root/'.cache/mpl'),OPENBLAS_NUM_THREADS='1')
