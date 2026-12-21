import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forward import forward_rc
x = [2.07e-06, 9.100000000000001e-08, 419.419331258856, 1516.3799041407192, 1.3676673196684906e-14, 0.0005446757409686971, 304.8341776601267, 3.114916473368291e-14]
print(forward_rc(x, [1e5, 1.25e9, 1e10, 4e10, 1e11]))
