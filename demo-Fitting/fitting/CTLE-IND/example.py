import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forward import forward_ind
x = [3.6e-07, 6.2e-08, 142.42673833389097, 671.0368270549391, 1.8217892403275265e-13, 0.0005862617360659899, 3.3337627317223847e-09]
print(forward_ind(x, [1e5, 1.25e9, 1e10, 4e10, 1e11]))
