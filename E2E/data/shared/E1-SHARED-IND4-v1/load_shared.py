"""Portable, read-only input loader. Python and NumPy only."""
from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(expected=None):
    path=ROOT/'checksums.sha256'
    if expected is not None and sha(path)!=expected:raise ValueError('dataset seal')
    for line in path.read_text('utf8').splitlines():
        h,name=line.split('  ',1)
        if sha(ROOT/name)!=h:raise ValueError(name)
    m=json.loads((ROOT/'manifest.json').read_text('utf8'))
    if m['id']!='E1-SHARED-IND4-v1':raise ValueError('wrong dataset')
    return m
def stream(seed):
    return tuple(np.load(ROOT/f'{seed}_{key}.npy',mmap_mode='r',allow_pickle=False) for key in ('bits','symbols','white'))
def channel(n):
    return {key:np.load(ROOT/f'{n}_{key}.npy',mmap_mode='r',allow_pickle=False)
            for key in ('frequency_hz','butterworth','p2_band','p2_signal','p2_noise')}
if __name__=='__main__':
    print(verify()['id'],'PASS',sha(ROOT/'checksums.sha256'))

