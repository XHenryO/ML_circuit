"""All filters operate on a causal sample grid, in Hz and seconds."""
from dataclasses import dataclass
import numpy as np
from scipy import signal

@dataclass
class Block:
    b: np.ndarray
    a: np.ndarray
    fs: float
    delay_samples: int = 0
    units: str = 'normalized / normalized'
    time_origin: str = 'left edge, t=n/Fs'

    def apply(self, x, chunk=0):
        if not chunk:
            return signal.lfilter(self.b, self.a, x)
        y = np.empty(len(x), float)
        state = np.zeros(max(len(self.a), len(self.b))-1)
        for i in range(0, len(x), chunk):
            y[i:i+chunk], state = signal.lfilter(self.b, self.a, x[i:i+chunk], zi=state)
        return y

    def response(self, hz):
        if np.max(hz) > self.fs/2:
            raise ValueError("above Nyquist")
        return signal.freqz(self.b, self.a, worN=hz, fs=self.fs)[1]


def simple(fs, delay=0, gain=1.):
    if gain == 0 or delay < 0:
        raise ValueError("need nonzero gain and causal delay")
    return Block(np.r_[np.zeros(delay), gain], np.ones(1), fs, delay)


def analog(hz, fc):
    z = 1j*np.asarray(hz)/fc
    return 1/(1 + np.sqrt(2)*z + z*z)


def lowpass(fs, fc, inverse_fc=None):
    # Dimensionless time tau=2*pi*fc*t improves conditioning. Optional ratio Hfc/Hinv.
    num = [1.] if inverse_fc is None else [(fc/inverse_fc)**2, np.sqrt(2)*fc/inverse_fc, 1.]
    b, a, _ = signal.cont2discrete((num, [1., np.sqrt(2), 1.]), 2*np.pi*fc/fs, method='zoh')
    return Block(b[0], a, fs)


def fir_response(w, hz, fs):
    if np.max(hz) > fs/2:
        raise ValueError('above Nyquist')
    return np.exp(-2j*np.pi*np.outer(hz/fs, np.arange(len(w)))) @ w


def filter_fir(x, w, chunk=0):
    if len(w) == 1:
        return x*w[0]
    return Block(w, np.ones(1), 1.).apply(x, chunk)


def db(x):
    with np.errstate(divide='ignore'):
        return 20*np.log10(np.abs(x))
