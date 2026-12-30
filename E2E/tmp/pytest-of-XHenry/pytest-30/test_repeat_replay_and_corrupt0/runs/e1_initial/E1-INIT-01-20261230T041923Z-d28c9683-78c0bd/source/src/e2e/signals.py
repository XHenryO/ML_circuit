"""Deterministic recipes, one independent stream per seed/split/purpose."""
from dataclasses import dataclass
from itertools import islice
import hashlib
import numpy as np
from .channel import lowpass

GRAY = np.array([[0,0],[0,1],[1,1],[1,0]], np.uint8)
LEVELS = np.array([-3., -1., 1., 3.])
PRBS = {
    'prbs13q': dict(state='0000010101011', powers=[1,2,12,13], invert=False),
    'prbs31q': dict(state='1'*31, powers=[28,31], invert=True)
}
# IEEE 802.3 working group examples. See docs/math.md for pages and initialization.
EXAMPLES = {'prbs13q':'1031320220111130103121231210012102121023131112',
            'prbs31q':'22222222222222012222222222220002222222222201201222'}


def stream(name):
    p = PRBS[name]
    state = int(p['state'][::-1], 2)
    mask = sum(1 << (i-1) for i in p['powers'])
    limit = (1 << len(p['state'])) - 1
    while True:
        feedback = (state & mask).bit_count() & 1
        state = ((state << 1) | feedback) & limit
        yield feedback ^ p['invert']


def sequence(name, n, offset=0):
    if n <= 0 or offset < 0 or (name == 'prbs31q' and n >= 2**31-1):
        raise ValueError("invalid PRBS fragment")
    return np.fromiter(islice(stream(name), 2*offset, 2*(offset+n)), np.uint8, 2*n).reshape(n,2)


def pam(bits):
    return LEVELS[2*bits[:,0] + (bits[:,0] ^ bits[:,1])]


def nrz(x, sps, pulse='nrz'):
    if pulse != 'nrz':
        raise ValueError(pulse)
    return np.repeat(x, sps)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@dataclass
class Wave:
    bits: np.ndarray
    target: np.ndarray
    clean: np.ndarray
    rx: np.ndarray
    idx: np.ndarray


def generate(c, fc, snr, seed, pattern):
    g, s = c['guard'], c['sps']
    fs = c['rs_hz']*s
    lp = lowpass(fs, fc*1e9)
    is_iid = pattern == 'iid'
    splits = c['symbols'] if is_iid else {'test':c['patterns'][pattern][0]}
    recipe = dict(experiment_id=c['experiment_id'], generator=c['generator'], rs_hz=c['rs_hz'],
                  fs_hz=fs, pulse=c['pulse'], sps=s, guard=g, seed=seed, fc_ghz=fc, snr_ref_db=snr,
                  p_ref=c['p_ref'], pattern=pattern, rng='PCG64', partitions={},
                  units='bits, normalized amplitude, zero-based half-open UI', dtype='uint8 / float64')
    if not is_iid:
        recipe.update(prbs=dict(**PRBS[pattern], polynomial='1 + sum(x**powers)', shift='S0 to higher',
                          output='new S0 xor invert, first bit MSB', offset_ui=c['patterns'][pattern][1]))
    waves = {}
    for split,n in splits.items():
        tag = ['train','val','test','prbs13q','prbs31q'].index(split if is_iid else pattern)
        bs, ns = map(int, np.random.SeedSequence([seed,tag]).generate_state(2, dtype=np.uint64))
        bits = np.random.default_rng(bs).integers(0,2,(n+2*g,2),dtype=np.uint8)
        if not is_iid:
            bits[g:g+n] = sequence(pattern,n,c['patterns'][pattern][1])
        x = pam(bits)
        clean = lp.apply(nrz(x,s,c['pulse']))
        noise = np.random.default_rng(ns).normal(0,np.sqrt(c['p_ref']*10**(-snr/10)),len(clean))
        rx = clean + noise
        waves[split] = Wave(bits[g:g+n], x[g:g+n], clean, rx, (g+np.arange(n))*s)
        recipe['partitions'][split] = dict(bits_seed=bs,noise_seed=ns,bits_shape=list(bits.shape),
                wave_shape=list(rx.shape), valid_ui=[g,g+n], bits_sha=digest(bits),noise_sha=digest(noise),
                rx_sha=digest(rx), sample=rx[g*s:g*s+8].tolist())
    return waves, recipe
