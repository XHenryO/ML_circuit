import numpy as np
from .signals import GRAY, LEVELS

THRESHOLDS = [-2.,0.,2.]


def decode(samples):
    return GRAY[np.searchsorted(THRESHOLDS, samples, side='right')]


def errors(bits, y):
    return np.count_nonzero(decode(y) != bits, axis=1)


def calibrate(wave, filtered, sps, max_ui):
    # Validation-only affine regression, one global pair per candidate phase/delay.
    y = wave.target
    yc = y - y.mean()
    best = np.inf
    for delay in range(max_ui*sps+1):
        x = filtered[wave.idx+delay]
        xc = x - x.mean()
        norm = xc @ xc
        if norm == 0:
            continue
        a = (xc @ yc)/norm
        loss = np.mean((a*xc-yc)**2)
        if loss < best:
            best = loss
            result = dict(delay=delay, phase=delay%sps, integer_ui=delay//sps,
                          scale=float(a),bias=float(y.mean()-a*x.mean()), val_mse=float(best),
                          thresholds=THRESHOLDS, polarity=int(np.sign(a)))
    if not np.isfinite(best):
        raise ValueError("no finite calibration")
    return result


def predict(rx, idx, cal):
    return rx[idx+cal['delay']]*cal['scale'] + cal['bias']


def eye(y, idx, labels, s, thresholds, opts):
    # Adjacent symbols are never wrapped onto the same label.
    min_count, q = opts['eye_min'], opts['eye_q']
    phases = np.arange(-s,s+1)
    data = y[idx[:,None]+phases]
    traces = data[:opts['eye_traces']]
    sets = [data[labels==level] for level in LEVELS]
    if min(map(len,sets)) < min_count:
        return {'state':'insufficient'}, traces
    bounds = [np.quantile(group,[q,1-q],axis=0) for group in sets]
    result = {}
    for i,t in enumerate(thresholds):
        low, high = bounds[i][1], bounds[i+1][0]
        opened = (low < t) & (high > t)
        width = 0
        if opened[s]:
            left = right = s
            while left > 0 and opened[left-1]:
                left -= 1
            while right < 2*s and opened[right+1]:
                right += 1
            width = min(s,right-left+1)/s
        result['eh'+str(i+1)] = float(high[s]-low[s])
        result['ew'+str(i+1)] = width
    for key in ['eh','ew']:
        result[key+'_min'] = min(result[key+str(i)] for i in [1,2,3])
    result['state'] = 'closed' if not result['ew_min'] else 'open'
    return result, traces
