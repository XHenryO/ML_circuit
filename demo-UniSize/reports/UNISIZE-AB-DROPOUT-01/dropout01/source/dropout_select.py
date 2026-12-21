"""Deterministic two-objective epoch selection, no training dependencies."""

import numpy as np


def selections(h):
    z = h.z_mse.to_numpy()
    f = h.candidate_mean.to_numpy()
    if not np.isfinite(np.r_[z, f]).all():
        raise ValueError("invalid objectives")

    # Sort by primary, secondary and then epoch to resolve ties on the front.
    def pick(x, y, allowed):
        ii = np.flatnonzero(allowed)
        return int(ii[np.lexsort((ii, y[ii], x[ii]))[0]]) + 1

    def front(z, f):
        return np.array(
            [
                not np.any((z <= a) & (f <= b) & ((z < a) | (f < b)))
                for a, b in zip(z, f)
            ]
        )

    flag = front(z, f)
    result = {
        "best_param": int(z.argmin() + 1),
        "best_freq": int(f.argmin() + 1),
        "last": len(z),
    }
    for k, limit in zip("AB", [1.05, 1.10]):
        result[k] = pick(f, z, z <= limit * z.min())
    for k, limit in zip("CD", [1.05, 1.10]):
        result[k] = pick(z, f, f <= limit * f.min())
    if not all(flag[result[k] - 1] for k in "ABCD"):
        raise ValueError("dominated compromise")
    return flag, result
