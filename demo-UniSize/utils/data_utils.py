"""Column scaling from demo/utils/data_utils.py, transform only."""

import numpy as np


def scale(values, scalers, inverse=False):
    if values.shape[1] != len(scalers):
        raise ValueError("Scaler/response width mismatch")
    result = np.empty(values.shape, dtype=np.float64)
    for i, scaler in enumerate(scalers):
        op = scaler.inverse_transform if inverse else scaler.transform
        result[:, i] = op(values[:, i : i + 1].astype(np.float64)).ravel()
    return result
