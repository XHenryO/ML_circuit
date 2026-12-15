"""Adapted from FALCON utils/data_utils.py for fully observed response vectors."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def fit_performance_scaler(values, train):
    return [StandardScaler().fit(column[train, None]) for column in values.T]


def scale(values, scalers, inverse=False):
    if values.shape[1] != len(scalers):
        raise ValueError("Scaler/response width mismatch")
    result = np.empty(values.shape, dtype=np.float64)
    for i, scaler in enumerate(scalers):
        op = scaler.inverse_transform if inverse else scaler.transform
        result[:, i] = op(values[:, i : i + 1].astype(np.float64)).ravel()
    return result


class PerformanceToClassWithPerMetricScaler(Dataset):
    def __init__(self, normalized, labels, indices):
        self.samples = [(normalized[i], int(labels[i])) for i in indices]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class CircuitGraphWithNormalizedY(Dataset):
    def __init__(self, base_dataset, indices, scaler, normalized):
        self.base_dataset = base_dataset
        self.indices = indices
        self.scaler = scaler
        self.normalized = normalized

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        data = self.base_dataset[idx]
        data.y_normalized = self.normalized[idx].reshape(1, -1).clone()
        return data


def masked_mse_loss(pred, target, mask):
    # FALCON train/loss.py, corrected for true zero targets.
    valid = mask.bool()
    return torch.mean((pred[valid] - target[valid]).square())
