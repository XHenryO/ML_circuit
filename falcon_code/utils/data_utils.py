from sklearn.preprocessing import StandardScaler
import numpy as np
import torch
from torch.utils.data import Dataset
from time import monotonic


def progress_indices(indices, stage):
    total = len(indices)
    start = last_report = monotonic()
    print(f"[{stage}] 0/{total:,}", flush=True)
    for count, idx in enumerate(indices, 1):
        yield idx
        now = monotonic()
        if now - last_report >= 30 or count == total:
            remaining = (now - start) * (total - count) / count
            print(f"[{stage}] {count:,}/{total:,} ({100 * count / total:.1f}%)"
                  f" | ETA {remaining / 60:.1f} min", flush=True)
            last_report = now


def fit_performance_scaler_ignore_zeros(full_dataset, indices, perf_dim=16):
    # 一个包含 16 个空列表的列表
    perf_values = [[] for _ in range(perf_dim)]

    for i in progress_indices(indices, "Collecting training metrics for scalers"):
        # y_performance是个一行16列的二维tensor， 包含所有perf metric的值， view和numpy负责降维和处理数据类型
        perf = full_dataset[i].y_performance.view(-1).numpy()
        for j in range(perf_dim):
            if perf[j] != 0.0:
                # perf_values储存了所有样本的performance的数值，为之后运算
                perf_values[j].append(perf[j])

    # Fit separate scaler per dimension
    scalers = []
    for j in range(perf_dim):
        values = np.array(perf_values[j]).reshape(-1, 1)
        scaler = StandardScaler()
        scaler.fit(values)
        # 这里的scalar包含mean, var, std/scale, number of items
        scalers.append(scaler)

    return scalers


class PerformanceToClassWithPerMetricScaler(Dataset):
    def __init__(self, base_dataset, indices, scaler=None, split_name="dataset"):
        self.indices = indices
        self.scaler = scaler

        if self.scaler is None:
            print("[INFO] Fitting performance scaler...")
            self.scaler = fit_performance_scaler_ignore_zeros(base_dataset, indices)

        self.samples = []
        for idx in progress_indices(self.indices, f"Normalizing {split_name}"):
            sample = base_dataset[idx]

            y = sample.y_performance.clone().view(-1)  # [16]
            y_norm = y.clone()

            for i, s in enumerate(self.scaler):
                if y[i] != 0.0:
                    y_norm[i] = torch.tensor(
                        s.transform([[y[i].item()]])[0][0], dtype=torch.float32
                    )

            self.samples.append((y_norm, sample.circuit_type_code))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
    

class CircuitGraphWithNormalizedY(Dataset):
    def __init__(self, base_dataset, indices, scaler=None):
        self.base_dataset = base_dataset
        self.indices = indices
        self.scaler = scaler

        if self.scaler is None:
            self.scaler = fit_performance_scaler_ignore_zeros(base_dataset, indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):

        base_idx = self.indices[idx]
        data = self.base_dataset[base_idx]

        y = data.y_performance.clone().view(-1)  # shape: [16]
        y_norm = y.clone()

        for i, s in enumerate(self.scaler):
            if y[i] != 0.0:
                y_norm[i] = torch.tensor(
                    s.transform([[y[i].item()]])[0][0], dtype=torch.float32
                )

        data.y_normalized = y_norm.reshape(1, -1)

        return data
