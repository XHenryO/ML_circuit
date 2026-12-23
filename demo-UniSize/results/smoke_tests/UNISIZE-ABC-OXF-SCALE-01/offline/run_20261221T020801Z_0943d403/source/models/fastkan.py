"""Vectorized fixed-width Gaussian basis expansion."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class RadialBasisFunction(nn.Module):
    def __init__(self, num_grids=8, grid_min=-2.0, grid_max=2.0, bandwidth=None):
        super().__init__()
        if num_grids < 2 or not grid_min < grid_max:
            raise ValueError("invalid RBF grid")
        h = (
            (grid_max - grid_min) / (num_grids - 1)
            if bandwidth is None
            else float(bandwidth)
        )
        if not math.isfinite(h) or h <= 0:
            raise ValueError("RBF bandwidth must be finite and positive")
        self.register_buffer("centers", torch.linspace(grid_min, grid_max, num_grids))
        self.register_buffer("bandwidth", torch.tensor(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(
            -0.5 * ((x.unsqueeze(-1) - self.centers) / self.bandwidth).square()
        )


class FastKANLayer(nn.Module):
    def __init__(self, width: int, use_base_update=True, **grid):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.rbf = RadialBasisFunction(**grid)
        self.mix = nn.Linear(width * self.rbf.centers.numel(), width, bias=False)
        nn.init.xavier_uniform_(self.mix.weight)
        self.base = nn.Linear(width, width) if use_base_update else None

    def forward(self, x):
        y = self.mix(self.rbf(self.norm(x)).flatten(1))
        return y if self.base is None else y + self.base(F.silu(x))
