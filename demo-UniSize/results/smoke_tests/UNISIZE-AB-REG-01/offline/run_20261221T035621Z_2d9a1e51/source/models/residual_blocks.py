import torch
from torch import nn

from .fastkan import FastKANLayer


class ResidualBlock(nn.Module):
    """A single identity skip. Only block 1 gets FastKAN and attention."""

    def __init__(
        self,
        width,
        groups,
        dropout,
        *,
        fastkan=None,
        heads=4,
        tokens=16,
        mode="grouped",
    ):
        super().__init__()

        def layer():
            return (
                nn.Linear(width, width)
                if fastkan is None
                else FastKANLayer(width, **fastkan)
            )

        self.branch = nn.Sequential(
            layer(),
            nn.ReLU(),
            layer(),
            nn.GroupNorm(groups, width),
            nn.Dropout(dropout),
        )
        self.attention = None
        if fastkan is not None:
            if mode not in ("grouped", "single") or (mode == "grouped" and tokens < 2):
                raise ValueError("expected grouped (>=2 tokens) or single")
            self.tokens = tokens if mode == "grouped" else 1
            if heads < 1 or width % (self.tokens * heads):
                raise ValueError("hidden width must be divisible by tokens * heads")
            self.attention = nn.MultiheadAttention(
                width // self.tokens, heads, dropout=0.0, batch_first=True
            )

    def forward(self, x):
        y = self.branch(x)
        if self.attention is not None:
            seq = y.reshape(x.size(0), self.tokens, -1)
            y = self.attention(seq, seq, seq, need_weights=False)[0].reshape_as(x)
        return torch.relu(x + y)
