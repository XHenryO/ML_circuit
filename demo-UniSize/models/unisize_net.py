from torch import Tensor, nn

from data_modules.unisize_dataset import ORDERS

from .residual_blocks import ResidualBlock


class UniSizeNet(nn.Module):
    def __init__(
        self,
        topology: str,
        output_dim: int,
        input_dim=200,
        hidden_dim=256,
        blocks=5,
        heads=4,
        attention_mode="grouped",
        tokens=16,
        num_groups=16,
        dropout=0.003,
        fastkan=None,
    ):
        super().__init__()
        if output_dim != len(ORDERS[topology]) or input_dim != 200 or blocks != 5:
            raise ValueError("incompatible CTLE topology, input or block count")
        if not 0 < num_groups < hidden_dim or hidden_dim % num_groups:
            raise ValueError(
                "GroupNorm needs integral groups with at least two channels"
            )
        self.topology = topology
        self.input = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        args = hidden_dim, num_groups, dropout
        self.blocks = nn.Sequential(
            ResidualBlock(
                *args,
                fastkan=fastkan or {},
                heads=heads,
                tokens=tokens,
                mode=attention_mode,
            ),
            *(ResidualBlock(*args) for _ in range(blocks - 1)),
        )
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != 200:
            raise ValueError("expected [batch,200] normalized magnitude dB")
        return self.output(self.blocks(self.input(x)))
