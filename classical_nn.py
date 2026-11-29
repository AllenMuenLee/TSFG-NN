"""Classical feedforward neural network."""

from torch import nn


class ClassicalNN(nn.Sequential):
    """An MLP that maps (..., input_dim) to (..., output_dim)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 64,
        *,
        output_bias: bool = True,
    ):
        super().__init__(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim, bias=output_bias),
        )
