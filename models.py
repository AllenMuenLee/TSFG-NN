"""Public model imports and parameter counting."""

from torch import nn

from activation_network import ActivationNetwork
from classical_nn import ClassicalNN
from taylor_hyper_nn import TaylorHyperNN

__all__ = ["ActivationNetwork", "ClassicalNN", "TaylorHyperNN", "count_parameters"]


def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
