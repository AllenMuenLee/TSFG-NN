"""Hypernetwork with input and output polynomials."""

import math
from typing import Literal

import torch
from torch import Tensor, nn

from classical_nn import ClassicalNN


def _evaluate_polynomial(values: Tensor, coefficients: Tensor) -> Tensor:
    """Evaluate one polynomial per scalar, with the constant term first."""
    terms = coefficients.unbind(dim=-1)
    result = terms[-1]
    for coefficient in reversed(terms[:-1]):
        result = result * values + coefficient
    return result


class TaylorHyperNN(nn.Module):
    """Generate polynomial coefficients and optional corrections from the raw input.

    Each scalar uses its own consecutive group. Polynomial coefficients are
    followed by (a, b) for an additive correction or lambda for a multiplier.
    Inputs and predictions use the same shape convention as ClassicalNN.
    Keeping the polynomial arguments near [-1, 1] helps control high powers.
    """

    num_coefficients = 20

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 64,
        hyper_hidden_dim: int = 64,
        *,
        predictor_output_bias: bool = True,
        polynomial_degree: int | None = None,
        correction: Literal["additive", "multiplicative"] | None = None,
        hyper_second_hidden_dim: int | None = None,
        coefficient_model: nn.Module | None = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        extra_slots = {None: 0, "additive": 2, "multiplicative": 1}
        if correction not in extra_slots:
            raise ValueError(f"Unknown exponential correction: {correction!r}")
        self.correction = correction
        if polynomial_degree is None:
            polynomial_degree = self.num_coefficients - 1 - extra_slots[correction]
        if polynomial_degree < 1:
            raise ValueError("The polynomial degree must be at least 1.")
        self.num_polynomial_coefficients = polynomial_degree + 1
        self.num_coefficients = (
            self.num_polynomial_coefficients + extra_slots[correction]
        )
        num_series = input_dim + output_dim
        hyper_output_dim = num_series * self.num_coefficients
        if coefficient_model is not None:
            self.hyper_model = coefficient_model
        elif hyper_second_hidden_dim is None:
            self.hyper_model = ClassicalNN(
                input_dim, hyper_output_dim, hyper_hidden_dim
            )
        else:
            self.hyper_model = nn.Sequential(
                nn.Linear(input_dim, hyper_hidden_dim),
                nn.Tanh(),
                nn.Linear(hyper_hidden_dim, hyper_second_hidden_dim),
                nn.Tanh(),
                nn.Linear(hyper_second_hidden_dim, hyper_output_dim),
            )
        self.predictor = ClassicalNN(
            input_dim, output_dim, hidden_dim, output_bias=predictor_output_bias
        )
        if coefficient_model is not None:
            return

        # Start both polynomial stages near the identity while keeping the
        # hypernetwork's hidden layer connected to the loss from the first step.
        coefficient_head = self.hyper_model[-1]
        nn.init.normal_(
            coefficient_head.weight, std=0.01 / math.sqrt(coefficient_head.in_features)
        )
        nn.init.zeros_(coefficient_head.bias)
        with torch.no_grad():
            coefficient_head.bias.view(num_series, self.num_coefficients)[:, 1] = 1

    @property
    def order(self) -> int:
        """The current polynomial order (degree)."""
        return self.num_polynomial_coefficients - 1

    def resize_coefficients(self, tensor: Tensor, order: int) -> Tensor:
        """Resize a tensor laid out like the coefficient head's output rows.

        Polynomial slots are added or removed after the current highest power,
        before any correction slots. Added slots are zero.
        """
        num_series = self.input_dim + self.output_dim
        grouped = tensor.unflatten(0, (num_series, self.num_coefficients))
        polynomial, extra = grouped.split(
            (
                self.num_polynomial_coefficients,
                self.num_coefficients - self.num_polynomial_coefficients,
            ),
            dim=1,
        )
        keep = min(order + 1, self.num_polynomial_coefficients)
        padding = polynomial.new_zeros(
            (num_series, order + 1 - keep, *polynomial.shape[2:])
        )
        return torch.cat((polynomial[:, :keep], padding, extra), dim=1).flatten(0, 1)

    def set_order(self, order: int) -> dict[nn.Parameter, nn.Parameter]:
        """Change the polynomial order by resizing only the coefficient head.

        Hidden layers are unchanged. New coefficient weights and biases start at
        zero, so increasing the order leaves the model's function unchanged.
        Returns a mapping from replaced to new parameters for optimizer updates.
        """
        if order < 1:
            raise ValueError("The polynomial degree must be at least 1.")
        if order == self.order:
            return {}
        head = self.hyper_model[-1]
        if not isinstance(head, nn.Linear):
            raise TypeError("Changing the order requires a linear coefficient head.")
        replaced = {}
        with torch.no_grad():
            for name in ("weight", "bias"):
                old = getattr(head, name)
                if old is None:
                    continue
                new = nn.Parameter(self.resize_coefficients(old.detach(), order))
                setattr(head, name, new)
                replaced[old] = new
        extra = self.num_coefficients - self.num_polynomial_coefficients
        self.num_polynomial_coefficients = order + 1
        self.num_coefficients = order + 1 + extra
        head.out_features = head.weight.shape[0]
        return replaced

    def _transform(self, values: Tensor, coefficients: Tensor) -> Tensor:
        if self.correction is None:
            return _evaluate_polynomial(values, coefficients)
        polynomial = _evaluate_polynomial(
            values, coefficients[..., : self.num_polynomial_coefficients]
        )
        exponential = (values * coefficients[..., -1]).exp()
        if self.correction == "additive":
            return polynomial + coefficients[..., -2] * exponential
        return polynomial * exponential

    def forward(self, inputs: Tensor) -> Tensor:
        coefficients = self.hyper_model(inputs).unflatten(
            -1, (self.input_dim + self.output_dim, self.num_coefficients)
        )
        input_coefficients, output_coefficients = coefficients.split(
            (self.input_dim, self.output_dim), dim=-2
        )
        transformed_inputs = self._transform(inputs, input_coefficients)
        raw_outputs = self.predictor(transformed_inputs)
        return self._transform(raw_outputs, output_coefficients)
