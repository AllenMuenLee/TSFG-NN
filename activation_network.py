"""Dense Activation Network, an independent reproduction of Jang et al. (2018).

This is not an official implementation. It follows Section II-A of
"Neural Networks with Activation Networks" (https://arxiv.org/abs/1811.08618).
For hidden layer l with n_l nodes:

    u^l      = W^l x^{l-1}                                   (eq. 1, no bias)
    a_{ki}^l = sum_j V_{kij}^l u_j^l + b_{ki}^l,  k = 0..K   (eq. 2, see below)
    x_i^l    = sum_{k=0}^{K} a_{ki}^l (u_i^l)^k              (eq. 3)

The coefficients a^l are not static parameters. A per-layer auxiliary
activation network (V^l, b^l) computes them for every sample from the
layer's own pre-activations u^l.

Implementation decisions and deviations, also documented in
phase1_benchmark/README.md:

- Eq. (2) is printed with V_{kj}, so the weighted term would be identical for
  every node i. The update rule, eq. (8), indexes the same weights per node,
  and the text describes a separate coefficient node for each (k, i). This
  reproduction uses node-specific weights: V^l has shape ((K+1) n_l, n_l).
- The activation network is a single affine map, as in eqs. (2) and (5). The
  paper does not describe hidden layers, an activation function, coefficient
  squashing or normalization, so none are added.
- K = 5, the order the paper selected experimentally for LeNet.
- As in the paper's LeNet experiments, the output layer has no activation
  network. For regression it is a plain affine layer with a bias.
- Gradients flow from the coefficients back through u^l into W^l (standard
  autodiff). The paper's update rules (7)-(9) do not say otherwise.
- The paper trained in Keras and does not give an initialization. Every
  linear map uses the Keras Dense defaults: Glorot-uniform weights and zero
  biases. The benchmark's optimizer, loss and schedule are used unchanged.
- The paper gives no dense-layer width for a fixed parameter budget. The
  benchmark factory chooses the hidden widths to match the shared budget,
  counting W, V, b and the output layer.
"""

from collections.abc import Sequence

from torch import Tensor, nn

from taylor_hyper_nn import _evaluate_polynomial

PAPER_DEGREE = 5


def _keras_dense_init(layer: nn.Linear) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class ActivationNetworkLayer(nn.Module):
    """A dense layer whose polynomial activation coefficients come from an auxiliary network."""

    def __init__(self, input_dim: int, output_dim: int, degree: int = PAPER_DEGREE):
        super().__init__()
        if degree < 1:
            raise ValueError("The polynomial degree must be at least 1.")
        self.output_dim = output_dim
        self.degree = degree
        self.linear = nn.Linear(input_dim, output_dim, bias=False)
        self.activation_network = nn.Linear(output_dim, (degree + 1) * output_dim)
        _keras_dense_init(self.linear)
        _keras_dense_init(self.activation_network)

    def coefficients(self, pre_activation: Tensor) -> Tensor:
        """Return a_{ki} with shape (..., n_l, K+1), constant term first."""
        return self.activation_network(pre_activation).unflatten(
            -1, (self.output_dim, self.degree + 1)
        )

    def forward(self, inputs: Tensor) -> Tensor:
        pre_activation = self.linear(inputs)
        return _evaluate_polynomial(pre_activation, self.coefficients(pre_activation))


class ActivationNetwork(nn.Sequential):
    """Dense Activation Network that maps (..., input_dim) to (..., output_dim)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int] = (64,),
        *,
        degree: int = PAPER_DEGREE,
        output_bias: bool = True,
    ):
        if not hidden_dims:
            raise ValueError("At least one hidden layer is required.")
        widths = (input_dim, *hidden_dims)
        layers = [
            ActivationNetworkLayer(width, following, degree)
            for width, following in zip(widths, widths[1:])
        ]
        output = nn.Linear(widths[-1], output_dim, bias=output_bias)
        _keras_dense_init(output)
        super().__init__(*layers, output)


def activation_network_parameters(
    input_dim: int,
    output_dim: int,
    hidden_dims: Sequence[int],
    degree: int = PAPER_DEGREE,
    output_bias: bool = True,
) -> int:
    """Count W, V, b and the output layer without building the model."""
    count, previous = 0, input_dim
    for width in hidden_dims:
        count += previous * width + (degree + 1) * width * (width + 1)
        previous = width
    return count + previous * output_dim + (output_dim if output_bias else 0)
