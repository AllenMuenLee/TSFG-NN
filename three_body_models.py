"""Parameter-matched flow maps and the authors' circular-three-body checkpoint."""

import json
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from benchmark import count_parameters
from classical_nn import ClassicalNN
from taylor_hyper_nn import TaylorHyperNN

STATE_SIZE = 12
TOTAL_PARAMETERS = 5000
HYPER_PARAMETERS = 1000
DEGREES = (2, 6, 10, 14, 18)
FORMS = ("plain", "additive", "multiplicative")
EXTRA_SLOTS = {"plain": 0, "additive": 2, "multiplicative": 1}


class OrbitCoefficients(nn.Module):
    """Spend the hypernetwork budget on a stem and active output connections."""

    def __init__(self, slots: int):
        super().__init__()
        count = 2 * STATE_SIZE * slots
        width = math.ceil(HYPER_PARAMETERS / (STATE_SIZE + 1 + count))
        self.stem = nn.Linear(STATE_SIZE, width)
        remaining = HYPER_PARAMETERS - count_parameters(self.stem)
        connections, extra = divmod(remaining, count)
        rows = torch.arange(count).unsqueeze(-1)
        ranks = (torch.arange(width) - rows) % width
        upgraded = (rows + 1) * extra // count > rows * extra // count
        active = (ranks < connections) | ((ranks == connections) & upgraded)
        if (
            active.sum().item() != remaining
            or not active.any(0).all()
            or not active.any(1).all()
        ):
            raise ValueError(
                "The budget cannot connect every coefficient and hidden feature."
            )
        self.register_buffer("active", active)
        self.weight = nn.Parameter(torch.empty(remaining))
        nn.init.normal_(self.weight, std=0.01 / math.sqrt(width))
        # A fixed identity offset leaves room for conditional weights at degree 18.
        # There is no independent trainable bias on the coefficient output rows.
        offset = torch.zeros(2 * STATE_SIZE, slots)
        offset[:, 1] = 1
        self.register_buffer("offset", offset.flatten())

    def forward(self, state: Tensor) -> Tensor:
        weights = self.weight.new_zeros(self.active.shape).masked_scatter(
            self.active, self.weight
        )
        return F.linear(self.stem(state).tanh(), weights, self.offset)


class StateITransformer(nn.Module):
    """Adapt iTransformer's variate-token encoder to a single phase-space state."""

    def __init__(self):
        super().__init__()
        width = 18
        self.embed = nn.Linear(1, width)
        self.channel_embedding = nn.Parameter(torch.empty(STATE_SIZE, width))
        nn.init.normal_(self.channel_embedding, std=0.02)
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                3,
                dim_feedforward=hidden,
                dropout=0,
                activation="gelu",
                batch_first=True,
            )
            for hidden in (24, 25)
        )
        self.project = nn.Linear(width, 1)

    def forward(self, x: Tensor) -> Tensor:
        encoded = self.embed(x.unsqueeze(-1)) + self.channel_embedding
        for layer in self.encoder:
            encoded = layer(encoded)
        return self.project(encoded).squeeze(-1)


def build_model(form: str, degree: int, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    if form == "classical":
        model = ClassicalNN(STATE_SIZE, STATE_SIZE, hidden_dim=200, output_bias=False)
    elif form == "itransformer":
        model = StateITransformer()
    else:
        coefficients = OrbitCoefficients(degree + 1 + EXTRA_SLOTS[form])
        torch.manual_seed(seed + 1_000_000_000)
        model = TaylorHyperNN(
            STATE_SIZE,
            STATE_SIZE,
            hidden_dim=160,
            predictor_output_bias=False,
            polynomial_degree=degree,
            correction=None if form == "plain" else form,
            coefficient_model=coefficients,
        )
        if count_parameters(model.hyper_model) != HYPER_PARAMETERS:
            raise ValueError(
                "The Taylor hypernetwork must have exactly 1,000 parameters."
            )
    if count_parameters(model) != TOTAL_PARAMETERS:
        raise ValueError(f"Unexpected parameter budget for {form}, degree {degree}.")
    return model


class PublishedGHNN:
    """Inference for the released sigmoid, two-layer symplectic-Euler checkpoint.

    Layout and scaling follow https://github.com/AELITTEN/GHNN, specifically
    Double_SE_HamiltonModule and NNet.predict. JSON contains weights only.
    """

    def __init__(self, path: Path):
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        settings = checkpoint["_parsed_settings"]
        count = settings["l_hamilt"]
        if (
            checkpoint["nn_type"] != "GHNN"
            or settings["layer"] != [2] * count
            or settings["activations"] != ["sigmoid"] * count
            or settings["integrators"] != ["symp_euler"] * count
            or settings["step_size"] != 0.5
        ):
            raise ValueError(
                "Checkpoint structure does not match the circular-three-body model."
            )
        self.feature_names = tuple(checkpoint["feature_names"])
        self.scale = torch.tensor(
            [settings["pos_scaling"]] * 6 + [settings["mom_scaling"]] * 6
        )
        self.blocks = [
            tuple(
                torch.tensor(w, dtype=torch.float32)
                for w in checkpoint["weights"][f"hamilton_{i}"]
            )
            for i in range(1, count + 1)
        ]
        self.parameter_count = sum(w.numel() for block in self.blocks for w in block)

    @staticmethod
    def _gradient(x: Tensor, block: tuple[Tensor, ...]) -> Tensor:
        k1, k2, b1, b2, amplitude = block
        inner = x @ k1 + b1
        outer = F.softplus(inner) @ k2 + b2
        return (inner.sigmoid() * ((outer.sigmoid() * amplitude) @ k2.T)) @ k1.T

    def __call__(self, state: Tensor) -> Tensor:
        position, momentum = (state.float() / self.scale).chunk(2, dim=-1)
        for block in self.blocks:
            position = position - self._gradient(momentum, block[:5])
            momentum = momentum + self._gradient(position, block[5:])
        return (torch.cat((position, momentum), dim=-1) * self.scale).double()
