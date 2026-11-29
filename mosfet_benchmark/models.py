"""Parameter search and seed-paired initialization for benchmark model factories."""

from functools import lru_cache
import math
import random

import numpy as np
import torch
from torch import nn

from benchmark import count_parameters
from classical_nn import ClassicalNN
from taylor_hyper_nn import TaylorHyperNN

DEGREES = (2, 6, 10, 14, 18)
VARIANTS = ("polynomial", "additive", "multiplicative")
BASELINES = ("relu", "tanh", "kan", "dnn_gan")
NEURAL = BASELINES + tuple(f"{v}_{d}" for d in DEGREES for v in VARIANTS)
PHYSICAL = ("square_law", "psp")
LABELS = dict(relu="Classical NN (ReLU)", tanh="Classical NN (Tanh)", kan="KAN",
              dnn_gan="DNN + GAN", square_law="Square law", psp="PSP 103.6")
FORMS = dict(polynomial="Original", additive="Additive exp", multiplicative="Multiplicative exp")
TARGET = 2500
MINIMUM = 2475
PREDICTOR_WIDTH = 2000 // 7


def model_label(key):
    if key in LABELS:
        return LABELS[key]
    variant, degree = key.split("_")
    return f"TaylorHyperNN {FORMS[variant]} (d={degree})"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@lru_cache
def dimensions(key):
    if key == "dnn_gan":
        candidates = []
        for first in range(16, 49):
            for second in range(16, 49):
                for third in range(16, 49):
                    total = 6*first + (first+1)*second + (second+2)*third + 1
                    if MINIMUM <= total <= TARGET:
                        spread = max(first, second, third) - min(first, second, third)
                        candidates.append((TARGET-total, spread, first, second, third))
        remainder, _, first, second, third = min(candidates)
        return dict(hidden_dims=[first, second, third], expected=TARGET-remainder)
    if key in BASELINES:
        # pykan cubic, three intervals, eight trainable scalars per numeric edge.
        per_width = 48 if key == "kan" else 7
        return dict(hidden_dim=TARGET // per_width, expected=per_width * (TARGET // per_width))
    variant, degree = key.split("_")
    slots = int(degree) + 1 + {"polynomial": 0, "additive": 2, "multiplicative": 1}[variant]
    outputs = 6 * slots
    predictor_count = PREDICTOR_WIDTH * 7
    candidates = []
    for first in range(1, TARGET // 6):
        for second in (None, *range(1, (TARGET - outputs) // (outputs + 2) + 1)):
            hyper = (6 + outputs) * first + outputs if second is None else (
                6 * first + (first + 1 + outputs) * second + outputs
            )
            total = predictor_count + hyper
            if total <= TARGET:
                score = (total < MINIMUM, abs(hyper - 500), TARGET - total,
                         second is not None, abs(first - (second or first)))
                candidates.append((score, first, second, total))
    _, first, second, total = min(candidates, key=lambda c: c[0])
    return dict(hidden_dim=PREDICTOR_WIDTH, hyper_hidden_dim=first,
                hyper_second_hidden_dim=second, expected=total,
                polynomial_degree=int(degree), correction=None if variant == "polynomial" else variant)


def build(key, seed):
    seed_all(seed)
    spec = dimensions(key).copy()
    expected = spec.pop("expected")
    if key == "kan":
        from kan import KAN

        model = KAN(width=[5, spec["hidden_dim"], 1], grid=3, k=3, seed=seed,
                    symbolic_enabled=False, save_act=False, auto_save=False)
        model.symbolic_fun.requires_grad_(False)
        model.speed()
    elif key == "dnn_gan":
        first, second, third = spec["hidden_dims"]
        model = nn.Sequential(nn.Linear(5, first), nn.ReLU(), nn.Linear(first, second), nn.ReLU(),
                              nn.Linear(second, third), nn.ReLU(), nn.Linear(third, 1))
    elif key in BASELINES:
        model = ClassicalNN(5, 1, **spec, output_bias=False)
        if key == "relu":
            model[1] = nn.ReLU()
    else:
        model = TaylorHyperNN(5, 1, **spec, predictor_output_bias=False)
        # Use independent streams so variable hypernetwork shapes never change
        # predictor weights. Share common coefficient rows and overlapping columns.
        with torch.no_grad():
            torch.manual_seed(seed + 10_000)
            shared = ClassicalNN(5, 1, PREDICTOR_WIDTH, output_bias=False)
            model.predictor.load_state_dict(shared.state_dict())
            generator = torch.Generator().manual_seed(seed + 20_000)
            for index, layer in enumerate(model.hyper_model[:-1]):
                if isinstance(layer, nn.Linear):
                    basis = torch.empty(128, 128).uniform_(-1, 1, generator=generator)
                    bias = torch.empty(128).uniform_(-1, 1, generator=generator)
                    scale = math.sqrt(layer.in_features)
                    h, w = layer.weight.shape
                    layer.weight.copy_(basis[:h, :w] / scale)
                    layer.bias.copy_(bias[:h] / scale)
            head = model.hyper_model[-1]
            generator.manual_seed(seed + 30_000)
            # Separate polynomial, additive amplitude and shared exponential slope.
            n = model.num_polynomial_coefficients
            slots = list(range(n)) + {None: [], "additive": [19, 20], "multiplicative": [20]}[model.correction]
            width = head.in_features
            coefficients = torch.randn(6, 21, 128, generator=generator)
            head.weight.copy_(coefficients[:, slots, :width].reshape_as(head.weight) * (.01 / math.sqrt(width)))
    actual = count_parameters(model)
    if actual != expected or not MINIMUM <= actual <= TARGET:
        raise ValueError(f"{key} has {actual} parameters, expected {expected} within budget")
    return model


def parameter_rows():
    rows = []
    for key in NEURAL:
        model = build(key, 0)
        total = count_parameters(model)
        hyper = count_parameters(model.hyper_model) if isinstance(model, TaylorHyperNN) else 0
        rows.append(dict(model=key, model_name=model_label(key), **dimensions(key),
                         parameters=total, hyper_parameters=hyper, predictor_parameters=total - hyper))
    return rows
