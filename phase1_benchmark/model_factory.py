"""Reuse the repository models and the pinned numerical KANbeFair layers."""

from functools import lru_cache
from importlib import import_module
import math
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from activation_network import PAPER_DEGREE, activation_network_parameters
from models import ActivationNetwork, ClassicalNN, TaylorHyperNN, count_parameters
from .sources import CACHE

SPLINE_GRID = 3
SPLINE_ORDER = 3
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
# Keep the existing degree-3 hypernetwork depth for the requested degree series.
DEFAULT_TAYLOR = tuple(f"taylor_degree_{degree}" for degree in (3, 7, 11, 15))
ROUND_ONE_TAYLOR = tuple(f"taylor_degree_{degree}" for degree in (3, 9, 15))
# Independent reproduction of the dense Activation Network (Jang et al., 2018).
ACTIVATION_NETWORK = "activation_network"
# Search one to three hidden layers and use the shallowest depth that fits.
ACTIVATION_NETWORK_MAX_DEPTH = 3
TAYLOR = {
    f"taylor_degree_{degree}": (degree, None, True) for degree in (3, 7, 9, 11, 15)
}
# Progressive-order TaylorHyperNN: training starts at `starting_order` and the
# coefficient head gains `delta` orders, up to `max_order`, when the epoch
# train loss has not decreased over `patience` epochs. Hidden layers never
# change. Widths are sized at `max_order`, so the parameter budget is the
# ceiling the model reaches if it grows to the maximum order.
PROGRESSIVE_TAYLOR = {
    "taylor_progressive": dict(starting_order=3, delta=1, max_order=10, patience=5)
}
TAYLOR.update(
    {name: (growth["max_order"], None, True) for name, growth in PROGRESSIVE_TAYLOR.items()}
)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@lru_cache(maxsize=1)
def upstream_models():
    # The upstream package is also called `models`. Alias its namespace so it
    # can coexist with this repository's public models.py in the same process.
    import types

    package = types.ModuleType("_phase1_kanbefair")
    package.__path__ = [str(CACHE / "kan" / "src" / "models")]
    sys.modules[package.__name__] = package
    return (
        import_module(f"{package.__name__}.kan").KAN,
        import_module(f"{package.__name__}.bspline_mlp").BSpline_MLP,
    )


def build(name, inputs, outputs, config, seed, dtype, device):
    seed_all(seed)
    previous_dtype = torch.get_default_dtype()
    # The pinned KAN constructor explicitly uses FloatTensor(scale_base).
    # Cast its initialized tensors before the first forward or optimizer step.
    torch.set_default_dtype(torch.float32 if name == "bspline_kan" else dtype)
    widths = config["widths"]
    try:
        if name == "mlp":
            model = ClassicalNN(
                inputs, outputs, widths[0], output_bias=config.get("output_bias", True)
            )
            model[1] = ACTIVATIONS[config["activation"]]()
        elif name == ACTIVATION_NETWORK:
            model = ActivationNetwork(
                inputs, outputs, tuple(widths), degree=PAPER_DEGREE
            )
        elif name == "bspline_kan":
            numeric_kan, _ = upstream_models()
            model = numeric_kan(
                width=[inputs, *widths, outputs],
                grid=SPLINE_GRID,
                k=SPLINE_ORDER,
                symbolic_enabled=False,
                grid_range=(-1, 1),
                seed=seed,
            )
            model.symbolic_fun.requires_grad_(False)
        elif name == "bspline_mlp":
            _, spline_mlp = upstream_models()
            model = spline_mlp(
                SimpleNamespace(
                    input_size=inputs,
                    output_size=outputs,
                    layers_width=list(widths),
                    batch_norm=False,
                    kan_bspline_grid=SPLINE_GRID,
                    kan_bspline_order=SPLINE_ORDER,
                    kan_grid_range=(-1, 1),
                )
            )
        else:
            degree, correction, _ = TAYLOR[name]
            if name in PROGRESSIVE_TAYLOR:
                degree = config["growth"]["starting_order"]
            predictor, first, second = widths
            model = TaylorHyperNN(
                inputs,
                outputs,
                hidden_dim=predictor,
                hyper_hidden_dim=first,
                hyper_second_hidden_dim=second,
                polynomial_degree=degree,
                correction=correction,
                predictor_output_bias=False,
            )
    finally:
        torch.set_default_dtype(previous_dtype)
    if name in PROGRESSIVE_TAYLOR:
        # The frozen count is at the maximum order. Check both endpoints.
        assert count_parameters(model) == config["initial_parameters"], (
            name,
            count_parameters(model),
            config,
        )
        model.set_order(config["growth"]["max_order"])
        assert count_parameters(model) == config["parameters"], (
            name,
            count_parameters(model),
            config,
        )
        model.set_order(config["growth"]["starting_order"])
        return model.to(device=device, dtype=dtype)
    assert count_parameters(model) == config["parameters"], (
        name,
        count_parameters(model),
        config,
    )
    return model.to(device=device, dtype=dtype)


def taylor_sizes(name, inputs, outputs):
    degree, correction, deep = TAYLOR[name]
    coefficients = (inputs + outputs) * (
        degree + 1 + {None: 0, "additive": 2, "multiplicative": 1}[correction]
    )
    return inputs + outputs + 1, coefficients, deep


def minimum_size(name, inputs, outputs):
    if name == "mlp":
        return inputs + 1 + 2 * outputs
    if name == "bspline_kan":
        return (SPLINE_GRID + SPLINE_ORDER + 2) * (inputs + outputs) + 1 + outputs
    if name == ACTIVATION_NETWORK:
        return activation_network_parameters(inputs, outputs, (1,))
    if name == "bspline_mlp":
        return inputs + 1 + SPLINE_GRID + SPLINE_ORDER + 2 * outputs
    step, coefficients, deep = taylor_sizes(name, inputs, outputs)
    return step + (inputs + 1) + (2 if deep else 0) + 2 * coefficients


@lru_cache(maxsize=None)
def widths_for(name, inputs, outputs, target, low, high, allow_unbiased_mlp=False):
    candidates = []

    def nearest(step, offset, widths, score=()):
        minimum = max(1, math.ceil((low - offset) / step))
        maximum = (high - offset) // step
        if minimum <= maximum:
            width = min(maximum, max(minimum, round((target - offset) / step)))
            count = step * width + offset
            candidates.append(
                ((*score, abs(count - target), count), (width, *widths), count)
            )

    basis = SPLINE_GRID + SPLINE_ORDER
    if name == ACTIVATION_NETWORK:
        return activation_network_widths(inputs, outputs, target, low, high)
    if name == "mlp":
        nearest(inputs + outputs + 1, outputs, ())
        if allow_unbiased_mlp and not candidates:
            nearest(inputs + outputs + 1, 0, ())
    elif name in {"bspline_kan", "bspline_mlp"}:
        edge = basis + 2
        kan = name == "bspline_kan"
        nearest(
            edge * (inputs + outputs) + 1 if kan else inputs + outputs + basis + 1,
            outputs,
            (),
            (0,),
        )
        if not candidates:
            # Keep the baseline shallow whenever the budget allows. Search
            # widths arithmetically, with no task scores or model training.
            for last in range(
                1,
                min(high, high // (outputs * edge if kan else outputs + basis + 1)) + 1,
            ):
                step = edge * (inputs + last) + 1 if kan else inputs + last + basis + 1
                offset = (
                    last * (edge * outputs + 1 if kan else outputs + basis + 1)
                    + outputs
                )
                nearest(step, offset, (last,), (1,))
    else:
        step, coefficients, deep = taylor_sizes(name, inputs, outputs)

        def add(first, second, hyper):
            difference = abs(hyper - target * 0.2)
            ratio_distance = abs(math.log(first / second)) if second else 0
            nearest(
                step,
                hyper,
                (first, second),
                (difference // max(1, target * 0.005), ratio_distance, difference),
            )

        if deep:
            second_limit = max(
                0, (high - step - coefficients - inputs - 1) // (coefficients + 2)
            )
            for second in range(1, second_limit + 1):
                offset = (1 + coefficients) * second + coefficients
                slope = inputs + 1 + second
                for first in range(1, (high - step - offset) // slope + 1):
                    add(first, second, first * slope + offset)
        else:
            for first in range(
                1, (high - step - coefficients) // (inputs + 1 + coefficients) + 1
            ):
                add(first, None, (inputs + 1 + coefficients) * first + coefficients)
    if not candidates:
        return None
    _, widths, count = min(candidates, key=lambda item: item[0])
    config = {"widths": widths, "parameters": count}
    if name == "mlp" and count == (inputs + outputs + 1) * widths[0]:
        config["output_bias"] = False
    if name in PROGRESSIVE_TAYLOR:
        growth = PROGRESSIVE_TAYLOR[name]
        removed = growth["max_order"] - growth["starting_order"]
        # Each order adds one head row per series, with one weight per
        # last hypernetwork hidden unit and one bias.
        config["growth"] = dict(growth)
        config["initial_parameters"] = count - removed * (inputs + outputs) * (
            widths[2] + 1
        )
    return config


def activation_network_widths(inputs, outputs, target, low, high):
    """Choose hidden widths for the shared budget with no task scores or training.

    Use the shallowest depth with a count in [low, high]. Within a depth, as for
    the Taylor hypernetwork, prefer counts within 0.5% of the target, then the
    most balanced widths, then the smallest difference from the target.
    """
    for depth in range(1, ACTIVATION_NETWORK_MAX_DEPTH + 1):
        candidates = []

        def search(prefix):
            if len(prefix) == depth:
                count = activation_network_parameters(inputs, outputs, prefix)
                if low <= count <= high:
                    difference = abs(count - target)
                    candidates.append(
                        (
                            (
                                difference // max(1, target * 0.005),
                                math.log(max(prefix) / min(prefix)),
                                difference,
                                count,
                            ),
                            prefix,
                            count,
                        )
                    )
                return
            width = 1
            while (
                activation_network_parameters(
                    inputs, outputs, (*prefix, width, *(1,) * (depth - len(prefix) - 1))
                )
                <= high
            ):
                search((*prefix, width))
                width += 1

        search(())
        if candidates:
            _, widths, count = min(candidates, key=lambda item: item[0])
            return {"widths": widths, "parameters": count, "degree": PAPER_DEGREE}
    return None


def budget_for(names, inputs, outputs, classification, *, parameter_cap=None):
    target = parameter_cap if parameter_cap is not None else 2500
    # For classifications, start at the lower bound implied by minimum
    # architecture widths and find the first common integer target.
    if classification:
        target = max(
            target, *(math.ceil(minimum_size(n, inputs, outputs) / 1.01) for n in names)
        )
    # A ±1% window spans a width step for every one-hidden architecture
    # beyond this limit, so this is a finite feasibility search.
    limit = target + (
        2 * (SPLINE_GRID + SPLINE_ORDER + 2) * (inputs + outputs + 1)
        if classification
        else 0
    )
    for budget in range(target, limit + 1):
        low = (99 * budget + 99) // 100
        high = budget if parameter_cap is not None else 101 * budget // 100
        configs = {
            name: widths_for(
                name, inputs, outputs, budget, low, high, parameter_cap is not None
            )
            for name in names
        }
        if all(configs.values()) or not classification:
            return budget, configs
    return None, {name: None for name in names}
