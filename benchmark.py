"""Compare both models on five equations with matched parameter budgets."""

import argparse
import csv
import math
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import Tensor, nn

from classical_nn import ClassicalNN
from taylor_hyper_nn import TaylorHyperNN

TRAIN_SIZE = 4096
VALIDATION_SIZE = 1024
TEST_SIZE = 4096
BATCH_SIZE = 256
SEEDS = (13, 37, 73)


def oscillatory(x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    return torch.sin(5 * x + 2 * y * z) * torch.cos(4 * y - 3 * z) + 0.4 * torch.sin(
        6 * x * y * z
    )


def exponential(x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    return torch.exp(x * y - 0.5 * z.square()) * torch.sin(4 * z + 2 * x) + torch.tanh(
        3 * y * z - x
    )


def rational(x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    return (x * y + y * z + z * x + x.pow(3)) / (
        0.2 + (x - y).square() + (y + z).square()
    ) + 0.3 * torch.cos(5 * x * z)


def radial(x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    radius_squared = (x + 0.5 * y).square() + (y - z).square() + 0.5 * (z + x).square()
    return torch.exp(-0.7 * radius_squared) * torch.cos(8 * radius_squared + 2 * x * z)


def nested(x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    return torch.log1p(3 * (x * y - z).square()) * torch.sin(4 * (x + y * z)) + 0.5 * (
        1 + (y - x * z).square()
    ).sqrt() * torch.cos(5 * z + x)


EQUATIONS = (oscillatory, exponential, rational, radial, nested)


def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )


def build_models(seed: int) -> dict[str, nn.Module]:
    torch.manual_seed(seed)
    classical = ClassicalNN(3, 1, hidden_dim=500, output_bias=False)
    torch.manual_seed(seed)
    taylor = TaylorHyperNN(
        3, 1, hidden_dim=400, hyper_hidden_dim=5, predictor_output_bias=False
    )
    hyper_parameters = count_parameters(taylor.hyper_model)
    predictor_parameters = count_parameters(taylor.predictor)
    if count_parameters(classical) != count_parameters(taylor):
        raise ValueError("The models must have identical trainable parameter counts.")
    if 4 * hyper_parameters != predictor_parameters:
        raise ValueError(
            "The hypernetwork must have one quarter of the predictor's parameters."
        )
    return {"classical": classical, "taylor": taylor}


def fit(
    model: nn.Module,
    train: tuple[Tensor, Tensor],
    validation: tuple[Tensor, Tensor],
    seed: int,
    epochs: int,
) -> int:
    train_x, train_y = train
    val_x, val_y = validation
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batch_generator = torch.Generator().manual_seed(seed)
    best_loss = math.inf
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        batches = torch.randperm(len(train_x), generator=batch_generator).split(
            BATCH_SIZE
        )
        for indices in batches:
            optimizer.zero_grad()
            loss = (model(train_x[indices]) - train_y[indices]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        with torch.no_grad():
            val_loss = (model(val_x) - val_y).square().mean().item()
        if not math.isfinite(val_loss):
            raise FloatingPointError(
                f"Nonfinite validation loss at epoch {epoch}, seed {seed}."
            )
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return best_epoch


def run_benchmark(epochs: int, output: Path) -> None:
    torch.set_num_threads(2)
    sizes = (TRAIN_SIZE, VALIDATION_SIZE, TEST_SIZE)
    fields = ("equation", "seed", "model", "best_epoch", "test_rmse", "test_nrmse")
    print(
        "NRMSE is test RMSE divided by the standard deviation of test targets.",
        flush=True,
    )
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for equation in EQUATIONS:
            scores: dict[str, list[float]] = {"classical": [], "taylor": []}
            for seed in SEEDS:
                generator = torch.Generator().manual_seed(seed)
                inputs = 2 * torch.rand(sum(sizes), 3, generator=generator) - 1
                targets = equation(*inputs.unbind(dim=-1)).unsqueeze(-1)
                train_x, val_x, test_x = inputs.split(sizes)
                train_y, val_y, test_y = targets.split(sizes)
                center = train_y.mean()
                scale = (train_y - center).abs().max() / 0.8
                train = (train_x, (train_y - center) / scale)
                validation = (val_x, (val_y - center) / scale)

                for name, model in build_models(seed).items():
                    best_epoch = fit(model, train, validation, seed, epochs)
                    with torch.no_grad():
                        error = model(test_x) * scale + center - test_y
                        rmse = error.square().mean().sqrt().item()
                        nrmse = rmse / test_y.std(unbiased=False).item()
                    writer.writerow(
                        dict(
                            equation=equation.__name__,
                            seed=seed,
                            model=name,
                            best_epoch=best_epoch,
                            test_rmse=rmse,
                            test_nrmse=nrmse,
                        )
                    )
                    stream.flush()
                    scores[name].append(nrmse)
            summary = ", ".join(
                f"{name} {mean(values):.4f} +/- {stdev(values):.4f}"
                for name, values in scores.items()
            )
            print(f"{equation.__name__}: {summary}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.csv"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run_benchmark(args.epochs, args.output)
