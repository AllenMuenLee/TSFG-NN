"""Run paired equation benchmarks on high-residual or extrapolation test points."""

import argparse
import csv
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch import Tensor, nn

from benchmark import BATCH_SIZE, EQUATIONS, build_models

TRAIN_SIZE = 2000
ORDINARY_TEST_SIZE = 250
EXTREME_TEST_SIZE = 250
STRESS_POOL_SIZE = 32768
TEST_SPLITS = ("all", "ordinary", "extreme")
EXTRAPOLATION_SPLITS = ("all", "near", "far")
MODELS = ("classical", "taylor")
COLORS = ("#3A659A", "#CF621F")


def make_data(equation, seed: int, extrapolation: bool):
    generator = torch.Generator().manual_seed(seed)

    def sample_inputs(size: int, radius: float = 1.0) -> Tensor:
        return radius * (2 * torch.rand(size, 3, generator=generator) - 1)

    def evaluate(x: Tensor) -> Tensor:
        return equation(*x.unbind(-1)).unsqueeze(-1)

    def sample_shell(inner: float, outer: float, size: int) -> Tensor:
        accepted = []
        remaining = size
        while remaining:
            candidates = sample_inputs(4 * remaining, outer)
            shell = candidates[candidates.abs().amax(dim=-1) > inner][:remaining]
            accepted.append(shell)
            remaining -= len(shell)
        return torch.cat(accepted)

    def affine_design(x: Tensor) -> Tensor:
        return torch.cat((torch.ones_like(x[:, :1]), x), dim=1).double()

    train_x = sample_inputs(TRAIN_SIZE)
    train_y = evaluate(train_x)
    linear_fit = torch.linalg.lstsq(affine_design(train_x), train_y.double()).solution
    if extrapolation:
        near = sample_shell(1.0, 1.25, ORDINARY_TEST_SIZE)
        far = sample_shell(1.25, 1.5, EXTREME_TEST_SIZE)
        test_x = torch.cat((near, far))
        test_y = evaluate(test_x)
    else:
        ordinary = sample_inputs(ORDINARY_TEST_SIZE)
        pool = sample_inputs(STRESS_POOL_SIZE)
        pool_y = evaluate(pool)
        pool_residuals = (affine_design(pool) @ linear_fit - pool_y).abs()
        extreme = pool_residuals.flatten().topk(EXTREME_TEST_SIZE).indices
        test_x = torch.cat((ordinary, pool[extreme]))
        test_y = torch.cat((evaluate(ordinary), pool_y[extreme]))
    linear_residuals = (affine_design(test_x) @ linear_fit - test_y).abs().flatten()
    return train_x, train_y, test_x, test_y, linear_residuals


def train_model(
    model: nn.Module, train_x: Tensor, train_y: Tensor, seed: int, epochs: int
) -> list[float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        total_squared_error = torch.zeros((), dtype=torch.float64)
        for indices in torch.randperm(len(train_x), generator=generator).split(
            BATCH_SIZE
        ):
            optimizer.zero_grad()
            squared_error = (model(train_x[indices]) - train_y[indices]).square().sum()
            (squared_error / len(indices)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_squared_error += squared_error.detach()
        history.append(total_squared_error.item() / len(train_x))
    return history


def run_trial(job: tuple[int, int, int, bool]):
    equation_index, seed, epochs, extrapolation = job
    equation = EQUATIONS[equation_index]
    train_x, train_y, test_x, test_y, linear_residuals = make_data(
        equation, seed, extrapolation
    )
    center = train_y.mean()
    scale = (train_y - center).abs().max() / 0.8
    scaled_y = (train_y - center) / scale
    split_indices = (
        slice(None),
        slice(ORDINARY_TEST_SIZE),
        slice(ORDINARY_TEST_SIZE, None),
    )
    splits = EXTRAPOLATION_SPLITS if extrapolation else TEST_SPLITS
    losses, scores = [], []
    for name, model in build_models(seed + 1_000_000_000).items():
        history = train_model(model, train_x, scaled_y, seed + 2_000_000_000, epochs)
        identity = {"equation": equation.__name__, "seed": seed, "model": name}
        losses.extend(
            dict(identity, epoch=epoch, training_mse=loss)
            for epoch, loss in enumerate(history, 1)
        )
        with torch.inference_mode():
            errors = (model(test_x).double() * scale + center - test_y).abs().flatten()
        if not errors.isfinite().all():
            raise FloatingPointError(f"Nonfinite prediction in {identity}.")
        for split, indices in zip(splits, split_indices, strict=True):
            error = errors[indices]
            residuals = linear_residuals[indices]
            mse = error.square().mean().item()
            scores.append(
                dict(
                    identity,
                    split=split,
                    n=len(error),
                    mae=error.mean().item(),
                    mse=mse,
                    rmse=mse**0.5,
                    max_absolute_error=error.max().item(),
                    linear_mae=residuals.mean().item(),
                    linear_min_absolute_residual=residuals.min().item(),
                )
            )
    return losses, scores


def plot_results(
    output: Path,
    losses: list[dict],
    scores: list[dict],
    extrapolation: bool,
    styles: dict[str, tuple[str, str]] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    equations = [equation.__name__ for equation in EQUATIONS]
    labels = [equation.capitalize() for equation in equations]
    if styles is None:
        styles = {
            name: (name.capitalize(), color)
            for name, color in zip(MODELS, COLORS, strict=True)
        }
    model_styles = [(name, color) for name, (_, color) in styles.items()]
    legend = [Patch(color=color, label=label) for label, color in styles.values()]
    box_step = 0.68 / len(model_styles)
    shifts = (np.arange(len(model_styles)) - (len(model_styles) - 1) / 2) * box_step

    def plot_test_split(axes, split):
        for metric, ax in zip(("mae", "mse", "rmse"), axes, strict=True):
            for (model, color), shift in zip(model_styles, shifts, strict=True):
                series = [
                    [
                        row[metric]
                        for row in scores
                        if (row["split"], row["equation"], row["model"])
                        == (split, equation, model)
                        and np.isfinite(row[metric])
                    ]
                    for equation in equations
                ]
                ax.boxplot(
                    series,
                    positions=np.arange(len(equations)) + shift,
                    widths=box_step * 0.8,
                    manage_ticks=False,
                    patch_artist=True,
                    boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.55},
                    medianprops={"color": "#222222"},
                    flierprops={"marker": ".", "markeredgecolor": color, "alpha": 0.65},
                )
            ax.set(title=metric.upper(), yscale="log")
            ax.set_xticks(range(len(labels)), labels, rotation=24, ha="right")
            ax.grid(axis="y", alpha=0.2)
        axes[0].legend(
            handles=legend, loc="upper left", ncols=1 if len(legend) == 2 else 2
        )

    if extrapolation:
        fig, panels = plt.subplots(
            2, 3, figsize=(16, 9), layout="constrained", sharey="col"
        )
        plot_test_split(panels[0], "near")
        plot_test_split(panels[1], "far")
        panels[0, 0].set_ylabel("Near (max |coordinate| in (1, 1.25])")
        panels[1, 0].set_ylabel("Far (max |coordinate| in (1.25, 1.5])")
        fig.suptitle("Extrapolation errors across seeds")
        fig.savefig(output / "test_metrics_extrapolation.png", dpi=160)
        plt.close(fig)
        return

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for equation, ax in zip(equations, axes.flat):
        for model, color in model_styles:
            by_seed: dict[int, list[float]] = {}
            for row in losses:
                if row["equation"] == equation and row["model"] == model:
                    by_seed.setdefault(row["seed"], []).append(row["training_mse"])
            low, median, high = np.percentile(
                list(by_seed.values()), [10, 50, 90], axis=0
            )
            epochs = np.arange(1, len(median) + 1)
            ax.plot(epochs, median, color=color)
            ax.fill_between(epochs, low, high, color=color, alpha=0.18)
        ax.set(
            title=equation.capitalize(),
            xlabel="Epoch",
            ylabel="Scaled MSE",
            yscale="log",
        )
        ax.grid(axis="y", alpha=0.2)
    axes.flat[-1].set_axis_off()
    axes.flat[-1].legend(
        handles=legend, title="Median and 10th–90th percentiles", loc="center"
    )
    fig.suptitle("Training loss by equation")
    fig.savefig(output / "training_loss.png", dpi=160)
    plt.close(fig)

    titles = {
        "all": "All 500 test points",
        "ordinary": "250 ordinary test points",
        "extreme": "250 largest departures from the linear fit",
    }
    for split in TEST_SPLITS:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        plot_test_split(axes, split)
        fig.suptitle(f"Final test errors across seeds · {titles[split]}")
        fig.savefig(output / f"test_metrics_{split}.png", dpi=160)
        plt.close(fig)


def write_csv(destination: Path, rows: list[dict]) -> None:
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    output: Path, epochs: int, seed_count: int, workers: int, extrapolation: bool
) -> None:
    seeds = random.Random(20261128).sample(range(1_000_000_000), seed_count)
    jobs = [
        (index, seed, epochs, extrapolation)
        for index in range(len(EQUATIONS))
        for seed in seeds
    ]
    all_losses, all_scores = [], []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        for completed, (losses, scores) in enumerate(pool.map(run_trial, jobs), 1):
            all_losses.extend(losses)
            all_scores.extend(scores)
            if completed % seed_count == 0 or completed % 10 == 0:
                print(f"Completed {completed}/{len(jobs)} paired trials", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    if extrapolation:
        write_csv(output / "extrapolation_metrics.csv", all_scores)
    else:
        write_csv(output / "training_loss.csv", all_losses)
        write_csv(output / "test_metrics.csv", all_scores)
    plot_results(output, all_losses, all_scores, extrapolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, default=Path("stress_benchmark_results"))
    parser.add_argument("--extrapolation", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.seeds, args.workers) < 1:
        parser.error("--epochs, --seeds and --workers must be positive")
    run_benchmark(
        args.output, args.epochs, args.seeds, args.workers, args.extrapolation
    )
