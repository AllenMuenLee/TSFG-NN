"""Compare Taylor variants on the original paired stress and extrapolation data."""

import argparse
import csv
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor

from benchmark import EQUATIONS, count_parameters
from benchmark_stress import (
    EXTRAPOLATION_SPLITS,
    ORDINARY_TEST_SIZE,
    TEST_SPLITS,
    make_data,
    plot_results,
    train_model,
    write_csv,
)
from taylor_hyper_nn import TaylorHyperNN

VARIANTS = {
    "additive": dict(correction="additive", hyper_hidden_dim=5),
    "multiplicative": dict(correction="multiplicative", hyper_hidden_dim=5),
    "degree_10": dict(
        polynomial_degree=10, hyper_hidden_dim=8, hyper_second_hidden_dim=8
    ),
    "degree_5": dict(polynomial_degree=5, hyper_hidden_dim=17),
}
LOW_DEGREE_VARIANTS = {
    "degree_1": dict(polynomial_degree=1, hyper_hidden_dim=41),
    "degree_2": dict(
        polynomial_degree=2, hyper_hidden_dim=14, hyper_second_hidden_dim=16
    ),
    "degree_3": dict(
        polynomial_degree=3, hyper_hidden_dim=7, hyper_second_hidden_dim=19
    ),
}
DEGREE_FIVE_CORRECTIONS = {
    "degree_5_additive": dict(
        polynomial_degree=5, correction="additive", hyper_hidden_dim=13
    ),
    "degree_5_multiplicative": dict(
        polynomial_degree=5,
        correction="multiplicative",
        hyper_hidden_dim=13,
        hyper_second_hidden_dim=10,
    ),
}
STYLES = {
    "classical": ("Classical", "#566475"),
    "taylor": ("Taylor degree 19", "#CF621F"),
    "additive": ("Add exponential", "#168575"),
    "multiplicative": ("Multiply by exponential", "#8958A3"),
    "degree_10": ("Taylor degree 10", "#316EBC"),
    "degree_5": ("Taylor degree 5", "#AB780F"),
}
LOW_DEGREE_STYLES = {
    "classical": STYLES["classical"],
    "degree_1": ("Taylor degree 1", "#168575"),
    "degree_2": ("Taylor degree 2", "#8958A3"),
    "degree_3": ("Taylor degree 3", "#B54778"),
    "degree_5": STYLES["degree_5"],
    "degree_10": STYLES["degree_10"],
    "taylor": STYLES["taylor"],
}
DEGREE_FIVE_STYLES = {
    "classical": STYLES["classical"],
    "degree_2": LOW_DEGREE_STYLES["degree_2"],
    "degree_5": STYLES["degree_5"],
    "degree_5_additive": ("Degree 5 + exponential", "#168575"),
    "degree_5_multiplicative": ("Degree 5 × exponential", "#316EBC"),
}
EXPERIMENTS = {
    "original": (
        VARIANTS,
        STYLES,
        "stress_benchmark_results",
        "taylor_variant_results",
    ),
    "low_degrees": (
        LOW_DEGREE_VARIANTS,
        LOW_DEGREE_STYLES,
        "taylor_variant_results",
        "taylor_low_degree_results",
    ),
    "degree_five_corrections": (
        DEGREE_FIVE_CORRECTIONS,
        DEGREE_FIVE_STYLES,
        "taylor_low_degree_results",
        "taylor_degree5_correction_results",
    ),
}


def build_variant(name: str, seed: int) -> TaylorHyperNN:
    variant_options = VARIANTS | LOW_DEGREE_VARIANTS | DEGREE_FIVE_CORRECTIONS
    torch.manual_seed(seed)
    model = TaylorHyperNN(
        3, 1, hidden_dim=400, predictor_output_bias=False, **variant_options[name]
    )
    if (
        count_parameters(model.hyper_model) != 500
        or count_parameters(model.predictor) != 2000
    ):
        raise ValueError(f"{name} violates the shared 500 + 2,000 parameter budget.")
    return model


@torch.inference_mode()
def evaluate_errors(
    model: TaylorHyperNN, x: Tensor, y: Tensor, center: Tensor, scale: Tensor
) -> tuple[Tensor, str]:
    predictions = model(x).double()
    status = "ok"
    if not predictions.isfinite().all():
        predictions = deepcopy(model).double()(x.double())
        status = "float64_retry"
    errors = (predictions * scale + center - y).abs().flatten()
    return errors, status


def run_trial(job: tuple[int, int, str, int]):
    equation_index, seed, name, epochs = job
    equation = EQUATIONS[equation_index]
    train_x, train_y, test_x, test_y, linear_residuals = make_data(
        equation, seed, False
    )
    _, _, extra_x, extra_y, extra_residuals = make_data(equation, seed, True)
    center = train_y.mean()
    scale = (train_y - center).abs().max() / 0.8
    model = build_variant(name, seed + 1_000_000_000)
    identity = dict(equation=equation.__name__, seed=seed, model=name)
    try:
        history = train_model(
            model, train_x, (train_y - center) / scale, seed + 2_000_000_000, epochs
        )
    except RuntimeError as error:
        if "non-finite" not in str(error):
            raise
        history = []

    losses = [
        dict(identity, epoch=epoch, training_mse=mse)
        for epoch, mse in enumerate(history, 1)
    ]
    groups = (
        (test_x, test_y, linear_residuals, TEST_SPLITS),
        (extra_x, extra_y, extra_residuals, EXTRAPOLATION_SPLITS),
    )
    indices = (slice(None), slice(ORDINARY_TEST_SIZE), slice(ORDINARY_TEST_SIZE, None))
    scores = []
    for x, y, residuals, splits in groups:
        if history:
            errors, status = evaluate_errors(model, x, y, center, scale)
        else:
            errors, status = torch.full((len(y),), math.inf), "nonfinite_training"
        group_scores = []
        for split, index in zip(splits, indices, strict=True):
            error = errors[index]
            linear = residuals[index]
            mse = error.square().mean().item()
            mae = error.mean().item()
            maximum = error.max().item()
            split_status = status
            if status != "nonfinite_training" and not math.isfinite(mse):
                split_status = "nonfinite_test_metric"
            group_scores.append(
                dict(
                    identity,
                    split=split,
                    n=len(error),
                    mae=mae,
                    mse=mse,
                    rmse=mse**0.5,
                    max_absolute_error=maximum,
                    linear_mae=linear.mean().item(),
                    linear_min_absolute_residual=linear.min().item(),
                    status=split_status,
                )
            )
        scores.append(group_scores)
    return losses, scores


def read_baseline(
    path: Path, seeds: set[int], models: set[str], epochs: int | None = None
) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = []
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            if seed not in seeds or row["model"] not in models:
                continue
            if epochs is None:
                for metric in (
                    "mae",
                    "mse",
                    "rmse",
                    "max_absolute_error",
                    "linear_mae",
                    "linear_min_absolute_residual",
                ):
                    row[metric] = float(row[metric])
                row.update(n=int(row["n"]))
                row.setdefault("status", "ok")
            else:
                epoch = int(row["epoch"])
                if epoch > epochs:
                    continue
                row.update(epoch=epoch, training_mse=float(row["training_mse"]))
            rows.append(dict(row, seed=seed))
        return rows


def run_benchmark(
    output: Path | None, workers: int, experiment: str = "original"
) -> None:
    seeds = random.Random(20261128).sample(range(1_000_000_000), 50)
    epochs = 80
    variants, styles, baseline_name, default_output = EXPERIMENTS[experiment]
    output = output or Path(default_output)
    baseline = Path(__file__).resolve().parent / baseline_name
    reference_models = set(styles) - set(variants)
    losses = read_baseline(
        baseline / "training_loss.csv", set(seeds), reference_models, epochs
    )
    in_domain = read_baseline(
        baseline / "test_metrics.csv", set(seeds), reference_models
    )
    extrapolation = read_baseline(
        baseline / "extrapolation_metrics.csv", set(seeds), reference_models
    )
    reference_count = len(EQUATIONS) * len(seeds) * len(reference_models)
    if (len(losses), len(in_domain), len(extrapolation)) != (
        reference_count * epochs,
        reference_count * len(TEST_SPLITS),
        reference_count * len(EXTRAPOLATION_SPLITS),
    ):
        raise ValueError("The original 50-seed benchmark CSVs are incomplete.")
    jobs = [
        (index, seed, variant, epochs)
        for index in range(len(EQUATIONS))
        for seed in seeds
        for variant in variants
    ]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        for completed, (new_losses, scores) in enumerate(pool.map(run_trial, jobs), 1):
            losses.extend(new_losses)
            in_domain.extend(scores[0])
            extrapolation.extend(scores[1])
            if completed % 50 == 0:
                print(f"Completed {completed}/{len(jobs)} variant runs", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "training_loss.csv", losses)
    write_csv(output / "test_metrics.csv", in_domain)
    write_csv(output / "extrapolation_metrics.csv", extrapolation)
    plot_results(output, losses, in_domain, False, styles)
    plot_results(output, losses, extrapolation, True, styles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--low-degrees",
        dest="experiment",
        action="store_const",
        const="low_degrees",
        help="Run degrees 1, 2 and 3.",
    )
    modes.add_argument(
        "--degree-five-corrections",
        dest="experiment",
        action="store_const",
        const="degree_five_corrections",
        help="Run degree 5 with each exponential correction.",
    )
    parser.set_defaults(experiment="original")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run_benchmark(args.output, args.workers, args.experiment)
