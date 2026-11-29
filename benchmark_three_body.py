"""Forecast Brutus circular three-body trajectories on the original held-out orbits."""

import argparse
import hashlib
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Callable

import h5py
import torch
from torch import Tensor, nn

from benchmark import count_parameters
from benchmark_stress import write_csv
from three_body_models import DEGREES, FORMS, STATE_SIZE, PublishedGHNN, build_model

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET = DATA_DIR / "circ_3body_training.h5.1"
CHECKPOINT = DATA_DIR / "ghnn_circular_3body_nn1.json"
TRANSITIONS = 10
ROLLOUT_STEPS = 14
TRAIN_ORBITS = 200
TIME_STEP = 0.5
BATCH_SIZE = 256
STYLE = {
    "classical": ("Classical", "#4B5260"),
    "itransformer": ("iTransformer adaptation", "#77548A"),
    "ghnn": ("Published GHNN", "#B26A00"),
    "plain": ("Plain Taylor", "#3976B2"),
    "additive": ("Add exponential", "#178477"),
    "multiplicative": ("Multiply by exponential", "#BA5540"),
}
REFERENCES = ("classical", "itransformer", "ghnn")
_worker_rollout_truth = None


@lru_cache(maxsize=1)
def load_orbits() -> tuple[Tensor, Tensor, tuple[str, ...]]:
    if (
        hashlib.md5(DATASET.read_bytes(), usedforsecurity=False).hexdigest()
        != "e8416577e763f349eb18c314450c07af"
    ):
        raise ValueError("The dataset differs from the Zenodo snapshot.")
    with h5py.File(DATASET) as source:
        names = tuple(
            value.decode("ascii") for value in source["features/block0_items"][:]
        )

        def read(prefix: str) -> tuple[Tensor, Tensor]:
            x = torch.from_numpy(source[f"{prefix}features/block0_values"][:]).reshape(
                -1, TRANSITIONS, STATE_SIZE
            )
            y = torch.from_numpy(source[f"{prefix}labels/block0_values"][:]).reshape_as(
                x
            )
            groups = torch.from_numpy(
                source[f"{prefix}features/block1_values"][:]
            ).reshape(-1, TRANSITIONS)
            if not (groups == groups[:, :1]).all() or not torch.equal(
                x[:, 1:], y[:, :-1]
            ):
                raise ValueError(
                    "Expected consecutive, complete orbits in the dataset."
                )
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError("Nonfinite state in the source data.")
            return torch.cat((x[:, :1], y), dim=1), groups[:, 0]

        train, train_ids = read("")
        test, test_ids = read("test_")
    if len(train) != 4000 or len(test) != 500 or torch.isin(train_ids, test_ids).any():
        raise ValueError("Unexpected or overlapping official trajectory splits.")
    return train, test, names


def extend_test_orbits(test: Tensor) -> tuple[Tensor, float]:
    """Extend the measured states to t=7 with Newtonian dynamics for unit masses and G=1."""
    import numpy as np
    from scipy.integrate import solve_ivp

    def gravity(_, state):
        q, p = state.reshape(2, 3, 2)
        delta = q[None, :, :] - q[:, None, :]
        squared = (delta * delta).sum(axis=-1)
        np.fill_diagonal(squared, np.inf)
        acceleration = (delta * (squared**-1.5)[..., None]).sum(axis=1)
        return np.concatenate((p.ravel(), acceleration.ravel()))

    recorded_horizon = TRANSITIONS * TIME_STEP
    horizon = ROLLOUT_STEPS * TIME_STEP
    checkpoints = np.arange(TRANSITIONS, ROLLOUT_STEPS + 1) * TIME_STEP
    extended = []
    for orbit in test.numpy():
        solved = solve_ivp(
            gravity,
            (recorded_horizon - TIME_STEP, horizon),
            orbit[-2],
            method="DOP853",
            t_eval=checkpoints,
            rtol=1e-11,
            atol=1e-12,
        )
        if not solved.success or not np.isfinite(solved.y).all():
            raise ValueError("Numerical continuation did not finish a held-out orbit.")
        extended.append(solved.y.T)
    extended = torch.from_numpy(np.stack(extended))
    max_overlap_error = (extended[:, 0] - test[:, -1]).abs().max().item()
    if max_overlap_error > 1e-6:
        raise ValueError(
            f"Extension does not match Brutus at t=5: {max_overlap_error:.6g}."
        )
    return torch.cat((test, extended[:, 1:]), dim=1), max_overlap_error


def initialize_worker(rollout_truth) -> None:
    global _worker_rollout_truth
    torch.set_num_threads(1)
    _worker_rollout_truth = torch.from_numpy(rollout_truth)


def fit(model: nn.Module, x: Tensor, y: Tensor, seed: int, epochs: int) -> list[float]:
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []
    for _ in range(epochs):
        total = 0.0
        batches = torch.randperm(len(x), generator=generator).split(BATCH_SIZE)
        for indices in batches:
            optimizer.zero_grad()
            loss = (model(x[indices]) - y[indices]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item() * len(indices)
        losses.append(total / len(x))
    return losses


def errors(prediction: Tensor, target: Tensor) -> dict[str, float]:
    if not len(target):
        return {
            metric: math.nan
            for metric in ("mae", "mse", "rmse", "position_rmse", "momentum_rmse")
        }
    diff = prediction - target
    mse = diff.square().mean().item()
    return dict(
        mae=diff.abs().mean().item(),
        mse=mse,
        rmse=math.sqrt(mse),
        position_rmse=diff[..., :6].square().mean().sqrt().item(),
        momentum_rmse=diff[..., 6:].square().mean().sqrt().item(),
    )


@torch.inference_mode()
def evaluate(
    forecast: Callable[[Tensor], Tensor] | None,
    test: Tensor,
    identity: dict,
    limit: float,
) -> tuple[dict, list[dict]]:
    x = test[:, :TRANSITIONS].reshape(-1, STATE_SIZE)
    y = test[:, 1 : TRANSITIONS + 1].reshape_as(x)
    prediction = forecast(x) if forecast is not None else torch.full_like(x, math.nan)
    finite = prediction.isfinite().all(dim=-1)
    first = dict(
        identity,
        transitions=len(x),
        finite_fraction=finite.double().mean().item(),
        **errors(prediction[finite], y[finite]),
    )
    current = test[:, 0].clone()
    alive = torch.ones(len(test), dtype=torch.bool)
    rollout = []
    for step in range(1, test.shape[1]):
        if forecast is None:
            alive.fill_(False)
        elif alive.any():
            predicted = forecast(current[alive])
            positions = alive.nonzero().flatten()
            keep = predicted.isfinite().all(dim=-1) & (
                predicted.abs().amax(dim=-1) <= limit
            )
            alive[positions[~keep]] = False
            current[positions[keep]] = predicted[keep]
        rollout.append(
            dict(
                identity,
                step=step,
                time=step * TIME_STEP,
                trajectories=len(test),
                completion_fraction=alive.double().mean().item(),
                **errors(current[alive], test[alive, step]),
            )
        )
    return first, rollout


def run_trial(job: tuple[int, str, int, int]) -> tuple[dict, list[dict], list[float]]:
    seed, form, degree, epochs = job
    train, test, _ = load_orbits()
    if _worker_rollout_truth is not None:
        test = _worker_rollout_truth
    selected = torch.randperm(
        len(train), generator=torch.Generator().manual_seed(seed)
    )[:TRAIN_ORBITS]
    chosen = train[selected]
    x = chosen[:, :-1].reshape(-1, STATE_SIZE)
    y = chosen[:, 1:].reshape_as(x)
    # Use the same train-only physical scales and residual prediction for every local learner.
    scales = chosen.reshape(-1, 2, 6).abs().amax(dim=(0, 2)).repeat_interleave(6) * 1.1
    model = build_model(form, degree, seed + 1_000_000_000)
    try:
        losses = fit(
            model,
            (x / scales).float(),
            ((y - x) / scales).float(),
            seed + 2_000_000_000,
            epochs,
        )
    except RuntimeError as error:
        if "non-finite" not in str(error):
            raise
        losses = []
    model.eval().double()

    def forecast(state: Tensor) -> Tensor:
        return state + model(state / scales) * scales

    identity = dict(
        form=form,
        degree=degree or "",
        seed=seed,
        parameters=count_parameters(model),
        train_transitions=len(x),
        status="ok" if losses else "nonfinite_training",
    )
    one_step, rollout = evaluate(
        forecast if losses else None, test, identity, 100 * scales.max().item()
    )
    return one_step, rollout, losses


def run_reference(rollout_truth: Tensor | None = None) -> tuple[dict, list[dict]]:
    train, test, names = load_orbits()
    model = PublishedGHNN(CHECKPOINT)
    if model.feature_names != names:
        raise ValueError("The reference expects a different coordinate order.")
    # The downloaded checkpoint was trained by its authors on the full official training split.
    identity = dict(
        form="ghnn",
        degree="",
        seed="",
        parameters=model.parameter_count,
        train_transitions=len(train) * TRANSITIONS,
        status="published_checkpoint",
    )
    return evaluate(
        model,
        test if rollout_truth is None else rollout_truth,
        identity,
        110 * train.abs().max().item(),
    )


def create_plots(
    output: Path, results: list[dict], rollouts: list[dict], histories: dict
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    def values(rows, form, degree, metric):
        return [
            row[metric]
            for row in rows
            if (row["form"], row["degree"]) == (form, degree)
        ]

    def median(samples):
        numeric = [sample for sample in samples if math.isfinite(sample)]
        return np.median(numeric) if numeric else math.nan

    final_step = max(row["step"] for row in rollouts)
    final = [row for row in rollouts if row["step"] == final_step]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    panels = (
        (results, "rmse", "One-step RMSE"),
        (final, "rmse", f"Rollout RMSE at t={final[0]['time']:g} among survivors"),
        (final, "completion_fraction", "Trajectories completing the rollout"),
    )
    for (rows, metric, title), ax in zip(panels, axes, strict=True):
        for form in REFERENCES:
            label, color = STYLE[form]
            ax.axhline(
                median(values(rows, form, "", metric)),
                ls="--",
                color=color,
                label=label,
            )
        for form in FORMS:
            label, color = STYLE[form]
            ax.plot(
                DEGREES,
                [median(values(rows, form, d, metric)) for d in DEGREES],
                marker="o",
                label=label,
                color=color,
            )
        ax.set(title=title, xticks=DEGREES, xlabel="Polynomial degree")
        if metric == "rmse":
            ax.set_yscale("log")
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0, 1.04)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Brutus three-body forecast on 500 held-out orbits")
    fig.savefig(output / "forecast_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained", sharey=True)
    timeline = sorted({row["time"] for row in rollouts})
    curves_by_time = {
        time: [row for row in rollouts if row["time"] == time] for time in timeline
    }
    degree_colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.82, len(DEGREES)))
    for form, ax in zip(FORMS, axes, strict=True):
        for degree, color in zip(DEGREES, degree_colors, strict=True):
            curve = [
                median(values(curves_by_time[time], form, degree, "rmse"))
                for time in timeline
            ]
            ax.plot(timeline, curve, color=color, label=f"Degree {degree}")
        for reference in REFERENCES:
            label, color = STYLE[reference]
            curve = [
                median(values(curves_by_time[time], reference, "", "rmse"))
                for time in timeline
            ]
            ax.plot(timeline, curve, "--", color=color, label=label)
        ax.axvline(TRANSITIONS * TIME_STEP, color="#777777", linestyle=":")
        ax.set(title=STYLE[form][0], xlabel="Forecast time", yscale="log")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("State RMSE among surviving orbits")
    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, fontsize=8, ncols=2, loc="lower right")
    fig.suptitle(
        "Open-loop forecast error · dotted line marks the end of the training horizon"
    )
    fig.savefig(output / "rollout_by_time.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 7), layout="constrained", sharex=True, sharey=True
    )
    for degree, ax in zip(DEGREES, axes.flat):
        for form in ("classical", "itransformer", *FORMS):
            label, color = STYLE[form]
            histories_at_degree = histories.get(
                (form, "" if form in REFERENCES else degree), []
            )
            if histories_at_degree:
                curve = np.median(histories_at_degree, axis=0)
                ax.plot(np.arange(1, len(curve) + 1), curve, label=label, color=color)
        ax.set(
            title=f"Degree {degree}",
            xlabel="Epoch",
            ylabel="Normalized MSE",
            yscale="log",
        )
        ax.grid(axis="y", alpha=0.25)
    axes.flat[-1].set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center")
    fig.suptitle("Median training loss across seeds")
    fig.savefig(output / "training_loss.png", dpi=160)
    plt.close(fig)


def run(output: Path, workers: int, seed_count: int, epochs: int) -> None:
    torch.set_num_threads(1)
    _, test, _ = load_orbits()
    rollout_truth, overlap = extend_test_orbits(test)
    print(
        f"DOP853 continuation agrees with Brutus at t=5 within {overlap:.3g}",
        flush=True,
    )
    reference, reference_rollout = run_reference(rollout_truth)
    print(f"Published GHNN check: one-step RMSE {reference['rmse']:.8g}", flush=True)
    seeds = random.Random(20261128).sample(range(1_000_000_000), 50)[:seed_count]
    configs = [
        ("classical", 0),
        ("itransformer", 0),
        *((form, degree) for degree in DEGREES for form in FORMS),
    ]
    jobs = [(seed, form, degree, epochs) for seed in seeds for form, degree in configs]
    results, rollouts, rows, histories = [reference], reference_rollout, [], {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker,
        initargs=(rollout_truth.numpy(),),
    ) as pool:
        for done, (result, rollout, losses) in enumerate(pool.map(run_trial, jobs), 1):
            results.append(result)
            rollouts.extend(rollout)
            if losses:
                histories.setdefault((result["form"], result["degree"]), []).append(
                    losses
                )
                rows.extend(
                    dict(
                        form=result["form"],
                        degree=result["degree"],
                        seed=result["seed"],
                        epoch=epoch,
                        mse=loss,
                    )
                    for epoch, loss in enumerate(losses, 1)
                )
            if done % 25 == 0 or done == len(jobs):
                print(
                    f"Completed {done}/{len(jobs)} locally trained forecasts",
                    flush=True,
                )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "one_step_metrics.csv", results)
    write_csv(output / "rollout_metrics.csv", rollouts)
    write_csv(output / "training_loss.csv", rows)
    create_plots(output, results, rollouts, histories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--output", type=Path, default=Path("three_body_results"))
    args = parser.parse_args()
    if min(args.workers, args.seeds, args.epochs) < 1 or args.seeds > 25:
        parser.error("Use positive worker and epoch counts and between 1 and 25 seeds.")
    run(args.output, args.workers, args.seeds, args.epochs)
