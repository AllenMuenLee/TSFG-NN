"""Select the conventional MLP activation on disjoint development samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from statistics import mean

import torch

from .math_data import math_splits, tasks
from .model_factory import ACTIVATIONS, budget_for, build
from .sources import ROOT
from .training import (
    epsilon_from_train,
    fit,
    relative_loss,
    tensor_data,
    write_csv,
    write_json,
)

DEVELOPMENT_TASKS = ("Special_jv", "feynman_I_29_16", "feynman_III_14_14")
DEVELOPMENT_SEED = 10671
DEVELOPMENT_EPOCHS = 50
DIRECTORY = ROOT / "results" / "development"


def initialize():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def trial(job):
    dataset, candidate = job
    output = DIRECTORY / dataset / candidate
    result_path = output / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    model = "mlp"
    task = tasks()[dataset]
    _, configs = budget_for((model,), len(task.variables), 1, False)
    row = dict(dataset=dataset, candidate=candidate, seed=DEVELOPMENT_SEED, status="ok")
    config = configs[model]
    if config is None:
        row.update(status="infeasible", validation_loss=None)
    else:
        dtype, device = torch.float64, "cpu"
        splits, _, _, _ = math_splits(task, DEVELOPMENT_SEED, validation_only=True)
        epsilon = torch.tensor(epsilon_from_train(splits["train"][1]), dtype=dtype)
        train, val = [
            tensor_data(splits[name], device, dtype, False)
            for name in ("train", "validation")
        ]
        row.update(
            parameters=config["parameters"],
            widths=config["widths"],
            epochs_limit=DEVELOPMENT_EPOCHS,
        )
        network = build(
            model,
            len(task.variables),
            1,
            config | {"activation": candidate},
            DEVELOPMENT_SEED,
            dtype,
            device,
        )
        try:
            row.update(
                fit(
                    network,
                    train,
                    val,
                    lambda p, t: relative_loss(p, t, epsilon),
                    DEVELOPMENT_SEED,
                    output,
                    device,
                    dtype,
                    DEVELOPMENT_EPOCHS,
                )
            )
        except FloatingPointError as exc:
            row.update(status="diverged", validation_loss=None, error=str(exc))
    write_json(result_path, row)
    return row


def select(workers):
    candidates = tuple(ACTIVATIONS)
    jobs = [(task, model) for task in DEVELOPMENT_TASKS for model in candidates]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for row in pool.map(trial, jobs, chunksize=1):
            print(row, flush=True)
            rows.append(row)
    write_csv(DIRECTORY / "validation_runs.csv", rows)
    write_json(DIRECTORY / "validation_runs.json", rows)
    scores = {}
    for name in candidates:
        candidate_rows = [row for row in rows if row["candidate"] == name]
        ok = [row["validation_loss"] for row in candidate_rows if row["status"] == "ok"]
        scores[name] = {
            "failed": len(candidate_rows) - len(ok),
            "mean_validation_loss": mean(ok) if ok else None,
        }

    def order(name):
        loss = scores[name]["mean_validation_loss"]
        return scores[name]["failed"], loss if loss is not None else math.inf, name

    chosen = {
        "activation": min(ACTIVATIONS, key=order),
        "tasks": DEVELOPMENT_TASKS,
        "seed": DEVELOPMENT_SEED,
        "max_epochs": DEVELOPMENT_EPOCHS,
        "criterion": "Fewer validation failures, then lower mean relative validation loss across development tasks.",
        "scores": scores,
    }
    write_json(DIRECTORY / "selection.json", chosen)
    print(chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    select(args.workers)
