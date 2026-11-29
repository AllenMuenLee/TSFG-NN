"""Freeze, smoke-test and execute the Phase 1 benchmark in stage order."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from .classification_data import (
    CLASS_SOURCES,
    CLASS_TASKS,
    classification_splits,
    read_classification,
)
from .math_data import (
    EXTRA_SIZE,
    ROUND_ONE_SIZES,
    SIZES,
    TRAIN_TEST_SIZES,
    math_splits,
    special_tasks,
    tasks,
)
from .model_factory import (
    ACTIVATION_NETWORK,
    ACTIVATIONS,
    DEFAULT_TAYLOR,
    PROGRESSIVE_TAYLOR,
    ROUND_ONE_TAYLOR,
    SPLINE_GRID,
    SPLINE_ORDER,
    budget_for,
    build,
)
from .select import DIRECTORY as DEVELOPMENT
from .select import initialize
from .sources import CACHE, EXCLUDED, KAN, PMLB, ROOT, SRBENCH
from .training import (
    PROTOCOL,
    atomic,
    classification_loss,
    classification_metrics,
    epsilon_from_train,
    fit,
    predict,
    regression_metrics,
    relative_loss,
    run_lock,
    tensor_data,
    write_csv,
    write_json,
)

SEEDS = tuple(range(25))
ROUND_ONE_EPOCHS = 100
RESULTS = ROOT / "results"
BASELINES = ("mlp", "bspline_kan", "bspline_mlp")
ROUND_ONE_MODELS = (*BASELINES, *ROUND_ONE_TAYLOR, ACTIVATION_NETWORK)
# Round 1 rerun with the progressive-order TaylorHyperNN in place of the
# fixed-degree configurations. Other models and protocol are unchanged.
ROUND_ONE_PROGRESSIVE_MODELS = (*BASELINES, *PROGRESSIVE_TAYLOR, ACTIVATION_NETWORK)
ROUND_ONE_SCOPES = ("round-one", "round-one-progressive")
SMOKE_REGRESSION = {"feynman_I_29_16", "strogatz_shearflow1"}
MATH_FAMILIES = {
    "Special_ellipkinc": "Incomplete elliptic integral",
    "Special_jv": "Bessel derivative",
    "Special_lpmv1": "Associated Legendre function",
    "Special_sphharm02": "Spherical harmonic",
    "feynman_I_18_4": "Rational algebraic expression",
    "feynman_I_40_1": "Exponential expression",
    "feynman_I_18_12": "Trigonometric expression",
    "strogatz_lv1": "Coupled polynomial ODE rate",
}
# The source magnitudes of Dry Bean and PCM16 waveforms can overflow float32
# at degree 15. Apply the same precision to all models within each task.
CLASS_FLOAT64 = {"dry_bean", "speech_commands"}
MICROBATCH_SIZES = {"speech_commands": 16}


def dtype_for(dataset, stage):
    return (
        torch.float32 if stage == 4 and dataset not in CLASS_FLOAT64 else torch.float64
    )


def read_json(path):
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))


def model_label(model, activation):
    labels = {
        "mlp": f"MLP ({activation.upper()})",
        "bspline_kan": "B-spline KAN",
        "bspline_mlp": "B-spline MLP",
        ACTIVATION_NETWORK: "Activation Network (independent reproduction)",
    }
    if growth := PROGRESSIVE_TAYLOR.get(model):
        return (
            f"TaylorHyperNN progressive order {growth['starting_order']}→{growth['max_order']} "
            f"(+{growth['delta']}, patience {growth['patience']})"
        )
    return labels.get(
        model, "TaylorHyperNN " + model.removeprefix("taylor_").replace("_", " ")
    )


def stage_of(group):
    return {"kanbefair": 2, "classification": 4}.get(group, 3)


def protocol_audit():
    x = np.array([[0.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    epsilon = epsilon_from_train(x)
    np.testing.assert_allclose(epsilon, [0.01 * math.sqrt(25 / 3), 0.01], rtol=1e-15)
    y = torch.tensor([[0.0, -2.0], [4.0, 0.0]], dtype=torch.float64)
    delta = torch.tensor([[0.05, 1.0], [-1.0, 0.1]], dtype=torch.float64)
    expected = np.mean([(0.05 / epsilon[0]) ** 2, 0.25, 0.0625, 100.0])
    assert math.isclose(
        relative_loss(y + delta, y, torch.tensor(epsilon)).item(), expected
    )
    logits = torch.log(torch.tensor([[0.25, 0.75], [0.4, 0.6]], dtype=torch.float64))
    loss, error = classification_metrics(torch.tensor([1, 0]), logits)
    assert math.isclose(loss, 0.425) and error == 50.0
    assert regression_metrics(np.array([[2.0]]), np.array([[3.0]]), epsilon[:1]) == {
        "evaluation_loss": 0.25,
        "rmse": 1.0,
        "mae": 1.0,
        "mse": 1.0,
    }


def manifest_row(task):
    return dict(
        dataset=task.name,
        source_group=task.group,
        input_dim=len(task.variables),
        output_dim=1,
        input_variables=task.variables,
        ground_truth_equation=task.equation,
        original_sampling_distribution=task.distribution,
        validated_mathematical_domain=task.valid_domain,
        training_domain=task.bounds
        or "Per-seed extrema of the training-only fixed input rows",
        extrapolation_domain="Per-seed domain records in domain_manifest.json and domains/",
        source=task.source,
        duplicate_of=task.duplicate_of,
        source_rows=len(task.fixed) if task.fixed is not None else None,
    )


def write_pair(directory, name, rows, columns=()):
    write_json(directory / f"{name}.json", rows)
    flat = [
        {
            key: json.dumps(value) if isinstance(value, (list, tuple, dict)) else value
            for key, value in row.items()
        }
        for row in rows
    ]
    write_csv(directory / f"{name}.csv", flat, columns)


def prepare(out, scope, parameter_cap=None, train_test=False, exclude_model=None):
    protocol_audit()
    round_one = scope in ROUND_ONE_SCOPES
    models = (
        ROUND_ONE_PROGRESSIVE_MODELS
        if scope == "round-one-progressive"
        else ROUND_ONE_MODELS
        if round_one
        else (*BASELINES, *DEFAULT_TAYLOR)
    )
    models = tuple(name for name in models if name != exclude_model)
    selection = {
        "taylor": [name for name in models if name.startswith("taylor_")],
        "taylor_selection": "user_specified",
    }
    protocol = PROTOCOL.copy()
    seeds = (0, 1, 2) if round_one else SEEDS
    sizes = TRAIN_TEST_SIZES if train_test else SIZES
    if round_one:
        sizes = ROUND_ONE_SIZES
        protocol["epochs"] = ROUND_ONE_EPOCHS
        protocol.pop("patience")
        protocol["checkpoint_selection"] = "lowest_validation_loss"
    if train_test:
        selection.update(activation="relu", activation_selection="carried_forward")
        protocol.pop("patience")
        protocol["checkpoint_selection"] = "final_epoch"
    elif round_one:
        selection.update(activation="relu", activation_selection="carried_forward")
    else:
        development = read_json(DEVELOPMENT / "selection.json")
        if not development:
            raise SystemExit(
                "Run development selection before preparing the final plan."
            )
        selection.update(
            {
                key: development[key]
                for key in ("activation", "tasks", "seed", "max_epochs", "criterion")
            }
        )
        selection["scores"] = {
            name: development["scores"][name] for name in ACTIVATIONS
        }
    equations = [] if round_one else read_json(CACHE / "equation_reference_audit.json")
    if not round_one and not equations:
        raise SystemExit(
            "Run the source equation audit before preparing the final plan."
        )
    invalid = {row["dataset"] for row in equations if row["mismatches"]}
    if invalid:
        raise ValueError(f"Reference equation mismatch: {sorted(invalid)}")
    existing = read_json(out / "experiment_plan.json")
    added = [name for name in models if existing and name not in existing["model_ids"]]
    if existing:
        if existing.get("scope", "full") != scope:
            raise ValueError(
                "The output directory already contains a different benchmark scope"
            )
        if existing.get("parameter_cap") != parameter_cap:
            raise ValueError(
                "The output directory already contains a different parameter budget"
            )
        if existing.get("train_test", False) != train_test:
            raise ValueError(
                "The output directory already contains a different split protocol"
            )
        if existing["selection"] != selection or [
            name for name in models if name not in added
        ] != existing["model_ids"]:
            raise ValueError(
                "The frozen selection differs from the current validation result"
            )
        if not added:
            print(existing["counts"], flush=True)
            return existing
        # Extend a frozen plan with new models only. Recompute the whole plan,
        # then require identical settings for every model that was already
        # frozen so completed runs stay valid and only new models are pending.
        print(f"Extending the frozen plan with {added}", flush=True)
    math_tasks = {task.name: task for task in special_tasks()} if round_one else tasks()
    classification_tasks = CLASS_TASKS if scope == "full" else {}
    if scope == "math-eight":
        inventory = [
            dict(manifest_row(math_tasks[name]), function_family=family)
            for name, family in MATH_FAMILIES.items()
        ]
        assert all(not row["duplicate_of"] for row in inventory)
    else:
        inventory = [manifest_row(task) for task in math_tasks.values()]
    for dataset, (inputs, outputs, representation) in classification_tasks.items():
        labels = read_classification(dataset)[4]
        splits, _ = classification_splits(dataset, 0)
        inventory.append(
            dict(
                dataset=dataset,
                source_group="classification",
                input_dim=inputs,
                output_dim=outputs,
                source=CLASS_SOURCES[dataset],
                class_labels=labels,
                original_sampling_distribution=representation,
                partition_sizes_seed_0={
                    name: len(value[0]) for name, value in splits.items()
                },
            )
        )
    configurations, domains, counts = [], [], {}
    for row in inventory:
        if row.get("duplicate_of"):
            continue
        dataset, group, inputs, outputs = (
            row[key] for key in ("dataset", "source_group", "input_dim", "output_dim")
        )
        stage = stage_of(group)
        budget, model_configs = budget_for(
            models, inputs, outputs, stage == 4, parameter_cap=parameter_cap
        )
        for name, config in model_configs.items():
            if config is not None:
                dtype = dtype_for(dataset, stage)
                build(
                    name,
                    inputs,
                    outputs,
                    config | {"activation": selection["activation"]},
                    0,
                    dtype,
                    "cpu",
                )
            configurations.append(
                dict(
                    stage=stage,
                    dataset=dataset,
                    model=name,
                    input_dim=inputs,
                    output_dim=outputs,
                    budget=budget,
                    **(config or {"widths": None, "parameters": None}),
                )
            )
        count = counts.setdefault(
            str(stage), dict(datasets=0, requested_runs=0, feasible_training_runs=0)
        )
        count["datasets"] += 1
        count["requested_runs"] += len(models) * len(seeds)
        count["feasible_training_runs"] += sum(
            config is not None for config in model_configs.values()
        ) * len(seeds)
        if stage < 4:
            task = math_tasks[dataset]
            # Verify every seed's data before training, including every extreme
            # direction and the fixed-data, training-only ODE domain bounds.
            for seed in seeds:
                splits, _, bounds, extra = math_splits(
                    task, seed, train_test=train_test, sizes=sizes
                )
                baseline = dict(
                    dataset=dataset,
                    seed=seed,
                    domain="in_domain",
                    kind="in_domain",
                    available=True,
                    samples=len(splits["in_domain"][0]),
                    intervals=bounds,
                    directions=[0] * inputs,
                    reason=None,
                )
                domains.extend(
                    [
                        baseline,
                        *[
                            dict(
                                item,
                                dataset=dataset,
                                seed=seed,
                                samples=len(splits[item["domain"]][0])
                                if item["available"]
                                else 0,
                            )
                            for item in extra
                        ],
                    ]
                )
    plan = dict(
        scope=scope,
        parameter_cap=parameter_cap,
        train_test=train_test,
        function_families=MATH_FAMILIES if scope == "math-eight" else {},
        selection=selection,
        models={name: model_label(name, selection["activation"]) for name in models},
        model_ids=models,
        seeds=seeds,
        protocol=protocol,
        model_configs=configurations,
        counts=counts,
        total_requested_runs=sum(c["requested_runs"] for c in counts.values()),
        total_feasible_training_runs=sum(
            c["feasible_training_runs"] for c in counts.values()
        ),
        sampling=dict(sizes, extrapolation=EXTRA_SIZE),
        classification_runtime={
            name: dict(
                dtype=str(dtype_for(name, 4)),
                microbatch_size=MICROBATCH_SIZES.get(name),
            )
            for name in classification_tasks
        },
        spline=dict(
            grid=SPLINE_GRID, order=SPLINE_ORDER, grid_range=[-1, 1], adaptive=False
        ),
        sources={"kanbefair": KAN}
        | (
            {}
            if round_one
            else dict(
                srbench_v2_0=SRBENCH,
                pmlb=PMLB,
                srbench_published_count=len(equations),
                srbench_exclusions=sorted(EXCLUDED),
            )
        ),
        versions=dict(
            python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__
        ),
    )
    if existing:
        retained = json.loads(
            json.dumps(
                [config for config in configurations if config["model"] not in added]
            )
        )
        if retained != existing["model_configs"] or any(
            json.loads(json.dumps(plan[key])) != existing[key]
            for key in ("seeds", "protocol", "sampling", "selection")
        ):
            raise ValueError(
                "Extending the plan would change frozen settings of existing models"
            )
        superseded = out / "superseded"
        superseded.mkdir(exist_ok=True)
        backup = superseded / f"experiment_plan-before-{'-'.join(added)}.json"
        if not backup.exists():
            write_json(backup, existing)
        plan["extended_with"] = [*existing.get("extended_with", []), *added]
    write_pair(out, "dataset_manifest", inventory)
    write_pair(out, "domain_manifest", domains)
    write_pair(out, "parameters", configurations)
    selected_equations = (
        equations
        if scope == "full"
        else [row for row in equations if row["dataset"] in MATH_FAMILIES]
    )
    if selected_equations:
        write_pair(out, "equation_reference_audit", selected_equations)
    write_json(out / "source_hashes.json", read_json(CACHE / "source_hashes.json"))
    write_json(out / "experiment_plan.json", plan)
    print(
        json.dumps(
            dict(
                stages=counts,
                total=plan["total_requested_runs"],
                training=plan["total_feasible_training_runs"],
            )
        ),
        flush=True,
    )
    return plan


def save_splits(out, dataset, seed, index, splits, classification):
    path = out / "splits" / dataset / f"{seed:02d}.json"
    if path.exists():
        return
    hashes = {
        name: hashlib.sha256(np.ascontiguousarray(pair[1]).tobytes()).hexdigest()
        for name, pair in splits.items()
    }
    if not classification:
        feature_hashes = {
            name: hashlib.sha256(np.ascontiguousarray(pair[0]).tobytes()).hexdigest()
            for name, pair in splits.items()
        }
    else:
        feature_hashes = None
    write_json(
        path,
        dict(
            indices={name: values.tolist() for name, values in index.items()}
            if index
            else None,
            sizes={name: len(pair[0]) for name, pair in splits.items()},
            input_hashes=feature_hashes,
            target_hashes=hashes,
        ),
    )


def underlying_labels(data):
    return torch.tensor(data[1].astype(np.int64), dtype=torch.long)


def evaluate(
    network,
    splits,
    epsilon,
    metadata,
    classification,
    directory,
    device,
    dtype,
    batch_size,
):
    raw = {}
    rows = []
    for domain, part in splits.items():
        if domain == "validation":
            continue
        prediction = predict(network, part, device, dtype, batch_size)
        raw[f"{domain}_prediction"] = prediction.numpy()
        if classification:
            raw[f"{domain}_target"] = part[1]
            loss, error = classification_metrics(underlying_labels(part), prediction)
            rows.append(dict(evaluation_domain=domain, loss=loss, error=error))
        else:
            target = part[1].cpu().numpy()
            raw[f"{domain}_target"] = target
            metrics = regression_metrics(target, prediction.numpy(), epsilon)
            status = (
                "ok"
                if all(math.isfinite(value) for value in metrics.values())
                else "nonfinite_evaluation"
            )
            rows.append(
                dict(metadata, evaluation_domain=domain, status=status, **metrics)
            )
    atomic(directory / "predictions.npz", lambda path: np.savez_compressed(path, **raw))
    if classification:
        train, test = rows
        assert (
            train["evaluation_domain"] == "train"
            and test["evaluation_domain"] == "test"
        )
        metrics = dict(
            train_loss=train["loss"],
            test_loss=test["loss"],
            train_error_rate=train["error"],
            test_error_rate=test["error"],
            generalization_gap=test["error"] - train["error"],
        )
        status = (
            "ok"
            if all(math.isfinite(value) for value in metrics.values())
            else "nonfinite_evaluation"
        )
        return [dict(metadata, status=status, **metrics)]
    losses = {row["evaluation_domain"]: row["evaluation_loss"] for row in rows}
    for row in rows:
        domain = row["evaluation_domain"]
        row.update(
            train_loss=losses["train"],
            generalization_gap=None
            if domain == "train"
            else row["evaluation_loss"] - losses["train"],
            extrapolation_degradation=row["evaluation_loss"] - losses["in_domain"]
            if domain.startswith(("single", "simultaneous"))
            else None,
        )
    return rows


def execute(job):
    out, configs, seed, activation, device, smoke, train_test, protocol, sizes = job
    dataset, stage = configs[0]["dataset"], configs[0]["stage"]
    classification = stage == 4
    dtype = dtype_for(dataset, stage)
    microbatch_size = MICROBATCH_SIZES.get(dataset)
    if classification:
        splits, indices = classification_splits(dataset, seed)
    else:
        task = (
            next(task for task in special_tasks() if task.name == dataset)
            if stage == 2
            else tasks()[dataset]
        )
        splits, indices, _, _ = math_splits(
            task, seed, train_test=train_test, sizes=sizes
        )
    if smoke:
        splits = {key: (x[:256], y[:256]) for key, (x, y) in splits.items()}
        indices = None
    save_splits(out, dataset, seed, indices, splits, classification)
    epsilon = None if classification else epsilon_from_train(splits["train"][1])
    tensors = {
        name: tensor_data(values, device, dtype, classification)
        for name, values in splits.items()
    }
    epsilon_tensor = (
        None if classification else torch.tensor(epsilon, dtype=dtype, device=device)
    )
    loss = (
        classification_loss
        if classification
        else lambda p, y: relative_loss(p, y, epsilon_tensor)
    )
    results = []
    for config in configs:
        model = config["model"]
        identity = dict(
            model=model, dataset=dataset, parameters=config["parameters"], seed=seed
        )
        directory = out / "runs" / str(stage) / dataset / f"{seed:02d}" / model
        result_file = directory / "result.json"
        with run_lock(directory) as locked:
            if not locked or result_file.exists():
                continue
            started = perf_counter()
            settings = dict(
                config,
                seed=seed,
                dtype=str(dtype),
                device=device,
                activation=activation,
                epsilon=epsilon.tolist() if epsilon is not None else None,
                smoke=smoke,
                epoch_limit=1 if smoke else protocol["epochs"],
            )
            if microbatch_size:
                settings["microbatch_size"] = microbatch_size
            if checkpoint_selection := protocol.get("checkpoint_selection"):
                settings["checkpoint_selection"] = checkpoint_selection
            old_config = read_json(directory / "config.json")
            if old_config and old_config != settings:
                raise ValueError(f"Resume configuration differs for {directory}")
            write_json(directory / "config.json", settings)
            result = dict(identity, stage=stage, status="ok", row_count=0)
            if config["widths"] is None:
                result.update(
                    status="infeasible",
                    error="No trainable configuration meets the parameter budget.",
                )
            else:
                try:
                    network = build(
                        model,
                        config["input_dim"],
                        config["output_dim"],
                        settings,
                        seed,
                        dtype,
                        device,
                    )
                    result.update(
                        fit(
                            network,
                            tensors["train"],
                            None if train_test else tensors["validation"],
                            loss,
                            seed,
                            directory,
                            device,
                            dtype,
                            settings["epoch_limit"],
                            microbatch_size=microbatch_size,
                            patience=protocol.get("patience"),
                            growth=config.get("growth"),
                        )
                    )
                    rows = evaluate(
                        network,
                        tensors,
                        epsilon,
                        identity,
                        classification,
                        directory,
                        device,
                        dtype,
                        microbatch_size or PROTOCOL["batch_size"],
                    )
                    write_pair(directory, "metrics", rows)
                    result["row_count"] = len(rows)
                    if any(row["status"] != "ok" for row in rows):
                        result["status"] = "evaluation_failed"
                        result["error"] = (
                            "At least one evaluation domain produced nonfinite results."
                        )
                except FloatingPointError as error:
                    result.update(status="diverged", error=str(error))
                except Exception as error:
                    result.update(
                        status="failed",
                        error=str(error),
                        traceback=traceback.format_exc(),
                    )
            result["seconds"] = perf_counter() - started
            write_json(result_file, result)
            results.append(result)
            print(
                f"{dataset}/{seed:02d}/{model} {result['status']} {result['seconds']:.1f}s",
                flush=True,
            )
    return results


def job_list(out, plan, stage, device, smoke):
    jobs = {}
    sizes = {
        name: size for name, size in plan["sampling"].items() if name != "extrapolation"
    }
    for config in plan["model_configs"]:
        group = config["stage"]
        if stage is not None and group != stage:
            continue
        dataset = config["dataset"]
        if (
            smoke
            and plan.get("scope", "full") == "full"
            and group == 3
            and dataset not in SMOKE_REGRESSION
        ):
            continue
        for seed in (0,) if smoke else plan["seeds"]:
            directory = (
                out / "runs" / str(group) / dataset / f"{seed:02d}" / config["model"]
            )
            if not (directory / "result.json").exists():
                jobs.setdefault((dataset, seed), []).append(config)
    ordered = sorted(jobs.items(), key=lambda job: job[0][1])
    if not smoke:
        for _, configs in ordered:
            configs.sort(key=lambda config: config["model"] in BASELINES)
    return [
        (
            out,
            configs,
            seed,
            plan["selection"]["activation"],
            device,
            smoke,
            plan.get("train_test", False),
            plan["protocol"],
            sizes,
        )
        for (_, seed), configs in ordered
    ]


def run_stage(out, plan, stage, device, workers, smoke=False):
    jobs = job_list(out, plan, stage, device, smoke)
    label = (
        "Smoke"
        if smoke
        else "Mathematical subset"
        if stage is None
        else f"Stage {stage}"
    )
    print(
        f"{label}: {len(jobs)} pending dataset/seed jobs on {device}",
        flush=True,
    )
    if workers == 1:
        for job in jobs:
            execute(job)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
            pending = {pool.submit(execute, job): job for job in jobs}
            for future in as_completed(pending):
                future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "run", "report"))
    parser.add_argument(
        "--scope", choices=("full", "math-eight", *ROUND_ONE_SCOPES)
    )
    parser.add_argument(
        "--exclude-model",
        choices=sorted({*ROUND_ONE_MODELS, *ROUND_ONE_PROGRESSIVE_MODELS}),
        help="Omit one model when preparing Round 1.",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--parameter-cap",
        type=int,
        help="Mathematical parameter ceiling. The lower tolerance is 1%%.",
    )
    parser.add_argument(
        "--train-test",
        action="store_true",
        help="Use an 80/20 mathematical train/test split and evaluate the last epoch.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--classification-device")
    parser.add_argument("--classification-workers", type=int, default=1)
    args = parser.parse_args()
    if args.exclude_model and (
        args.scope not in ROUND_ONE_SCOPES or args.action != "prepare"
    ):
        parser.error("--exclude-model requires prepare with a Round 1 scope")
    if args.train_test and args.scope != "math-eight":
        parser.error("--train-test requires --scope math-eight")
    if args.parameter_cap is not None and (
        args.scope != "math-eight" or args.parameter_cap < 1
    ):
        parser.error(
            "--parameter-cap requires a positive integer and --scope math-eight"
        )
    directory = (
        args.scope if args.scope in ("math-eight", *ROUND_ONE_SCOPES) else "final"
    )
    if args.parameter_cap is not None:
        directory += f"-{args.parameter_cap}"
    if args.train_test:
        directory += "-80-20"
    out = (args.out or RESULTS / directory).resolve()
    initialize()
    if args.action == "prepare":
        prepare(
            out,
            args.scope or "full",
            args.parameter_cap,
            args.train_test,
            args.exclude_model,
        )
        return
    plan = read_json(out / "experiment_plan.json")
    if not plan:
        raise SystemExit("Prepare and freeze the benchmark plan first.")
    if args.scope and args.scope != plan.get("scope", "full"):
        raise SystemExit("The output directory contains a different benchmark scope.")
    if args.parameter_cap is not None and args.parameter_cap != plan.get(
        "parameter_cap"
    ):
        raise SystemExit("The output directory contains a different parameter budget.")
    if args.train_test and not plan.get("train_test"):
        raise SystemExit("The output directory contains a different split protocol.")
    if args.action == "smoke":
        run_stage(out / "smoke", plan, None, args.device, args.workers, smoke=True)
        return
    from .report import report

    if args.action == "run":
        smoke_missing = job_list(out / "smoke", plan, None, args.device, True)
        if smoke_missing:
            raise SystemExit(
                "Finish the one-seed smoke tests before the full benchmark."
            )
        failed_smoke = [
            path
            for path in (out / "smoke" / "runs").glob("*/*/*/*/result.json")
            if read_json(path)["status"] in {"failed", "diverged"}
        ]
        if failed_smoke:
            raise SystemExit(
                f"Investigate failed smoke runs before proceeding. First record: {failed_smoke[0]}"
            )
        print(
            f"Frozen total: {plan['total_requested_runs']} requested / {plan['total_feasible_training_runs']} feasible training runs",
            flush=True,
        )
        with run_lock(out / "pipeline") as locked:
            if not locked:
                raise SystemExit(
                    "A full benchmark runner is already active for this output directory."
                )
            stages = (
                (None,)
                if plan.get("scope") == "math-eight"
                else tuple(map(int, plan["counts"]))
            )
            for stage in stages:
                device = (
                    (args.classification_device or args.device)
                    if stage == 4
                    else args.device
                )
                workers = args.classification_workers if stage == 4 else args.workers
                run_stage(out, plan, stage, device, workers)
                report(out, plan)
    else:
        report(out, plan)


if __name__ == "__main__":
    main()
