"""Resume the measured-current capacity sweep and optionally hibernate when finished."""

import argparse
import csv
import ctypes
import json
import math
import os
import subprocess
import threading
from datetime import datetime, timezone
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from filelock import FileLock
from kan.KANLayer import KANLayer
from kan.spline import B_batch, coef2curve
from torch import nn
from torch.nn import functional as F

from benchmark import count_parameters
from mosfet_benchmark.analysis.novkin_mlp_pilot import SEED
from mosfet_benchmark.analysis.parameter_sweep import EPOCHS, OBJECTIVES, PercentageObjective, build_objectives, run
from mosfet_benchmark.data import FEATURES, TARGET, normalize, read_frame, replace_atomic, write_json
from mosfet_benchmark.models import seed_all
from taylor_hyper_nn import TaylorHyperNN


BUDGETS = (600_000, 6_000_000, 60_000_000)
MODELS = ("Taylor 18", "Taylor 12", "Taylor 6", "KAN", "MLP")
LEARNING_RATE = .0001
TARGET_RMSPE = 5.
HOUR = 3600


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@lru_cache
def dimensions(kind, budget):
    if kind == "KAN":
        width, remainder = divmod(budget, 48)
        if remainder:
            raise ValueError("A KAN width requires 48 trainable parameters per hidden unit")
        return (width,)
    if kind == "MLP":
        center = round((-9 + math.sqrt(81 + 8 * (budget - 1))) / 4)
        for radius in (16, 32, 64, 128, 256):
            bounds = range(center - radius, center + radius + 1)
            candidates = []
            for a in bounds:
                for b in bounds:
                    c, remainder = divmod(budget - 1 - 6 * a - (a + 1) * b, b + 2)
                    if not remainder and c in bounds:
                        candidates.append((sum((w - center) ** 2 for w in (a, b, c)), a, b, c))
            if candidates:
                return min(candidates)[1:]
        raise ValueError(f"No balanced MLP widths found for {budget}")

    outputs = 6 * (int(kind.split()[-1]) + 1)
    target = budget / 5
    center = round((-(outputs + 7) + math.sqrt((outputs + 7) ** 2 + 4 * (target - outputs))) / 2)
    candidates = []
    for b in range(max(1, center // 2), 2 * center + 1):
        near = round((target - outputs - (outputs + 1) * b) / (6 + b))
        for a in range(max(1, near - 7), near + 8):
            hyper = 6 * a + (a + 1 + outputs) * b + outputs
            width, remainder = divmod(budget - hyper, 7)
            if width > 0 and not remainder:
                candidates.append((max(0., abs(hyper - target) - target / 1000),
                                   abs(a - b), abs(hyper - target), width, a, b))
    if not candidates:
        raise ValueError(f"No Taylor widths found for {kind}, {budget}")
    return min(candidates)[3:]


def fit_uniform_splines(x_eval, y_eval, grid, k):
    # The official constructor uses the same initial grid for every input edge.
    # Solve its one shared least-squares system for all right-hand sides.
    design = B_batch(x_eval[:, :1], grid[:1], k=k)[:, 0]
    values = y_eval.reshape(len(x_eval), -1)
    return (torch.linalg.pinv(design) @ values).T.reshape(*y_eval.shape[1:], -1).contiguous()


class NumericKAN(nn.Module):
    """PyKAN's two numeric spline layers for a KAN with symbolic and affine modes disabled."""

    def __init__(self, width):
        super().__init__()
        with patch("kan.KANLayer.curve2coef", fit_uniform_splines):
            self.first = KANLayer(5, width, num=3, k=3, noise_scale=.3)
            self.second = KANLayer(width, 1, num=3, k=3, noise_scale=.3)

    def forward(self, x):
        first, second = self.first, self.second
        bases = B_batch(x, first.grid, k=first.k).flatten(1)
        weights = first.coef * (first.mask * first.scale_sp).unsqueeze(-1)
        hidden = F.linear(bases, weights.permute(1, 0, 2).flatten(1))
        hidden = hidden + F.linear(first.base_fun(x), (first.mask * first.scale_base).T)
        spline = coef2curve(hidden, second.grid, second.coef, second.k)
        edges = second.scale_base * second.base_fun(hidden).unsqueeze(-1) + second.scale_sp * spline
        return (second.mask * edges).sum(dim=1)


def construct(kind, budget, device, learning_rate, *, seed=SEED):
    seed_all(seed)
    widths = dimensions(kind, budget)
    if kind.startswith("Taylor"):
        width, first, second = widths
        degree = int(kind.split()[-1])
        model = TaylorHyperNN(len(FEATURES), 1, width, first, predictor_output_bias=False,
                              polynomial_degree=degree, hyper_second_hidden_dim=second)
        allocation = dict(degree=degree, predictor_width=width, hypernetwork_widths=[first, second],
                          predictor_parameters=count_parameters(model.predictor),
                          hypernetwork_parameters=count_parameters(model.hyper_model),
                          predictor_output_lr=learning_rate * min(1., 285 / width))
    elif kind == "KAN":
        model = NumericKAN(*widths)
        allocation = dict(hidden_widths=list(widths), implementation="PyKAN numeric KANLayer",
                          spline_order=3, grid_intervals=3)
    else:
        a, b, c = widths
        model = nn.Sequential(nn.Linear(len(FEATURES), a), nn.Tanh(),
                              nn.Linear(a, b), nn.Tanh(), nn.Linear(b, c), nn.Tanh(), nn.Linear(c, 1))
        allocation = dict(hidden_widths=list(widths))
    if count_parameters(model) != budget:
        raise ValueError(f"Wrong parameter count for {kind} at {budget}")
    model.to(device=device, dtype=torch.float64)
    groups = [{"params": [p for p in model.parameters() if p.requires_grad]}]
    if kind.startswith("Taylor"):
        head = list(model.predictor[-1].parameters())
        head_ids = {id(p) for p in head}
        groups[0]["params"] = [p for p in groups[0]["params"] if id(p) not in head_ids]
        groups.append(dict(params=head, lr=allocation["predictor_output_lr"]))
    optimizer = torch.optim.Adam(groups, lr=learning_rate, weight_decay=1e-5, foreach=False)
    return model, optimizer, allocation


def chunk_size(kind, budget):
    width = max(dimensions(kind, budget))
    activation_limit = 900_000 if kind == "KAN" else 32_000_000 if kind.startswith("Taylor") else 7_000_000
    return max(1, min(8192, activation_limit // width))


def preflight(x, measured, threshold, objective_name, offset):
    from kan import KAN

    device = x.device
    seed_all(SEED)
    official = KAN(width=[5, 12, 1], grid=3, k=3, seed=SEED,
                   symbolic_enabled=False, save_act=False, auto_save=False).to("cpu")
    candidate = NumericKAN(12)
    candidate.first.load_state_dict(official.act_fun[0].state_dict())
    candidate.second.load_state_dict(official.act_fun[1].state_dict())
    features = x[:32].float().cpu()
    expected = official(features)
    actual = candidate(features)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    expected_grad = torch.autograd.grad(expected.sum(), tuple(p for layer in official.act_fun
                                                             for p in layer.parameters() if p.requires_grad))
    actual_grad = torch.autograd.grad(actual.sum(), tuple(p for p in candidate.parameters() if p.requires_grad))
    for actual, expected in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)

    rows = []
    for budget in BUDGETS[:2]:
        for kind in MODELS:
            model, optimizer, details = construct(kind, budget, device, LEARNING_RATE)
            limit = chunk_size(kind, budget)
            features = x[:limit]
            start = perf_counter()
            output = model(features).flatten()
            if objective_name == "mape":
                objective = PercentageObjective(measured[:limit], threshold)
                loss = objective.terms(output + offset).sum()
            else:
                loss = output.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            rows.append(dict(model=kind, parameters=count_parameters(model), gradient_batch=limit,
                             smoke_seconds=perf_counter()-start, **details))
            del model, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(rows[-1], flush=True)
    return rows


def seed_data(root, frame, features, current, seed, objective_name):
    split = root / "splits" / f"domain_{seed:02d}"
    info = json.loads(split.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(split.with_suffix(".npz")) as saved:
        parts = {part: saved[part] for part in ("train", "val", "test")}
    normalized = normalize(features, np.array(info["xmin"]), np.array(info["xspan"]))
    x = torch.from_numpy(normalized).to(current.device)
    objectives = build_objectives(objective_name, frame, parts, current, info["current_threshold_a"])
    return x, parts, objectives, info


def aggregate(results):
    groups = {}
    for r in results:
        groups.setdefault((r["trainable_parameters"], r["model"]), []).append(r)
    rows = []
    for (budget, model), runs in groups.items():
        assert len({r["seed"] for r in runs}) == len(runs)
        row = dict(model=model, trainable_parameters=budget, completed_seeds=len(runs))
        for metric in ("mape", "rmspe"):
            values = [r[f"{metric}_pct"] for r in runs]
            row[f"{metric}_mean_pct"] = float(np.mean(values))
            row[f"{metric}_sd_pct"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        rows.append(row)
    return rows


def publish(out, stem, rows):
    temporary = out / f"{stem}.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    replace_atomic(temporary, out / f"{stem}.csv")
    write_json(out / f"{stem}.json", rows)


def execute(out, root, frame, current, hibernate, seed_count, objective_name):
    state = dict(status="running", pid=os.getpid(), started_utc=utc_timestamp(), monitor_interval_s=HOUR,
                 device=str(current.device), seed_count=seed_count, hibernate_requested=hibernate,
                 objective=objective_name, active=None)
    write_json(out / "state.json", state)
    stop = threading.Event()

    def record_hourly():
        while not stop.wait(HOUR):
            active = state["active"]
            sample = dict(utc=utc_timestamp(), status=state["status"], active=active)
            if active and (path := out / active / "history.csv").is_file():
                with path.open(encoding="utf-8") as stream:
                    lines = stream.read().splitlines()
                sample["latest_epoch"] = lines[-1] if len(lines) > 1 else None
            with (out / "hourly_progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(sample) + "\n")
            write_json(out / "hourly_progress.json", sample)

    monitor = threading.Thread(target=record_hourly, daemon=True)
    monitor.start()
    power = ctypes.windll.kernel32.SetThreadExecutionState
    power.argtypes = [ctypes.c_ulong]
    power.restype = ctypes.c_ulong
    state["awake_request_active"] = bool(power(0x80000001))
    results, attempts, aggregated = [], [], []
    ids = frame["row_id"].to_numpy()
    features = frame[FEATURES].to_numpy()
    try:
        for budget in BUDGETS:
            if budget == BUDGETS[-1] and any(r["completed_seeds"] == seed_count
                                               and r["rmspe_mean_pct"] < TARGET_RMSPE for r in aggregated):
                break
            for seed in range(seed_count):
                x, parts, objectives, info = seed_data(root, frame, features, current, seed, objective_name)
                for kind in MODELS:
                    label = kind.lower().replace(" ", "_")
                    parent = out / f"{label}_{budget}"
                    if seed:
                        parent = parent / f"seed_{seed:02d}"
                    batch, lr = chunk_size(kind, budget), LEARNING_RATE
                    attempt = 0
                    while True:
                        attempt += 1
                        case = parent / f"attempt_{attempt:02d}"
                        state.update(active=case.relative_to(out).as_posix(), active_seed=seed,
                                     completed_runs=len(results))
                        write_json(out / "state.json", state)
                        result = run(case, kind, budget, x, current, ids, parts, objectives, info, lr,
                                     factory=partial(construct, seed=seed), gradient_batch=batch,
                                     checkpoint_seconds=HOUR, seed=seed, objective_name=objective_name)
                        if result["seed"] != seed:
                            raise RuntimeError(f"Saved seed mismatch in {case}")
                        attempts.append(dict(result, directory=state["active"]))
                        write_json(out / "attempts.json", attempts)
                        if result["status"] == "ok":
                            break
                        if result.get("nonfinite") and lr / 5 > 0:
                            lr /= 5
                        elif result.get("out_of_memory") and batch > 1:
                            batch //= 2
                        else:
                            raise RuntimeError(result["error"])
                        if x.device.type == "cuda":
                            torch.cuda.empty_cache()
                    if not (case / "best.pt").is_file() or not (case / "predictions.npz").is_file():
                        raise RuntimeError(f"Missing saved result artifacts in {case}")
                    metrics = next(row for row in result["metrics"] if row["partition"] == "test")
                    results.append(dict(model=kind, trainable_parameters=budget, seed=seed, learning_rate=lr,
                                        attempts=attempt, epochs=result["epochs_run"], best_epoch=result["best_epoch"],
                                        **metrics))
                    aggregated = aggregate(results)
                    publish(out, "test_metrics", results)
                    publish(out, "aggregate_metrics", aggregated)
        tested_largest = any(row["trainable_parameters"] == BUDGETS[-1] for row in results)
        expected = seed_count * len(MODELS) * (3 if tested_largest else 2)
        if len(results) != expected or any(row["completed_seeds"] != seed_count for row in aggregated):
            raise RuntimeError(f"Expected {expected} completed runs, found {len(results)}")
        report = [
            "# Large MOSFET parameter sweep", "",
            f"{seed_count} matched random seeds, measured random test splits, {EPOCHS:,} full-batch epochs per run.",
            f"Training and checkpoint selection used the {objective_name} objective.",
            "Budget escalation used mean held-out RMSPE across seeds.",
            f"The 60 million tier was {'run' if tested_largest else 'skipped because an earlier run reached the target'}.",
            "Percentage errors use the measurement floor of the saved training split.", "",
            "| Model | Trainable parameters | Seeds | Mean MAPE | SD of MAPE | Mean RMSPE | SD of RMSPE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in aggregated:
            scores = [f"{r[key]:.6g}%" if r[key] is not None else "N/A" for key in
                      ("mape_mean_pct", "mape_sd_pct", "rmspe_mean_pct", "rmspe_sd_pct")]
            report.append(f"| {r['model']} | {r['trainable_parameters']:,} | {r['completed_seeds']} | "
                          + " | ".join(scores) + " |")
        (out / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        state.update(status="complete", active=None, active_seed=None, finished_utc=utc_timestamp(),
                     completed_runs=len(results))
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error=f"{type(error).__name__}: {error}", finished_utc=utc_timestamp())
        raise
    finally:
        stop.set()
        monitor.join()
        power(0x80000000)
        write_json(out / "state.json", state)

    if hibernate:
        state["hibernate_command_utc"] = utc_timestamp()
        write_json(out / "state.json", state)
        result = subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32" / "shutdown.exe"), "/h"],
                                capture_output=True, text=True, check=False)
        state["hibernate_exit_code"] = result.returncode
        state["hibernate_output"] = (result.stdout + result.stderr).strip()
        write_json(out / "state.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--hibernate", action="store_true")
    parser.add_argument("--seeds", type=int, choices=range(1, 26), default=25)
    parser.add_argument("--objective", choices=OBJECTIVES, default="mape",
                        help="Training and checkpoint objective (default: MAPE on current in amperes)")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This unattended runner is configured for the Windows benchmark host")
    root = Path(__file__).resolve().parents[1] / "artifacts"
    objective_suffix = "_mape" if args.objective == "mape" else ""
    out = root / f"large_parameter_sweep{objective_suffix}"
    out.mkdir(exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = read_frame(root)
    current = torch.from_numpy(frame[TARGET].to_numpy(copy=True)).to(device)
    if args.preflight:
        x, parts, objectives, info = seed_data(root, frame, frame[FEATURES].to_numpy(), current, SEED, args.objective)
        train = parts["train"]
        write_json(out / "preflight.json", preflight(x[train], current[train], info["current_threshold_a"],
                                                    args.objective, objectives[0].log_current.median().item()))
        return
    with FileLock(out / ".run.lock", timeout=0):
        status_path = out / "state.json"
        if status_path.is_file():
            previous = json.loads(status_path.read_text(encoding="utf-8"))
            if (previous["status"] == "complete" and previous.get("seed_count") == args.seeds
                    and previous.get("hibernate_command_utc")):
                print("The requested sweep has already finished and requested hibernation.", flush=True)
                return
        execute(out, root, frame, current, args.hibernate, args.seeds, args.objective)


if __name__ == "__main__":
    main()
