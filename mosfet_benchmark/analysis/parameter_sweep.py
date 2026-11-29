"""Compare a Tanh MLP and the original degree-18 TaylorHyperNN at exact budgets."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from torch import nn

from benchmark import count_parameters
from mosfet_benchmark.analysis.novkin_mlp_pilot import SEED, SweepObjective
from mosfet_benchmark.data import FEATURES, TARGET, normalize, read_frame, write_json
from mosfet_benchmark.fit import atomic_torch
from mosfet_benchmark.models import seed_all
from taylor_hyper_nn import TaylorHyperNN


EPOCHS = 1000
LEARNING_RATE = .001
WIDE_BATCH = 8192
# Exact totals with the existing layers and biases. MLP widths stay near equal.
MLP_WIDTHS = {600: (19, 13, 15), 6000: (56, 51, 52), 60000: (169, 173, 169)}
# Predictor and two hypernetwork widths. Keep the hypernetwork near 20% where feasible.
TAYLOR_WIDTHS = {600: (52, 1, 1), 6000: (685, 22, 7), 60000: (6858, 304, 24)}


def percentage_metrics(truth, prediction, threshold):
    eligible = (np.abs(truth) >= threshold) & (truth != 0)
    if not eligible.any() or not np.isfinite(prediction).all():
        raise FloatingPointError("No eligible currents or nonfinite predictions")
    percent = 100 * (prediction[eligible] - truth[eligible]) / np.abs(truth[eligible])
    mape = float(np.abs(percent).mean())
    rmspe = float(np.sqrt(np.square(percent).mean()))
    if not np.isfinite([mape, rmspe]).all():
        raise FloatingPointError("Nonfinite percentage metrics")
    return dict(mape_pct=mape, rmspe_pct=rmspe, points=len(truth), eligible=int(eligible.sum()))


def save_existing(root, out, row_ids, current, test, threshold):
    saved = {
        "ReLU original training": "full/runs/domain/00/relu",
        "Taylor 18 multiplicative original training": "full/runs/domain/00/multiplicative_18",
        "MLP log-current 657": "novkin_mlp_pilot",
        "MLP log-current 609": "novkin_mlp_609",
        "Taylor 18 multiplicative log-current 609": "novkin_taylor_609",
        "Taylor 18 multiplicative log-current 2495": "novkin_taylor_2495",
    }
    rows = []
    for name, directory in saved.items():
        path = root / directory / "predictions.npz"
        if path.is_file():
            with np.load(path) as stored:
                if not np.array_equal(row_ids, stored["row_id"]):
                    raise ValueError(f"Unaligned predictions at {path}")
                prediction = stored["predicted_id_a"][test]
            rows.append(dict(model=name, **percentage_metrics(current[test], prediction, threshold)))
    pd.DataFrame(rows).to_csv(out / "previous_test_metrics.csv", index=False)
    write_json(out / "previous_test_metrics.json", rows)


def construct(kind, budget, device, learning_rate):
    seed_all(SEED)
    if kind == "Taylor":
        predictor, first, second = TAYLOR_WIDTHS[budget]
        model = TaylorHyperNN(len(FEATURES), 1, predictor, first,
                              predictor_output_bias=False, polynomial_degree=18,
                              hyper_second_hidden_dim=second)
        allocation = dict(predictor_width=predictor, hypernetwork_widths=[first, second],
                          predictor_parameters=count_parameters(model.predictor),
                          hypernetwork_parameters=count_parameters(model.hyper_model), degree=18)
        # Limit the wide predictor's aggregate output update before applying an 18th-degree polynomial.
        scale = min(1., 285 / predictor)
        allocation["predictor_output_lr"] = learning_rate * scale
    else:
        first, second, third = MLP_WIDTHS[budget]
        model = nn.Sequential(nn.Linear(len(FEATURES), first), nn.Tanh(),
                              nn.Linear(first, second), nn.Tanh(),
                              nn.Linear(second, third), nn.Tanh(), nn.Linear(third, 1))
        allocation = dict(hidden_widths=[first, second, third])
    if count_parameters(model) != budget:
        raise ValueError(f"{kind} does not match the {budget} trainable parameter budget")
    # Move and cast before constructing Adam so the optimizer owns the training tensors.
    model.to(device=device, dtype=torch.float64)
    groups = [{"params": list(model.parameters())}]
    if kind == "Taylor":
        head = list(model.predictor[-1].parameters())
        head_ids = {id(parameter) for parameter in head}
        groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids]},
                  {"params": head, "lr": allocation["predictor_output_lr"]}]
    optimizer = torch.optim.Adam(groups, lr=learning_rate, weight_decay=1e-5)
    return model, optimizer, allocation


def log_prediction(model, x, offset, batch_size=WIDE_BATCH):
    return torch.cat([model(batch).flatten() for batch in x.split(batch_size)]) + offset


def backward(model, features, offset, objective, wide, batch_size=WIDE_BATCH):
    if not wide:
        loss = objective.terms(model(features).flatten() + offset).sum()
        loss.backward()
        return loss.detach()

    # Keep the full-batch derivative loss, then propagate its gradient in device-sized chunks.
    with torch.no_grad():
        logs = log_prediction(model, features, offset, batch_size)
    logs.requires_grad_()
    loss = objective.terms(logs).sum()
    gradients, = torch.autograd.grad(loss, logs)
    for batch, gradient in zip(features.split(batch_size), gradients.split(batch_size)):
        model(batch).flatten().backward(gradient)
    return loss.detach()


def run(case, kind, budget, x, current, row_ids, parts, objectives, info, learning_rate,
        *, factory=construct, gradient_batch=None, checkpoint_seconds=None, seed=SEED):
    case.mkdir(parents=True, exist_ok=True)
    result_path = case / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    model, optimizer, allocation = factory(kind, budget, x.device, learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=100)
    train, val = objectives
    train_x, val_x = x[parts["train"]], x[parts["val"]]
    offset = train.log_current.median().item()
    wide = gradient_batch is not None or (kind == "Taylor" and budget == max(TAYLOR_WIDTHS))
    batch = gradient_batch or WIDE_BATCH
    config = dict(model=kind, parameters=budget, seed=seed, split=f"splits/domain_{seed:02d}.npz",
                  rows=info["counts"], features=FEATURES, precision="float64", device=str(x.device),
                  target_offset=offset, epochs=EPOCHS, optimizer="Adam", lr=learning_rate, weight_decay=1e-5,
                  gradient_clip=1., full_batch_size=len(train_x), gradient_chunk_size=batch if wide else None,
                  scheduler=dict(factor=.5, patience=100), validation_checkpoint="minimum composite loss",
                  loss="100*MSE(I) + MSE(log I) + MSE(gm) + MSE(gm') + MSE(gds) + MSE(gds')",
                  derivative_targets="consecutive same-sweep measurements within each partition",
                  threshold_a=info["current_threshold_a"], **allocation)
    write_json(case / "config.json", config)
    print(f"{kind} {budget:,} | starting", flush=True)
    start = last_checkpoint = perf_counter()
    elapsed = 0.
    history, best_state, best_loss, best_epoch = [], {}, float("inf"), 0
    resume = case / "resume.pt"
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu" if checkpoint_seconds else x.device, weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"Resume configuration mismatch for {case.name}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best_state, best_loss, best_epoch = (saved[k] for k in ("history", "best", "best_loss", "best_epoch"))
        elapsed = saved.get("elapsed", 0.)
        del saved
    epoch = len(history)
    try:
        with (case / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["epoch", "training_loss", "validation_loss", "lr"])
            writer.writerows(history)
            for epoch in range(len(history) + 1, EPOCHS + 1):
                optimizer.zero_grad(set_to_none=True)
                training_loss = backward(model, train_x, offset, train, wide, batch).item()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    validation_loss = val.terms(log_prediction(model, val_x, offset, batch)).sum().item()
                if not np.isfinite([training_loss, validation_loss]).all():
                    raise FloatingPointError("Nonfinite training or validation loss")
                row = [epoch, training_loss, validation_loss, optimizer.param_groups[0]["lr"]]
                history.append(row)
                writer.writerow(row)
                stream.flush()
                if validation_loss < best_loss:
                    best_loss, best_epoch = validation_loss, epoch
                    best_state = {k: v.detach().to(device="cpu", copy=True) if checkpoint_seconds else v.detach().clone()
                                  for k, v in model.state_dict().items()}
                scheduler.step(validation_loss)
                now = perf_counter()
                due = now - last_checkpoint >= checkpoint_seconds if checkpoint_seconds else epoch % 250 == 0
                if epoch in (1, EPOCHS) or due:
                    atomic_torch(resume, dict(config=config, model=model.state_dict(),
                                              optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                              history=history, best=best_state, best_loss=best_loss, best_epoch=best_epoch,
                                              elapsed=elapsed + now - start))
                    last_checkpoint = perf_counter()
                    print(f"{kind} {budget:,} | epoch {epoch} | val {validation_loss:.5g} | "
                          f"{elapsed+perf_counter()-start:.1f}s", flush=True)
        model.load_state_dict(best_state)
        atomic_torch(case / "best.pt", dict(config=config, epoch=best_epoch, model=best_state))
        with torch.inference_mode():
            prediction = log_prediction(model.eval(), x, offset, batch).exp().cpu().numpy()
        measured = current.cpu().numpy()
        metrics = [dict(partition=part, **percentage_metrics(measured[ix], prediction[ix], info["current_threshold_a"]))
                   for part, ix in parts.items()]
        np.savez_compressed(case / "predictions.npz", row_id=row_ids, predicted_id_a=prediction)
        pd.DataFrame(metrics).to_csv(case / "metrics.csv", index=False)
        result = dict(config, status="ok", epochs_run=epoch, best_epoch=best_epoch,
                      seconds=elapsed+perf_counter()-start, metrics=metrics)
    except (FloatingPointError, RuntimeError) as error:
        invalid = isinstance(error, FloatingPointError) or "non-finite" in str(error)
        result = dict(config, status="failed", epochs_run=epoch, nonfinite=invalid,
                      out_of_memory=isinstance(error, torch.OutOfMemoryError),
                      error=f"{type(error).__name__}: {error}")
        if best_state:
            atomic_torch(case / "best.pt", dict(config=config, epoch=best_epoch, model=best_state))
            result["best_epoch"] = best_epoch
        print(f"{kind} {budget:,} | failed in epoch {epoch}: {error}", flush=True)
    write_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--retry-nonfinite", action="store_true",
                        help="Retrain after nonfinite results, dividing the learning rate by five each time")
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    root = Path(__file__).resolve().parents[1] / "artifacts"
    default = args.learning_rate == LEARNING_RATE and not args.retry_nonfinite
    suffix = "_retry" if args.retry_nonfinite else ""
    out = root / ("parameter_sweep" if default else f"parameter_sweep_lr_{args.learning_rate:.8g}{suffix}")
    out.mkdir(exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = read_frame(root)
    info = json.loads((root / "splits" / "domain_00.json").read_text(encoding="utf-8"))
    with np.load(root / "splits" / "domain_00.npz") as data:
        parts = {part: data[part] for part in ("train", "val", "test")}
    features = normalize(frame[FEATURES].to_numpy(), np.array(info["xmin"]), np.array(info["xspan"]))
    measured = frame[TARGET].to_numpy(copy=True)
    row_ids = frame["row_id"].to_numpy()
    x = torch.from_numpy(features).to(device)
    current = torch.from_numpy(measured).to(device)
    objectives = tuple(SweepObjective(frame, parts[part], current) for part in ("train", "val"))
    with FileLock(out / ".run.lock", timeout=0):
        save_existing(root, out, row_ids, measured, parts["test"], info["current_threshold_a"])
        all_results, rows, attempts = [], [], []
        budgets = sorted(MLP_WIDTHS, reverse=args.retry_nonfinite)
        kinds = ("Taylor", "MLP") if args.retry_nonfinite else ("MLP", "Taylor")
        for budget in budgets:
            learning_rate = args.learning_rate
            for kind in kinds:
                case = out / f"{kind.lower()}_{budget}"
                attempt = 1
                while True:
                    folder = case / f"attempt_{attempt:02d}" if args.retry_nonfinite else case
                    result = run(folder, kind, budget, x, current, row_ids, parts, objectives, info, learning_rate)
                    if args.retry_nonfinite:
                        result = dict(result, attempt=attempt, directory=folder.relative_to(out).as_posix())
                        attempts.append(result)
                        write_json(out / "attempts.json", attempts)
                    if not (args.retry_nonfinite and result.get("nonfinite") and learning_rate / 5 > 0):
                        break
                    learning_rate /= 5
                    attempt += 1
                    print(f"{kind} {budget:,} | retraining at LR {learning_rate:.3g}", flush=True)
                all_results.append(result)
                test = next((row for row in result.get("metrics", []) if row["partition"] == "test"), {})
                rows.append(dict(model=kind, parameters=budget, status=result["status"], learning_rate=result["lr"],
                                 attempts=attempt,
                                 best_epoch=result.get("best_epoch"), **test))
                pd.DataFrame(rows).to_csv(out / "test_metrics.csv", index=False)
                write_json(out / "results.json", all_results)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
