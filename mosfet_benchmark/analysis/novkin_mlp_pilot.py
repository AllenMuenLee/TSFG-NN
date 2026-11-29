"""Run one Novkin–Amrouch MLP2-style trial on measured IHP NMOS-HV current."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from benchmark import count_parameters
from mosfet_benchmark.data import FEATURES, TARGET, normalize, read_frame, write_json
from mosfet_benchmark.fit import atomic_torch, measure, predict
from mosfet_benchmark.models import seed_all
from taylor_hyper_nn import TaylorHyperNN


SOURCE = "https://doi.org/10.1002/aisy.202500325"
EPOCHS = 2_000
SEED = 0
LOSS_NAMES = ("current", "log_current", "gm", "gm_prime", "gds", "gds_prime")


def sweep_stencils(frame, indices, axis):
    """Use three consecutive measured points contained in the given partition."""
    offsets = np.full(len(frame), -1, dtype=np.int64)
    offsets[indices] = np.arange(len(indices))
    setup = frame["setup"].str.startswith("dc_idvg" if axis == "vgs_v" else "dc_idvd")
    triples, steps = [], []
    for _, sweep in frame.loc[setup].groupby(["source_file", "sweep"], sort=False):
        ordered = sweep.sort_values(axis)
        if len(ordered) < 3:
            continue
        voltages = ordered[axis].to_numpy()
        local = np.lib.stride_tricks.sliding_window_view(offsets[ordered.index], 3)
        diffs = np.diff(np.lib.stride_tricks.sliding_window_view(voltages, 3), axis=1)
        valid = (local >= 0).all(axis=1) & (diffs > 0).all(axis=1)
        triples.append(local[valid])
        steps.append(diffs[valid])

    points = np.concatenate(triples)
    left, right = np.concatenate(steps).T
    if not len(points):
        raise ValueError(f"No {axis} derivative stencils in partition")
    span = left + right
    first = np.column_stack((-right / (left * span), (right - left) / (left * right), left / (right * span)))
    second = np.column_stack((2 / (left * span), -2 / (left * right), 2 / (right * span)))
    return torch.from_numpy(points), torch.from_numpy(np.stack((first, second), axis=2))


class SweepObjective:
    def __init__(self, frame, indices, current):
        self.current = current[indices]
        self.positive = torch.where(self.current > 0)[0]
        self.log_current = self.current[self.positive].log()
        self.stencils = []
        for axis in ("vgs_v", "vds_v"):
            points, coefficients = sweep_stencils(frame, indices, axis)
            points, coefficients = points.to(current.device), coefficients.to(current.device)
            targets = (self.current[points, None] * coefficients).sum(dim=1)
            self.stencils.append((points, coefficients, targets))

    def terms(self, log_prediction):
        current = log_prediction.exp()
        losses = [100 * (current - self.current).square().mean(),
                  (log_prediction[self.positive] - self.log_current).square().mean()]
        for points, coefficients, targets in self.stencils:
            derivatives = (current[points, None] * coefficients).sum(dim=1)
            losses.extend((derivatives - targets).square().mean(dim=0).unbind())
        return torch.stack(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-paper-parameters", action="store_true",
                        help="Use exactly 609 trainable parameters with five measured IHP inputs")
    parser.add_argument("--taylor-parameters", type=int, choices=(609, 2495),
                        help="Use the degree-18 multiplicative TaylorHyperNN at this parameter count")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "artifacts"
    taylor = args.taylor_parameters
    if taylor and args.match_paper_parameters:
        parser.error("Select a Taylor parameter count or the MLP parameter match")
    out = root / (f"novkin_taylor_{taylor}" if taylor else
                  "novkin_mlp_609" if args.match_paper_parameters else "novkin_mlp_pilot")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print((out / "result.json").read_text(encoding="utf-8"))
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda" if taylor and torch.cuda.is_available() else "cpu")
    seed_all(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    frame = read_frame(root)
    split = root / "splits" / f"domain_{SEED:02d}"
    info = json.loads(split.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(split.with_suffix(".npz")) as saved:
        parts = {name: saved[name] for name in ("train", "val", "test")}
    values = normalize(frame[FEATURES].to_numpy(), np.array(info["xmin"]), np.array(info["xspan"]))
    x = torch.from_numpy(values).to(device)
    current = torch.from_numpy(frame[TARGET].to_numpy(copy=True)).to(device)
    x_train, x_val = x[parts["train"]], x[parts["val"]]
    train, val = (SweepObjective(frame, parts[name], current) for name in ("train", "val"))

    # Among 609-parameter configurations, these widths are closest to (16, 16, 16)
    # by squared deviation, keeping all three hidden layers and their biases.
    first, second, third = (13, 16, 17) if args.match_paper_parameters else (16, 16, 16)
    bias = train.log_current.median().item()
    if taylor:
        predictor, hyper_first, hyper_second = (33, 2, 2) if taylor == 609 else (285, 37, 1)
        model = TaylorHyperNN(len(FEATURES), 1, predictor, hyper_first,
                              predictor_output_bias=False, polynomial_degree=18,
                              correction="multiplicative", hyper_second_hidden_dim=hyper_second)
        log_offset = bias
    else:
        model = nn.Sequential(
            nn.Linear(len(FEATURES), first), nn.Tanh(),
            nn.Linear(first, second), nn.Tanh(),
            nn.Linear(second, third), nn.Tanh(),
            nn.Linear(third, 1),
        )
        log_offset = 0.0
    model = model.to(device=device, dtype=torch.float64)
    parameters = count_parameters(model)
    expected = taylor or (609 if args.match_paper_parameters else 657)
    if parameters != expected:
        raise ValueError(f"Expected {expected} trainable parameters, got {parameters}")
    if not taylor:
        with torch.no_grad():
            model[-1].bias.fill_(bias)
    learning_rate = .001 if taylor else .005
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=100)
    config = dict(
        source=SOURCE, source_code="https://github.com/TUM-AIPro/KAN-Transistors",
        seed=SEED, split=str(split.with_suffix(".npz").relative_to(root)), rows=info["counts"],
        features=FEATURES, layers=[len(FEATURES), first, second, third, 1], activation="Tanh",
        parameters=parameters,
        dtype="float64", device=str(device).upper(), cpu_threads=4, target="natural logarithm of an ampere-valued current",
        output_bias_initial_value=bias,
        optimizer="Adam", learning_rate=learning_rate, weight_decay=1e-5, batch_size=len(x_train), max_epochs=EPOCHS,
        loss="100*MSE(I) + MSE(ln I) + MSE(gm) + MSE(gm') + MSE(gds) + MSE(gds')",
        log_mask="strictly positive currents in each partition, all currents used for linear MSE and evaluation",
        derivative_targets="finite differences from consecutive same-sweep measurements within each partition",
        derivative_stencils={name: {axis: len(item[0]) for axis, item in zip(("vgs", "vds"), obj.stencils)}
                             for name, obj in (("train", train), ("val", val))},
        log_points={name: len(obj.positive) for name, obj in (("train", train), ("val", val))},
        scheduler=dict(type="ReduceLROnPlateau", factor=.5, patience=100, stop_below_lr=1e-5),
        checkpoint_selection="lowest validation objective",
    )
    if taylor:
        del config["layers"]
        config.update(polynomial_degree=18, correction="multiplicative", log_readout_offset=log_offset,
                      predictor_width=predictor, hypernetwork_widths=[hyper_first, hyper_second],
                      predictor_parameters=count_parameters(model.predictor),
                      hypernetwork_parameters=count_parameters(model.hyper_model), gradient_clip=1.0)
    write_json(out / "config.json", config)
    architecture = "TaylorHyperNN" if taylor else "MLP"
    print(f"Training {parameters}-parameter {architecture} on {len(x_train):,} points", flush=True)

    best_loss, stop_reason = float("inf"), "epoch_cap"
    start = perf_counter()
    with (out / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "training_loss", "validation_loss", "lr", *(f"val_{n}" for n in LOSS_NAMES)])
        for epoch in range(1, EPOCHS + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = train.terms(model(x_train).flatten() + log_offset).sum()
            loss.backward()
            if taylor:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                validation = val.terms(model(x_val).flatten() + log_offset)
            value = validation.sum().item()
            if not np.isfinite([loss.item(), value]).all():
                write_json(out / "result.json", dict(status="nonfinite", epoch=epoch, config=config))
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            lr = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch, loss.item(), value, lr, *validation.tolist()])
            stream.flush()
            if value < best_loss:
                best_loss, best_epoch = value, epoch
                best_state = {name: weight.detach().clone() for name, weight in model.state_dict().items()}
            if epoch in (1, 100) or epoch % 500 == 0:
                print(f"Epoch {epoch:4d} | validation {value:.6g} | {perf_counter()-start:.1f}s", flush=True)
            schedule.step(value)
            if optimizer.param_groups[0]["lr"] < 1e-5:
                stop_reason = "learning_rate_threshold"
                break

    elapsed = perf_counter() - start
    model.load_state_dict(best_state)
    atomic_torch(out / "best.pt", dict(model=best_state, epoch=best_epoch, config=config))
    predicted = (predict(model.eval(), x) + log_offset).exp().cpu().numpy()
    if not np.isfinite(predicted).all():
        raise FloatingPointError("Nonfinite predictions at selected checkpoint")
    row_ids = frame["row_id"].to_numpy()
    np.savez_compressed(out / "predictions.npz", row_id=row_ids, predicted_id_a=predicted)
    run_name = f"novkin_taylor_{taylor}" if taylor else "novkin_mlp_609" if args.match_paper_parameters else "novkin_mlp"
    predictions = {run_name: predicted}
    saved_runs = {baseline: root / "full" / "runs" / "domain" / f"{SEED:02d}" / baseline / "predictions.npz"
                  for baseline in ("relu", "tanh", "multiplicative_18")}
    wider = root / "novkin_mlp_pilot" / "predictions.npz"
    if args.match_paper_parameters and wider.is_file():
        saved_runs["novkin_mlp_657"] = wider
    if taylor:
        for comparison in ("novkin_mlp_609", "novkin_taylor_609", "novkin_taylor_2495"):
            path = root / comparison / "predictions.npz"
            if comparison != run_name and path.is_file():
                saved_runs[comparison] = path
    for baseline, path in saved_runs.items():
        if not path.is_file():
            continue
        with np.load(path) as data:
            if not np.array_equal(data["row_id"], row_ids):
                raise ValueError(f"Unaligned saved predictions for {baseline}")
            predictions[baseline] = data["predicted_id_a"]
    rows = []
    measured = current.cpu().numpy()
    for name, values in predictions.items():
        for partition, indices in parts.items():
            truth = measured[indices]
            pred = values[indices]
            error = np.abs(truth - pred)
            magnitude = np.abs(truth)
            valid = (magnitude >= info["current_threshold_a"]) & (magnitude > 0)
            score = measure(truth, pred, info["yspan"], info["current_threshold_a"])
            rows.append(dict(model=name, partition=partition, paper_error_pct=float(100 * error.sum() / magnitude.sum()),
                             median_ape_pct=float(100 * np.median(error[valid] / magnitude[valid])), **score))
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    write_json(out / "result.json", dict(status="ok", config=config, best_epoch=best_epoch, epochs=epoch,
                                        stop_reason=stop_reason, fit_seconds=elapsed, metrics=rows))
    print(pd.DataFrame(rows).query("partition == 'test'")[["model", "paper_error_pct", "median_ape_pct", "rmse_a"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
