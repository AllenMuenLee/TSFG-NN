"""Resumable benchmark trials using the repository's model and minibatch conventions."""

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time
import traceback

from filelock import FileLock
import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from benchmark import count_parameters
from .data import FEATURES, TARGET, normalize, read_frame, replace_atomic, write_json
from .models import NEURAL, build, dimensions, model_label, seed_all
from .physics import fit_square_law, square_law

PROTOCOL = dict(optimizer="AdamW", lr=.001, weight_decay=1e-5, batch_size=256,
                max_epochs=500, early_stopping_patience=50, scheduler="ReduceLROnPlateau",
                scheduler_patience=15, lr_factor=.5, min_lr=1e-6, gradient_clip=1.,
                objective="normalized MSE", precision="float64", resume_interval=5,
                inference_batch_size=256, inference_warmup=12, inference_repetitions=32,
                deterministic_algorithms=True, cpu_threads_per_worker=1)
GAN_PROTOCOL = dict(epochs=30, lr=.0002, noise_dim=8, width=24, paired_l1_weight=10., ratio=.5)
DISTANCE_BINS = np.array([0, .05, .10, .15, .25, .40, .60, 1., np.inf])
FRAME = None
ROOT = None


class Augmenter(nn.Module):
    """Conditional GAN with the five normalized biases/dimensions as conditions."""

    def __init__(self):
        super().__init__()
        width = GAN_PROTOCOL["width"]
        self.generator = nn.Sequential(
            nn.Linear(5 + GAN_PROTOCOL["noise_dim"], width), nn.LeakyReLU(.2),
            nn.Linear(width, width), nn.LeakyReLU(.2), nn.Linear(width, 1), nn.Tanh())
        self.discriminator = nn.Sequential(
            nn.Linear(6, width), nn.LeakyReLU(.2), nn.Linear(width, width),
            nn.LeakyReLU(.2), nn.Linear(width, 1))


def atomic_torch(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    replace_atomic(temp, path)


def atomic_csv(path, records):
    temp = path.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(temp, index=False)
    replace_atomic(temp, path)


def augment(x, y, seed, out, device, smoke):
    model_path = out / "gan.pt"
    start = time.perf_counter()
    seed_all(seed + 40_000)
    gan = Augmenter().to(device)
    batches = torch.Generator().manual_seed(seed + 50_000)
    noise = torch.Generator(device=device).manual_seed(seed + 60_000)
    if model_path.exists():
        saved = torch.load(model_path, map_location=device, weights_only=True)
        gan.load_state_dict(saved["model"])
        return saved["x"], saved["y"], saved["metadata"]
    opt_g = torch.optim.AdamW(gan.generator.parameters(), lr=GAN_PROTOCOL["lr"], betas=(.5, .999), weight_decay=1e-5)
    opt_d = torch.optim.AdamW(gan.discriminator.parameters(), lr=GAN_PROTOCOL["lr"], betas=(.5, .999), weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()

    def generate(condition):
        z = torch.randn(len(condition), GAN_PROTOCOL["noise_dim"], generator=noise, device=device)
        return gan.generator(torch.cat((condition, z), dim=1))

    history = []
    for epoch in range(1, (1 if smoke else GAN_PROTOCOL["epochs"]) + 1):
        losses = torch.zeros(2, device=device)
        for indices in torch.randperm(len(x), generator=batches).split(PROTOCOL["batch_size"]):
            features, current = x[indices], y[indices]
            opt_d.zero_grad(set_to_none=True)
            fake = generate(features)
            real_logits = gan.discriminator(torch.cat((features, current), dim=1))
            fake_logits = gan.discriminator(torch.cat((features, fake.detach()), dim=1))
            loss_d = .5 * (bce(real_logits, torch.ones_like(real_logits)) + bce(fake_logits, torch.zeros_like(fake_logits)))
            loss_d.backward()
            nn.utils.clip_grad_norm_(gan.discriminator.parameters(), 1., error_if_nonfinite=True)
            opt_d.step()
            opt_g.zero_grad(set_to_none=True)
            gan.discriminator.requires_grad_(False)
            logits = gan.discriminator(torch.cat((features, fake), dim=1))
            loss_g = bce(logits, torch.ones_like(logits)) + GAN_PROTOCOL["paired_l1_weight"] * (fake - current).abs().mean()
            loss_g.backward()
            nn.utils.clip_grad_norm_(gan.generator.parameters(), 1., error_if_nonfinite=True)
            opt_g.step()
            gan.discriminator.requires_grad_(True)
            losses += torch.stack((loss_g.detach(), loss_d.detach())) * len(indices)
        loss_g, loss_d = (losses / len(x)).tolist()
        history.append(dict(epoch=epoch, generator_loss=loss_g, discriminator_loss=loss_d))
        atomic_csv(out / "gan_history.csv", history)
    with torch.no_grad():
        subset = torch.randperm(len(x), generator=batches)[:round(GAN_PROTOCOL["ratio"] * len(x))]
        generated_x = x[subset]
        generated_y = torch.cat([generate(batch) for batch in generated_x.split(256)])
        if not torch.isfinite(generated_y).all():
            raise FloatingPointError("GAN produced nonfinite augmentation targets")
    meta = dict(augmentation_rows=len(generated_x), augmentation_seconds=time.perf_counter()-start,
                generator_parameters=count_parameters(gan.generator),
                discriminator_parameters=count_parameters(gan.discriminator))
    atomic_torch(out / "gan.pt", dict(model=gan.state_dict(), x=generated_x, y=generated_y,
                                    training_partition_offsets=subset, metadata=meta))
    return generated_x, generated_y, meta


@torch.inference_mode()
def predict(model, x):
    return torch.cat([model(batch) for batch in x.split(1024)]).flatten()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def inference_seconds(fn, x, device):
    # Isolate timed CPU forwards from other worker processes on a designated
    # logical core. A shared lock also prevents overlapping timing samples.
    process = psutil.Process()
    original = process.cpu_affinity() if hasattr(process, "cpu_affinity") else []
    with FileLock(ROOT / ".latency.lock", timeout=300):
        try:
            reserved = os.environ.get("MOSFET_LATENCY_CPU")
            if reserved is not None and original:
                process.cpu_affinity([int(reserved)])
            for _ in range(PROTOCOL["inference_warmup"]):
                fn(x)
            sync(device)
            start = time.perf_counter()
            for _ in range(PROTOCOL["inference_repetitions"]):
                fn(x)
            sync(device)
            return (time.perf_counter() - start) / PROTOCOL["inference_repetitions"]
        finally:
            if original:
                process.cpu_affinity(original)


def fit(model, x, y, val_x, val_y, seed, out, device, epochs, *, objective=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=PROTOCOL["lr"], weight_decay=PROTOCOL["weight_decay"],
                                  foreach=False)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=PROTOCOL["lr_factor"], patience=PROTOCOL["scheduler_patience"],
        min_lr=PROTOCOL["min_lr"])
    generator = torch.Generator().manual_seed(seed + 100_000)
    resume, checkpoint = out / "resume.pt", out / "best.pt"
    history = []
    best_loss, best_epoch, elapsed, first = math.inf, 0, 0., 1
    best_state = {}
    if resume.exists():
        saved = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["scheduler"])
        generator.set_state(saved["shuffle"].cpu())
        history, best_state = saved["history"], saved["best"]
        best_loss, best_epoch = saved["best_loss"], saved["best_epoch"]
        elapsed, first = saved["seconds"], len(history) + 1
    sync(device)
    start = time.perf_counter()
    # A resumed trial may already have finished fitting and only need evaluation.
    last = first - 1
    for epoch in range(first, epochs + 1):
        if epoch - 1 - best_epoch >= PROTOCOL["early_stopping_patience"]:
            break
        model.train()
        loss_sum = torch.zeros((), device=device)
        for index, indices in enumerate(torch.randperm(len(x), generator=generator).split(PROTOCOL["batch_size"])):
            optimizer.zero_grad(set_to_none=True)
            try:
                prediction = model(x[indices])
                target = y[indices]
                loss = (prediction - target).square().mean() if objective is None else objective(prediction, target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), PROTOCOL["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
            except RuntimeError as exc:
                if "non-finite" in str(exc):
                    raise FloatingPointError(f"Epoch {epoch}, minibatch {index + 1}: {exc}") from exc
                raise
            loss_sum += loss.detach() * len(indices)
        model.eval()
        validation = predict(model, val_x)
        val_loss = ((validation - val_y.flatten()).square().mean() if objective is None
                    else objective(validation, val_y)).item()
        train_loss = loss_sum.item() / len(x)
        if not math.isfinite(val_loss) or not math.isfinite(train_loss):
            raise FloatingPointError(f"Epoch {epoch}: train={train_loss}, validation={val_loss}")
        lr = optimizer.param_groups[0]["lr"]
        schedule.step(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        last = epoch
        history.append(dict(epoch=epoch, training_loss=train_loss, validation_loss=val_loss, lr=lr))
        atomic_csv(out / "history.csv", history)
        stop = epoch == epochs or epoch - best_epoch >= PROTOCOL["early_stopping_patience"]
        if stop or epoch % PROTOCOL["resume_interval"] == 0:
            atomic_torch(resume, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                      scheduler=schedule.state_dict(), shuffle=generator.get_state(),
                                      history=history, best=best_state, best_loss=best_loss,
                                      best_epoch=best_epoch, seconds=elapsed + time.perf_counter() - start))
        if stop:
            break
    if not best_state:
        raise FloatingPointError("No finite validation checkpoint was obtained")
    sync(device)
    elapsed += time.perf_counter() - start
    atomic_torch(checkpoint, dict(model=best_state, epoch=best_epoch, validation_loss=best_loss))
    model.load_state_dict(best_state)
    return dict(fit_seconds=elapsed, epochs=last, best_epoch=best_epoch,
                stop_reason="early_stopping" if last < epochs else "epoch_limit")


def measure(y, values, span, threshold):
    size = len(y)
    if not size:
        return dict(n=0)
    with np.errstate(over="ignore", invalid="ignore"):
        errors = values - y
        mse = np.mean(errors**2)
        normalized = np.mean((2 * errors / span)**2)
    if not np.isfinite([mse, normalized]).all():
        raise FloatingPointError("Nonfinite physical or normalized squared error")
    selected = (np.abs(y) >= threshold) & (y != 0)
    eligible = int(np.sum(selected))
    variance = np.mean((y-y.mean())**2)
    return dict(n=size, loss=float(normalized), mse_a2=float(mse), rmse_a=float(np.sqrt(mse)),
                mae_a=float(np.mean(np.abs(errors))), r2=float(1 - mse / variance) if variance else None,
                mape_pct=float(np.mean(np.abs(errors[selected] / y[selected])) * 100) if eligible else None,
                log_rmse_decades=float(np.sqrt(np.mean((np.log10(np.maximum(np.abs(values[selected]), threshold))
                                                      - np.log10(np.abs(y[selected])))**2))) if eligible else None,
                threshold_a=threshold, threshold_excluded=int(size - eligible),
                threshold_excluded_fraction=float(1 - eligible / size),
                sign_disagreements=int(np.sum((np.signbit(y) != np.signbit(values)) & selected)))


def initialize(root, train_cpus):
    global FRAME, ROOT
    ROOT = Path(root)
    FRAME = read_frame(ROOT)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    if train_cpus and hasattr(psutil.Process(), "cpu_affinity"):
        psutil.Process().cpu_affinity(train_cpus)


def run_job(job):
    stage, experiment, seed, key, device_name, epochs = job
    out = ROOT / stage / "runs" / experiment / f"{seed:02d}" / key
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    if result_path.exists():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        return experiment, seed, key, saved["status"]
    identity = dict(experiment=experiment, seed=seed, model=key, model_name=model_label(key),
                    protocol=stage, device=device_name)
    try:
        result = evaluate_job(experiment, seed, key, device_name, epochs, out, stage == "smoke")
    except Exception as error:
        failure = "nonfinite" if isinstance(error, FloatingPointError) else type(error).__name__
        result = dict(status="failed", failure=failure, error=str(error))
        (out / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
    result = identity | result
    write_json(result_path, result)
    return experiment, seed, key, result["status"]


def evaluate_job(experiment, seed, key, device_name, epochs, out, smoke):
    source = ROOT / "splits" / f"{experiment}_{seed:02d}"
    info = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(source.with_suffix(".npz")) as saved:
        parts = {name: saved[name] for name in saved.files}
    device = torch.device(device_name)
    x, y = FRAME[FEATURES].to_numpy(), FRAME[TARGET].to_numpy()
    xmin, xspan = np.array(info["xmin"]), np.array(info["xspan"])
    ymin, yspan = info["ymin"], info["yspan"]
    threshold = info["current_threshold_a"]
    train, val = parts["train"], parts["val"]
    norm_x, norm_y = normalize(x, xmin, xspan), normalize(y, ymin, yspan)
    timing_indices = np.resize(parts["test"], PROTOCOL["inference_batch_size"])
    meta = dict(parameters=None, hyper_parameters=None, predictor_parameters=None,
                fit_seconds=None, total_training_seconds=None, epochs=None, best_epoch=None,
                inference_batch_seconds=None, inference_batch_size=None)
    if key in NEURAL:
        model = build(key, seed).to(device)
        total = count_parameters(model)
        hyper = count_parameters(model.hyper_model) if hasattr(model, "hyper_model") else 0
        meta.update(parameters=total, hyper_parameters=hyper, predictor_parameters=total-hyper,
                    architecture=dimensions(key))
        tx = torch.from_numpy(norm_x).to(device)
        ty = torch.from_numpy(norm_y).unsqueeze(1).to(device)
        train_x, train_y = tx[train], ty[train]
        if key == "dnn_gan":
            gx, gy, augmentation = augment(train_x, train_y, seed, out, device, smoke)
            train_x, train_y = torch.cat((train_x, gx)), torch.cat((train_y, gy))
            meta.update(augmentation)
        if smoke and key.startswith("multiplicative_"):
            first = tx[train[:256]]
            model(first).square().mean().backward()
            gradient = model.hyper_model[-1].bias.grad.reshape(6, -1)[:, -1]
            meta["multiplicative_nonzero_init_gradient_slots"] = int(gradient.count_nonzero())
            if not torch.isfinite(gradient).all() or not gradient.count_nonzero():
                raise FloatingPointError("Inactive or unstable multiplicative correction gradient")
        meta.update(fit(model, train_x, train_y, tx[val], ty[val], seed, out, device, epochs))
        meta["total_training_seconds"] = meta["fit_seconds"] + meta.get("augmentation_seconds", 0.)
        model.eval()
        values = (predict(model, tx).cpu().numpy() + 1) * (.5 * yspan) + ymin
        meta.update(inference_batch_seconds=inference_seconds(model, tx[timing_indices], device),
                    inference_batch_size=PROTOCOL["inference_batch_size"])
    elif key == "square_law":
        start = time.perf_counter()
        parameters, calls, message = fit_square_law(x[train], y[train], yspan)
        seconds = time.perf_counter() - start
        values = square_law(x, parameters)
        timing = inference_seconds(lambda a: square_law(a, parameters), x[timing_indices], torch.device("cpu"))
        meta.update(fit_seconds=seconds, total_training_seconds=seconds, inference_batch_seconds=timing,
                    inference_batch_size=PROTOCOL["inference_batch_size"], solver_evaluations=calls,
                    solver_message=message, fitted_coefficients=dict(zip(
                        ("beta_a_v2", "vt0_v", "gamma_sqrt_v", "phi_v", "lambda_v_inv"), map(float, parameters))))
    elif key == "psp":
        physics = ROOT / "physical"
        file = physics / "psp_predictions.csv"
        if not file.exists():
            path = physics / "psp_error.json"
            error = path.read_text(encoding="utf-8") if path.exists() else "PSP simulation has not been run"
            return dict(meta, status="unavailable", error=error)
        psp_meta = json.loads((physics / "psp.json").read_text(encoding="utf-8"))
        frame = pd.read_csv(file, float_precision="round_trip")
        if not np.array_equal(frame["row_id"], FRAME["row_id"]):
            raise ValueError("PSP output indices differ from measurement indices")
        values = frame["psp_id_a"].to_numpy()
        meta.update(simulation_batch_seconds=psp_meta["simulation_batch_seconds"],
                    simulation_batch_size=psp_meta["simulation_batch_size"])
    else:
        raise ValueError(f"Unknown model: {key}")
    if not np.isfinite(values).all():
        bad = np.flatnonzero(~np.isfinite(values))
        raise FloatingPointError(f"{len(bad)} nonfinite predictions including rows {bad[:10].tolist()}")
    scores = {name: measure(y[ids], values[ids], yspan, threshold) for name, ids in parts.items()}
    meta["generalization_gap"] = (None if experiment == "geometry"
                                  else scores["test"]["loss"] - scores["train"]["loss"])
    meta["held_out_geometry_gap"] = (scores["test"]["loss"] - scores["train"]["loss"]
                                     if experiment == "geometry" else None)
    meta["extrapolation_gap"] = (scores["extra"]["loss"] - scores["test"]["loss"] if "extra" in scores else None)
    meta["geometry_extrapolation_gap"] = (scores["geometry_outside"]["loss"] -
                                         scores["geometry_inside"]["loss"]
                                         if experiment == "geometry" and
                                         scores["geometry_inside"]["n"] and scores["geometry_outside"]["n"] else None)
    bins = []
    if "extra" in parts:
        ids = parts["extra"]
        axis = FEATURES.index(experiment + "_v")
        distance = (x[ids, axis] - info["boundary_v"]) / info["train_span_v"]
        indices = np.digitize(distance, DISTANCE_BINS) - 1
        for i, lo in enumerate(DISTANCE_BINS[:-1]):
            subset = ids[indices == i]
            hi = DISTANCE_BINS[i + 1]
            bins.append(dict(bin=i, low=float(lo), high=float(hi) if np.isfinite(hi) else None,
                             **measure(y[subset], values[subset], yspan, threshold)))
    geometry = []
    if experiment == "geometry":
        for split in ("geometry_inside", "geometry_outside"):
            ids = parts[split]
            dims, inverse = np.unique(x[ids, 3:], axis=0, return_inverse=True)
            for i, (width, length) in enumerate(dims):
                subset = ids[inverse == i]
                geometry.append(dict(domain=split, w_m=float(width), l_m=float(length),
                                     **measure(y[subset], values[subset], yspan, threshold)))
    tmp = out / "predictions.tmp"
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, row_id=FRAME["row_id"].to_numpy(dtype=np.int32), predicted_id_a=values)
    replace_atomic(tmp, out / "predictions.npz")
    atomic_csv(out / "metrics.csv", [dict(partition=name, **metrics) for name, metrics in scores.items()])
    return dict(meta, status="ok", metrics=scores, distance=bins, geometry=geometry,
                current_threshold_a=threshold, split_sha256=hashlib.sha256(source.with_suffix(".npz").read_bytes()).hexdigest())
