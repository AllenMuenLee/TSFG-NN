"""Paired minibatches, validation checkpointing and benchmark objectives."""

import csv
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from time import sleep

import numpy as np
import torch

PROTOCOL = {
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "batch_size": 128,
    "epochs": 500,
    "patience": 50,
    "checkpoint_interval": 5,
}


def finite_json(value):
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(item) for item in value]
    return value


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    write(temporary)
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 7:
                raise
            sleep(0.025 * (attempt + 1))


def write_json(path, obj):
    atomic(
        path,
        lambda p: p.write_text(
            json.dumps(finite_json(obj), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        ),
    )


def write_csv(path, rows, columns=()):
    fields = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))

    def write(destination):
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    atomic(path, write)


@contextmanager
def run_lock(directory):
    """Claim a task with a kernel lock that is released if the worker exits."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a+b") as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError, OSError) as error:
            if error.errno not in {11, 13, 36}:
                raise
            yield False
        else:
            yield True


def epsilon_from_train(y):
    max_abs = np.max(np.abs(y), axis=0)
    divisor = np.where(max_abs == 0, 1.0, max_abs)
    scale = max_abs * np.sqrt(np.mean((y / divisor) ** 2, axis=0))
    # An all-zero output uses epsilon=0.01, i.e. a unit reference scale.
    # Guard against underflow of epsilon for nonzero subnormal targets.
    return np.where(
        max_abs == 0, 0.01, np.maximum(0.01 * scale, np.nextafter(0.0, 1.0))
    )


def relative_loss(prediction, target, epsilon):
    return (
        ((prediction - target) / torch.maximum(target.abs(), epsilon)).square().mean()
    )


def classification_loss(logits, labels):
    return (1 - logits.softmax(dim=1).gather(1, labels[:, None])).mean()


def tensor_data(values, device, dtype, classification):
    x, y = values
    if classification:
        # Use on-demand conversion so the full 16 kHz Speech Commands dataset
        # can remain memory-mapped in its source int16 representation.
        return x, y
    return (
        torch.as_tensor(np.array(x, copy=True), dtype=dtype, device=device),
        torch.as_tensor(np.array(y, copy=True), dtype=dtype, device=device),
    )


def batch(data, index, device, dtype):
    x, y = data
    if isinstance(x, torch.Tensor):
        return x[index], y[index]
    x_batch = torch.tensor(x[index], dtype=dtype, device=device)
    y_batch = torch.tensor(y[index], dtype=torch.long, device=device)
    return x_batch, y_batch


@torch.inference_mode()
def predict(model, data, device, dtype, batch_size=128):
    model.eval()
    chunks = []
    for start in range(0, len(data[0]), batch_size):
        old = slice(start, start + batch_size)
        x, _ = batch(data, old, device, dtype)
        chunks.append(model(x).cpu())
    return torch.cat(chunks)


@torch.inference_mode()
def score_loss(model, data, loss, device, dtype, batch_size):
    model.eval()
    total = torch.zeros((), dtype=dtype, device=device)
    size = len(data[0])
    for start in range(0, size, batch_size):
        index = slice(start, start + batch_size)
        x, y = batch(data, index, device, dtype)
        total += loss(model(x), y) * len(x)
    return total.item() / size


def change_order(model, optimizer, order):
    """Resize a TaylorHyperNN coefficient head and carry its Adam state along."""
    head = model.hyper_model[-1]
    resized = {}
    for parameter in (head.weight, head.bias):
        if parameter is None or parameter not in optimizer.state:
            continue
        resized[parameter] = {
            key: model.resize_coefficients(value, order)
            if isinstance(value, torch.Tensor) and value.shape == parameter.shape
            else value
            for key, value in optimizer.state.pop(parameter).items()
        }
    replaced = model.set_order(order)
    for group in optimizer.param_groups:
        group["params"] = [replaced.get(item, item) for item in group["params"]]
    for old, new in replaced.items():
        if old in resized:
            optimizer.state[new] = resized[old]


def should_grow(history, growth, order, last_growth):
    """Add orders when train loss has not decreased over `patience` epochs.

    The comparison window starts after the most recent growth, so each order
    is trained for at least `patience` epochs before it is compared.
    """
    if growth is None or order >= growth["max_order"]:
        return False
    epoch, patience = len(history), growth["patience"]
    reference = epoch - patience
    if reference < max(1, last_growth):
        return False
    return history[epoch - 1]["train_loss"] - history[reference - 1]["train_loss"] >= 0


def fit(
    model,
    train,
    validation,
    loss,
    seed,
    out,
    device,
    dtype,
    max_epochs,
    *,
    microbatch_size=None,
    patience=PROTOCOL["patience"],
    growth=None,
):
    """Train with validation checkpointing and optional progressive order.

    With `growth` (starting_order, delta, max_order, patience), a
    TaylorHyperNN starts at `starting_order` and its coefficient head gains
    `delta` orders, up to `max_order`, whenever the epoch train loss has not
    decreased relative to the train loss `patience` epochs earlier.
    """
    # The prior repository trainer used paired randperm batches, validation
    # checkpoints, resumable optimizer state and atomic history writes.
    shuffle = torch.Generator().manual_seed(seed + 100_000)
    evaluation_batch_size = microbatch_size or PROTOCOL["batch_size"]
    checkpoint = out / "resume.pt"
    has_validation = validation is not None
    history, best_state, best_loss, best_epoch = [], None, math.inf, 0
    growth_epochs, best_order = [], None
    saved = (
        torch.load(checkpoint, map_location=device, weights_only=True)
        if checkpoint.exists()
        else None
    )
    if growth is not None:
        if saved is None and model.order != growth["starting_order"]:
            raise ValueError("The model does not start at the starting order")
        if saved is not None:
            model.set_order(saved["order"])
            model.to(device)
            growth_epochs = list(saved["growth_epochs"])
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=PROTOCOL["learning_rate"],
        foreach=True,
    )
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        shuffle.set_state(saved["shuffle"].cpu())
        history = saved["history"]
        if has_validation:
            best_state = saved["best"]
            best_loss, best_epoch = saved["best_loss"], saved["best_epoch"]
            best_order = saved.get("best_order")

    for epoch in range(len(history) + 1, max_epochs + 1):
        if (
            has_validation
            and patience is not None
            and epoch - 1 - best_epoch >= patience
        ):
            break
        model.train()
        total = torch.zeros((), dtype=dtype, device=device)
        for index in torch.randperm(len(train[0]), generator=shuffle).split(
            PROTOCOL["batch_size"]
        ):
            optimizer.zero_grad(set_to_none=True)
            # Group microbatches into the same Adam update with sample weighting.
            for chunk in index.split(evaluation_batch_size):
                x, y = batch(train, chunk, device, dtype)
                value = loss(model(x), y)
                weight = len(chunk) / len(index)
                (value if weight == 1 else value * weight).backward()
                total += value.detach() * len(x)
            optimizer.step()
        train_loss = total.item() / len(train[0])
        row = dict(epoch=epoch, train_loss=train_loss)
        if growth is not None:
            row["order"] = model.order
        if has_validation:
            row["validation_loss"] = score_loss(
                model, validation, loss, device, dtype, evaluation_batch_size
            )
        history.append(row)
        if not all(math.isfinite(value) for value in row.values()):
            write_csv(out / "history.csv", history)
            write_json(out / "history.json", history)
            invalid = ", ".join(
                f"{name}={value}"
                for name, value in row.items()
                if not math.isfinite(value)
            )
            raise FloatingPointError(f"Epoch {epoch}: {invalid}")
        if has_validation and row["validation_loss"] < best_loss:
            best_loss, best_epoch = row["validation_loss"], epoch
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
            if growth is not None:
                best_order = model.order
        if growth is not None and should_grow(
            history, growth, model.order, growth_epochs[-1] if growth_epochs else 0
        ):
            change_order(
                model,
                optimizer,
                min(model.order + growth["delta"], growth["max_order"]),
            )
            growth_epochs.append(epoch)
        stop = epoch == max_epochs or (
            has_validation and patience is not None and epoch - best_epoch >= patience
        )
        if stop or epoch % PROTOCOL["checkpoint_interval"] == 0:
            state = dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                shuffle=shuffle.get_state(),
                history=history,
            )
            if growth is not None:
                state.update(order=model.order, growth_epochs=growth_epochs)
            if has_validation:
                state.update(
                    best=best_state, best_loss=best_loss, best_epoch=best_epoch
                )
                if growth is not None:
                    state["best_order"] = best_order
            atomic(checkpoint, lambda p: torch.save(state, p))
            write_csv(out / "history.csv", history)
            write_json(out / "history.json", history)
        if stop:
            break
    orders = (
        dict(
            initial_order=growth["starting_order"],
            final_order=model.order,
            growth_epochs=growth_epochs,
        )
        if growth is not None
        else {}
    )
    if not has_validation:
        if len(history) != max_epochs:
            raise ValueError("The final epoch was not reached")
        atomic(
            out / "final.pt",
            lambda p: torch.save(
                dict(model=model.state_dict(), epoch=max_epochs, **orders), p
            ),
        )
        return {
            "epochs": max_epochs,
            "checkpoint_epoch": max_epochs,
            "stop_reason": "epoch_limit",
            **orders,
        }
    if best_state is None:
        raise FloatingPointError("No finite validation checkpoint")
    if growth is not None:
        # Evaluate the best checkpoint at the order it was trained with.
        model.set_order(best_order)
        model.to(device)
        orders["best_order"] = best_order
    model.load_state_dict(best_state)
    atomic(
        out / "best.pt",
        lambda p: torch.save(
            dict(model=best_state, epoch=best_epoch, loss=best_loss, **orders), p
        ),
    )
    return {
        "epochs": len(history),
        "best_epoch": best_epoch,
        "validation_loss": best_loss,
        "stop_reason": "early_stopping" if len(history) < max_epochs else "epoch_limit",
        **orders,
    }


def regression_metrics(y, prediction, epsilon):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        absolute_error = np.abs(prediction - y)
        relative_error = absolute_error / np.maximum(np.abs(y), epsilon)
        maximum = np.max(absolute_error)
        if np.isfinite(maximum) and maximum > 0:
            rmse = float(maximum * np.sqrt(np.mean((absolute_error / maximum) ** 2)))
            mae = float(maximum * np.mean(absolute_error / maximum))
        else:
            rmse, mae = float(maximum), float(np.mean(absolute_error))
        return {
            "evaluation_loss": float(np.mean(relative_error**2)),
            "rmse": rmse,
            "mae": mae,
            "mse": rmse * rmse,
        }


def classification_metrics(y, logits):
    pred = logits.argmax(dim=1)
    surrogate = classification_loss(logits, y).item()
    error = (
        100 * (pred != y).sum().item() / len(y)
        if torch.isfinite(logits).all()
        else math.nan
    )
    return surrogate, error
