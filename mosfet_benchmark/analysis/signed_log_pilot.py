"""Test a signed-log and linear-current loss on existing TaylorHyperNN models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from torch.nn.functional import smooth_l1_loss

from benchmark import count_parameters
from mosfet_benchmark import fit as training
from mosfet_benchmark.data import FEATURES, SETS, TARGET, normalize, replace_atomic, write_json
from mosfet_benchmark.models import VARIANTS, build, model_label

REFERENCE_A = 1e-9
DEGREES = (2, 10, 18)
MODELS = tuple(f"{variant}_{degree}" for degree in DEGREES for variant in VARIANTS)
SOURCE = "https://arxiv.org/pdf/2611.21594#page=9"
CPU = torch.device("cpu")


class SignedLogLoss:
    """Compare current predictions in signed-log space and linear Huber space."""

    def __init__(self, current, ymin, yspan):
        signed = np.sign(current) * np.log1p(np.abs(current) / REFERENCE_A)
        self.center = float(signed.mean())
        self.spread = float(signed.std())
        self.linear_scale = float(np.quantile(np.abs(current), .99))
        self.ymin = ymin
        self.yspan = yspan
        if self.spread <= 0 or self.linear_scale <= 0:
            raise ValueError("Training current must have a positive signed-log spread and current scale")

    def encode(self, current):
        signed = np.sign(current) * np.log1p(np.abs(current) / REFERENCE_A)
        return torch.from_numpy(np.column_stack(((signed - self.center) / self.spread, current / self.linear_scale)))

    def decode(self, prediction):
        return (prediction + 1) * (.5 * self.yspan) + self.ymin

    def __call__(self, prediction, target):
        current = self.decode(prediction.flatten())
        positive = current >= 0
        magnitude = torch.where(positive, current, -current)
        log_current = torch.log1p(magnitude / REFERENCE_A)
        signed = torch.where(positive, log_current, -log_current)
        log_mse = ((signed - self.center) / self.spread - target[:, 0]).square().mean()
        linear_huber = smooth_l1_loss(current / self.linear_scale, target[:, 1], beta=1.0)
        return log_mse + linear_huber


def evaluate(actual, predicted, span, threshold):
    if not len(actual):
        return {"status": "empty", "n": 0}
    if not np.isfinite(predicted).all():
        return {"status": "nonfinite_prediction", "n": len(actual),
                "nonfinite_predictions": int((~np.isfinite(predicted)).sum())}
    try:
        scores = training.measure(actual, predicted, span, threshold)
    except FloatingPointError as error:
        return {"status": "nonfinite_metric", "n": len(actual), "error": str(error)}
    valid = (np.abs(actual) >= threshold) & (actual != 0)
    percent_error = 100 * np.abs(predicted[valid] - actual[valid]) / np.abs(actual[valid])
    above_1ua = np.abs(actual) >= 1e-6
    above_1ma = np.abs(actual) >= 1e-3
    scores["median_ape_pct"] = float(np.median(percent_error)) if valid.any() else None
    scores["median_ape_ge_1ua_pct"] = (
        float(np.median(100 * np.abs(predicted[above_1ua] - actual[above_1ua]) / np.abs(actual[above_1ua])))
        if above_1ua.any() else None
    )
    scores["median_ape_ge_1ma_pct"] = (
        float(np.median(100 * np.abs(predicted[above_1ma] - actual[above_1ma]) / np.abs(actual[above_1ma])))
        if above_1ma.any() else None
    )
    for metric, value in scores.items():
        if isinstance(value, float) and not np.isfinite(value):
            return {"status": "nonfinite_metric", "n": len(actual), "error": metric}
    return {"status": "ok", **scores}


def run_job(root, out, experiment, seed, key, epochs):
    folder = out / "runs" / experiment / f"{seed:02d}" / key
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "result.json"
    if result_path.is_file():
        return
    split_path = root / "splits" / f"{experiment}_{seed:02d}"
    info = json.loads(split_path.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(split_path.with_suffix(".npz")) as stored:
        partitions = {part: stored[part] for part in stored.files}
    train, val = partitions["train"], partitions["val"]
    current = training.FRAME[TARGET].to_numpy()
    features = training.FRAME[FEATURES].to_numpy()
    x = torch.from_numpy(normalize(features, np.array(info["xmin"]), np.array(info["xspan"])))
    objective = SignedLogLoss(current[train], info["ymin"], info["yspan"])
    y = objective.encode(current)
    model = build(key, seed)
    common = dict(experiment=experiment, seed=seed, model=key, model_name=model_label(key),
                  parameters=count_parameters(model), signed_log_center=objective.center,
                  signed_log_std=objective.spread, linear_scale_a=objective.linear_scale)
    try:
        details = training.fit(model, x[train], y[train], x[val], y[val], seed, folder, CPU, epochs, objective=objective)
        model.eval()
        predicted = objective.decode(training.predict(model, x)).numpy()
        row_ids = training.FRAME["row_id"].to_numpy()
        tmp = folder / "predictions.tmp"
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, row_id=row_ids, predicted_id_a=predicted)
        replace_atomic(tmp, folder / "predictions.npz")
        prior = root / "full" / "runs" / experiment / f"{seed:02d}" / key / "predictions.npz"
        old = None
        if prior.is_file():
            with np.load(prior) as stored:
                if not np.array_equal(stored["row_id"], row_ids):
                    raise ValueError("Prior prediction row IDs differ")
                old = stored["predicted_id_a"]
        metrics = {}
        for partition, indices in partitions.items():
            truth = current[indices]
            args = (info["yspan"], info["current_threshold_a"])
            metrics[partition] = dict(
                hybrid=evaluate(truth, predicted[indices], *args),
                linear_mse=evaluate(truth, old[indices], *args) if old is not None else {"status": "unavailable"},
            )
        failed = [p for p, m in metrics.items() if m["hybrid"]["status"] not in ("ok", "empty")]
        result = dict(common, **details, status="evaluation_failure" if failed else "ok",
                      failed_partitions=failed, metrics=metrics)
    except Exception as error:
        result = dict(common, status="failed", error=f"{type(error).__name__}: {error}")
        (folder / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
    write_json(result_path, result)
    print(f"{experiment:8s} seed={seed:02d} {key:20s} {result['status']}", flush=True)


def numeric(value, scale=1.):
    return "N/A" if value is None or not np.isfinite(value) else f"{value*scale:.3g}"


def publish(out, config):
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "runs").glob("*/*/*/result.json"))]
    rows = []
    for run in results:
        for part, detail in run.get("metrics", {}).items():
            for objective, metrics in detail.items():
                rows.append(dict(experiment=run["experiment"], partition=part, model=run["model"],
                                 model_name=run["model_name"], seed=run["seed"], objective=objective, **metrics))
    data = pd.DataFrame(rows)
    training.atomic_csv(out / "metrics.csv", data)
    training.atomic_csv(out / "runs.csv", [{k: v for k, v in r.items() if k != "metrics"} for r in results])
    lines = [
        "# TaylorHyperNN signed-log pilot", "",
        f"Matched measured IHP NMOS-HV splits, seeds {config['seeds']}, degrees 2, 10 and 18, "
        f"and up to {config['epochs']} hybrid epochs. The reference uses the saved linear-MSE fits, "
        "which allowed up to 500 epochs. Both versions use the same current output and model architecture.", "",
        "The hybrid uses MSE on standardized signed-log currents with a 1 nA reference and an equally weighted "
        "linear Huber term. Global signed-log statistics and the linear 99th-percentile scale come from training rows.", "",
        "## Paper comparison", "",
        "| Aspect | Wang et al. | This IHP pilot |",
        "|---|---|---|",
        "| Data and task | SKY130 at 77 K. NGSpice generates the neural surrogate labels. Measured curves guide BSIM4 extraction. | Measured IHP SG13G2 NMOS-HV at 27 °C. TaylorHyperNN predicts each current directly. |",
        "| Network output | All output and transfer curves per parameter vector, using four 1,024-unit GELU hidden layers. | One current per operating point, with the existing parameter-matched TaylorHyperNN variants. |",
        "| Loss | Signed-log MSE with pointwise scaling over the simulator bank, plus Huber with curve-specific current scales. | Same two loss terms with train-only global scales. A measured operating point has one current target. |",
        "| Training schedule | AdamW, LR 0.001, weight decay 0.00001, batch 512, cosine decay, 200 epochs, patience 25. | Same initial LR and weight decay, batch 256 and the existing plateau schedule with patience 50. |",
        "| Evaluation | Per-curve RMSE divided by mean absolute measured current on fitted devices. NGSpice generates the final currents. | Percent errors and RMSE on the existing held-out measured rows and devices. |", "",
        f"{len(results)} of {config['planned_runs']} results recorded. "
        f"{sum(r['status'] == 'failed' for r in results)} training failures and "
        f"{sum(r['status'] == 'evaluation_failure' for r in results)} runs with a numerical evaluation failure.", "",
        "## Paired test and holdout results", "",
        "| Experiment | Partition | Model | Seed | Median % error, old → hybrid | MAPE, old → hybrid | Log RMSE (decades), old → hybrid | RMSE (µA), old → hybrid | Hybrid status |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for run in results:
        for part, detail in run.get("metrics", {}).items():
            if part in ("train", "val", "geometry_inside"):
                continue
            old, new = detail["linear_mse"], detail["hybrid"]
            values = " | ".join(f"{numeric(old.get(k), s)} → {numeric(new.get(k), s)}"
                                for k, s in (("median_ape_pct", 1.), ("mape_pct", 1.),
                                             ("log_rmse_decades", 1.), ("rmse_a", 1e6)))
            lines.append(f"| {run['experiment']} | {part} | {run['model_name']} | {run['seed']} | {values} | {new['status']} |")
    lines += ["", f"[Adapted from Wang et al., Appendix A]({SOURCE}) · [Full metrics](metrics.csv) · [Run statuses](runs.csv)", ""]
    tmp = out / "REPORT.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    replace_atomic(tmp, out / "REPORT.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--stage", default="signed_log_pilot")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Epochs and workers must be positive and seeds must be unique")
    base = Path(__file__).resolve().parents[1]
    root = base / "artifacts"
    out = root / args.stage
    out.mkdir(exist_ok=True)
    config_path = out / "config.json"
    if args.report_only:
        publish(out, json.loads(config_path.read_text(encoding="utf-8")))
        return
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    config = dict(
        source=SOURCE, reference_current_a=REFERENCE_A, epochs=args.epochs, seeds=args.seeds,
        experiments=list(SETS), models=list(MODELS), objective="standardized signed-log MSE + scaled linear Huber",
        network_output="linear current, normalized using the original train-only min/max",
        huber_beta=1., signed_log_weight=1., linear_huber_weight=1., linear_scale_train_quantile=.99,
        protocol=training.PROTOCOL | {"max_epochs": args.epochs, "objective": "hybrid"},
        code_sha256={p.name: sha256(p.read_bytes()).hexdigest()
                     for p in (Path(__file__), base / "fit.py", base / "models.py", base.parent / "taylor_hyper_nn.py")},
        planned_runs=len(SETS) * len(args.seeds) * len(MODELS),
    )
    with FileLock(out / ".run.lock", timeout=0):
        if config_path.exists() and config != json.loads(config_path.read_text(encoding="utf-8")):
            raise ValueError("This pilot stage already has different settings")
        write_json(config_path, config)
        jobs = list(product(SETS, args.seeds, MODELS))
        with ProcessPoolExecutor(args.workers, initializer=training.initialize, initargs=(root, [])) as pool:
            futures = [pool.submit(run_job, root, out, experiment, seed, key, args.epochs)
                       for experiment, seed, key in jobs]
            for task in futures:
                task.result()
        publish(out, config)


if __name__ == "__main__":
    main()
