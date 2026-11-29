"""Summarize predicted-minus-measured drain current on matched benchmark rows."""

import numpy as np
import pandas as pd

CURRENT_BANDS = (
    ("all", 0., np.inf),
    ("<1 nA", 0., 1e-9),
    ("1 nA to <1 µA", 1e-9, 1e-6),
    ("1 µA to <10 µA", 1e-6, 1e-5),
    ("10 µA to <100 µA", 1e-5, 1e-4),
    ("100 µA to <1 mA", 1e-4, 1e-3),
    ("≥1 mA", 1e-3, np.inf),
)
PARTITIONS = ("train", "test", "extra", "geometry_inside", "geometry_outside")
PERCENT_COLUMNS = (
    "experiment", "partition", "model", "current_band", "seeds", "matched_seeds",
    "seed_rows", "relative_rows", "relative_excluded_pct", "median_signed_pct",
    "median_abs_relative_pct", "mape_pct", "p95_abs_relative_pct",
    "signed_lower95_pct", "signed_upper95_pct",
)


def error_statistics(pieces, band):
    label, lower, upper = band
    selected = []
    for seed, current, error, threshold in pieces:
        magnitude = np.abs(current)
        mask = (magnitude >= lower) & (magnitude < upper)
        if mask.any():
            selected.append((seed, magnitude[mask], error[mask], threshold))
    if not selected:
        return None

    error = np.concatenate([e for _, _, e, _ in selected])
    absolute = np.abs(error)
    relative = []
    for _, current, residual, threshold in selected:
        eligible = (current >= threshold) & (current > 0)
        relative.append(residual[eligible] / current[eligible] * 100)
    pct = np.concatenate(relative)
    abs_pct = np.abs(pct)
    pct_low, pct_high = np.quantile(pct, (.025, .975)) if len(pct) else (None, None)
    seed_mse = [np.mean(e**2) for _, _, e, _ in selected]
    lower95, upper95 = np.quantile(error, (.025, .975))
    return dict(
        current_band=label, lower_current_a=lower, upper_current_a=upper if np.isfinite(upper) else None,
        seeds=" ".join(str(seed) for seed, _, _, _ in selected), matched_seeds=len(selected),
        seed_rows=len(error), mean_signed_a=np.mean(error), median_signed_a=np.median(error),
        mean_seed_mae_a=np.mean([np.mean(np.abs(e)) for _, _, e, _ in selected]),
        mean_seed_mse_a2=np.mean(seed_mse), mean_seed_rmse_a=np.mean(np.sqrt(seed_mse)),
        median_abs_a=np.median(absolute), p95_abs_a=np.quantile(absolute, .95),
        signed_lower95_a=lower95, signed_upper95_a=upper95,
        median_signed_pct=np.median(pct) if len(pct) else None,
        median_abs_relative_pct=np.median(abs_pct) if len(pct) else None,
        mape_pct=np.mean(abs_pct) if len(pct) else None,
        p95_abs_relative_pct=np.quantile(abs_pct, .95) if len(pct) else None,
        signed_lower95_pct=pct_low, signed_upper95_pct=pct_high,
        relative_rows=len(pct), relative_excluded_pct=100 * (1 - len(pct) / len(error)),
    )


def summarize_current_errors(root, scores, prediction_paths, models):
    if scores.empty:
        return []
    measured = pd.read_csv(root / "processed" / "measurements.csv", usecols=["row_id", "id_a"],
                           float_precision="round_trip")
    row_ids = measured["row_id"].to_numpy()
    current = measured["id_a"].to_numpy()
    if not np.array_equal(row_ids, np.arange(len(row_ids))):
        raise ValueError("Measurement row IDs must equal their positions")
    output = []
    for experiment, data in scores.groupby("experiment"):
        partitions = {}
        for partition in PARTITIONS:
            local = data[data["partition"] == partition]
            paired = local.pivot(index="seed", columns="model", values="rmse_a").reindex(columns=models).dropna()
            if not paired.empty:
                partitions[partition] = paired.index.tolist()
        seeds = sorted({seed for group in partitions.values() for seed in group})
        if not seeds:
            continue
        split = {}
        for seed in seeds:
            with np.load(root / "splits" / f"{experiment}_{seed:02d}.npz") as stored:
                split[seed] = {part: stored[part] for part, group in partitions.items() if seed in group}
        metrics = data.set_index(["seed", "model", "partition"])
        for model in models:
            pieces = {p: [] for p in partitions}
            for seed in seeds:
                with np.load(prediction_paths[experiment, seed, model]) as predicted:
                    if not np.array_equal(predicted["row_id"], row_ids):
                        raise ValueError(f"Prediction and measurement row IDs differ for {experiment}/{seed}/{model}")
                    residual = predicted["predicted_id_a"] - current
                for partition, ids in split[seed].items():
                    result = metrics.loc[(seed, model, partition)]
                    if not np.isclose(np.sqrt(np.mean(residual[ids]**2)), result["rmse_a"], rtol=1e-10, atol=1e-15):
                        raise ValueError(f"Residual RMSE differs from the saved result for {experiment}/{seed}/{model}/{partition}")
                    pieces[partition].append((seed, current[ids], residual[ids], result["threshold_a"]))
            for partition, subset in pieces.items():
                for band in CURRENT_BANDS:
                    stats = error_statistics(subset, band)
                    if stats is not None:
                        output.append(dict(experiment=experiment, partition=partition, model=model, **stats))
    return output
