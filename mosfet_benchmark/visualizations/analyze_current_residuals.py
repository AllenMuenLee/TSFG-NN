"""Measure signed drain-current errors on completed, paired full-stage runs."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import wilcoxon

from plot_loss_error_generalization import EXPERIMENTS, HOLDOUT, MODELS, REFERENCES, load_runs, values_for
from plot_snapshot import VARIANTS, save
from matplotlib import pyplot as plt

TOLERANCES = (1, 5, 10, 25, 50, 100)
VDS_MODELS = ("multiplicative_2", "additive_2", "kan", "psp")
BANDS_UA = (0, 1, 10, 100, 1000, np.inf)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_name(key):
    if key in REFERENCES:
        return REFERENCES[key][0]
    variant, degree = key.split("_")
    return f"TaylorHyperNN {VARIANTS[variant][0].lower()} d={degree}"


def measured_current(root):
    with (root / "processed" / "measurements.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if any(int(row["row_id"]) != i for i, row in enumerate(rows)):
        raise ValueError("Measurement row IDs are out of order")
    return np.array([float(r["id_a"]) for r in rows]) * 1e6


def residuals(root, measured, runs, experiment, partition, seeds, models):
    currents, errors = [], {key: [] for key in models}
    for seed in seeds:
        with np.load(root / "splits" / f"{experiment}_{seed:02d}.npz") as source:
            indices = source[partition]
        currents.append(measured[indices])
        for key in models:
            path = root / "full" / "runs" / experiment / f"{seed:02d}" / key / "predictions.npz"
            with np.load(path) as stored:
                if not np.array_equal(stored["row_id"][indices], indices):
                    raise ValueError(f"Misaligned prediction rows in {path}")
                error = stored["predicted_id_a"][indices]*1e6 - currents[-1]
            expected = runs[experiment, seed, key]["metrics"][partition]["rmse_a"] * 1e6
            if not np.isclose(np.sqrt(np.mean(error**2)), expected, rtol=1e-10):
                raise ValueError(f"Saved RMSE differs from residuals in {path}")
            errors[key].append(error)
    return currents, errors


def summarize(residual):
    absolute = np.abs(residual)
    low, high = np.percentile(residual, (2.5, 97.5))
    return dict(
        n=len(residual), mean_signed_ua=float(np.mean(residual)), median_signed_ua=float(np.median(residual)),
        central95_lower_ua=float(low), central95_upper_ua=float(high),
        mae_ua=float(np.mean(absolute)), median_abs_ua=float(np.median(absolute)),
        p95_abs_ua=float(np.quantile(absolute, .95)),
        **{f"within_{t}_ua_pct": float(100*np.mean(absolute <= t)) for t in TOLERANCES},
    )


def by_current(currents, errors):
    measured = np.abs(currents)
    rows = []
    for low, high in zip(BANDS_UA[:-1], BANDS_UA[1:], strict=True):
        mask = (measured >= low) & (measured < high)
        if not mask.any():
            continue
        for key, error in errors.items():
            selected = error[mask]
            relative = np.abs(selected) / measured[mask] * 100 if low > 0 else None
            rows.append(dict(
                model=key, model_name=model_name(key), min_measured_ua=low,
                max_measured_ua=high if np.isfinite(high) else None,
                median_measured_ua=float(np.median(measured[mask])),
                median_abs_relative_pct=float(np.median(relative)) if relative is not None else None,
                p95_abs_relative_pct=float(np.quantile(relative, .95)) if relative is not None else None,
                **summarize(selected),
            ))
    return rows


def vds_figure(errors, seeds, out):
    colors = dict(zip(VDS_MODELS, ("#0C806D", "#BB4B36", "#A4720C", "#6A4986"), strict=True))
    short = ("Taylor multiplicative d=2", "Taylor additive d=2", "KAN", "PSP 103.6")
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.35), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=.20, right=.98, bottom=.25, top=.72, wspace=.28)
    fig.text(.035, .94, "What the VDS extrapolation error means in microamps", fontsize=16, fontweight="semibold")
    fig.text(.035, .85, f"Predicted minus measured current on {len(seeds)} matched full-benchmark seeds",
             fontsize=10.5, color="#53667B")
    ax = axes[0]
    ax.set_title("Mean bias and middle 95% of signed errors", fontsize=10)
    ax.axvline(0, color="#92A2AF", linestyle="--", linewidth=1)
    for y, (key, e) in enumerate(errors.items()):
        low, high = np.percentile(e, (2.5, 97.5))
        ax.hlines(y, low, high, color=colors[key], linewidth=2.2)
        ax.scatter(np.mean(e), y, color=colors[key], marker="D", s=24, zorder=3)
    ax.set(yticks=range(len(short)), yticklabels=short, ylim=(len(short)-.45, -.55),
           xlabel="Signed drain-current error (µA)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax = axes[1]
    ax.set_title("Share of predictions within an error tolerance", fontsize=10)
    tolerances = np.geomspace(.1, 1000, 240)
    for label, (key, e) in zip(short, errors.items(), strict=True):
        coverage = np.searchsorted(np.sort(np.abs(e)), tolerances, side="right") / len(e)
        ax.plot(tolerances, coverage*100, color=colors[key], label=label, lw=1.5)
    ax.axvline(50, color="#92A2AF", linestyle="--", linewidth=1)
    ax.set(xscale="log", ylim=(0, 100), xlim=(.1, 1000),
           xlabel="Absolute error tolerance ±µA (log scale)", ylabel="Predictions within tolerance (%)")
    ax.grid(axis="both", which="major")
    fig.text(.035, .05, "Negative signed errors indicate underprediction. The dashed line on the right marks ±50 µA.",
             fontsize=8.8, color="#53667B")
    save(fig, out, "vds_current_error")


def main():
    root = Path(__file__).resolve().parents[1] / "artifacts"
    out = root / "current_residuals"
    out.mkdir(exist_ok=True)
    config, runs, cohorts = load_runs(root / "full")
    measured = measured_current(root)
    overview, paired = [], []
    vds = None
    endpoints = [(e, "test") for e in EXPERIMENTS] + list(HOLDOUT.items())
    for experiment, partition in endpoints:
        seeds, values = values_for(runs, cohorts, experiment, "rmse_a", partition, 1e6)
        if not seeds:
            continue
        best_taylor = min((k for k in MODELS if k not in REFERENCES), key=lambda k: mean(values[k]))
        best_other = min(REFERENCES, key=lambda k: mean(values[k]))
        evaluated = dict.fromkeys((best_taylor, best_other))
        if (experiment, partition) == ("vds", "extra"):
            evaluated = dict.fromkeys((*VDS_MODELS, *evaluated))
        currents, errors = residuals(root, measured, runs, experiment, partition, seeds, evaluated)
        for model, by_seed in errors.items():
            overview.append(dict(
                experiment=experiment, partition=partition, model=model, model_name=model_name(model),
                seeds=" ".join(map(str, seeds)), paired_seed_count=len(seeds),
                matched_mean_rmse_ua=mean(values[model]), **summarize(np.concatenate(by_seed)),
            ))
        if (experiment, partition) == ("vds", "extra"):
            vds = (seeds, np.concatenate(currents), {k: np.concatenate(errors[k]) for k in VDS_MODELS})
            for i, seed in enumerate(seeds):
                for model in VDS_MODELS:
                    paired.append(dict(seed=seed, model=model, model_name=model_name(model),
                                       rmse_ua=values[model][i], measured_rows=len(currents[i])))
    write_csv(out / "endpoint_residuals.csv", overview)
    if vds is None:
        raise ValueError("No complete paired VDS extrapolation seeds")
    seeds, currents, errors = vds
    write_csv(out / "vds_paired_seed_rmse.csv", paired)
    write_csv(out / "vds_current_bands.csv", by_current(currents, errors))
    values = {(row["seed"], row["model"]): row["rmse_ua"] for row in paired}
    differences = [values[s, "kan"] - values[s, "multiplicative_2"] for s in seeds]
    p = float(wilcoxon(differences, method="exact").pvalue) if len(seeds) > 1 else None
    summary = dict(vds_seeds=seeds, all_paired_seeds=cohorts,
                   vds_kan_minus_multiplicative_degree2_rmse_ua=differences,
                   vds_pair_wilcoxon_two_sided_p_unadjusted=p,
                   planned_neural_runs=config["planned_neural_runs"],
                   successful_neural_runs=sum(k not in ("psp", "square_law") and r["status"] == "ok"
                                              for (_, _, k), r in runs.items()))
    (out / "snapshot.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vds_figure(errors, seeds, out)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
