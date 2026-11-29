"""Plot loss, error, and generalization from paired full-benchmark runs."""

import csv
import json
from pathlib import Path
from statistics import mean

from plot_snapshot import BASELINES, DEGREES, ENDPOINTS, PHYSICS, VARIANTS, save
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, SymmetricalLogLocator

REFERENCES = BASELINES | PHYSICS
REFERENCE_LINES = ("--", ":", "-.", (0, (2, 2, 5, 2)), (0, (6, 2)), (0, (3, 2)))
MODELS = (*REFERENCES, *(f"{variant}_{degree}" for variant in VARIANTS for degree in DEGREES))
EXPERIMENTS = tuple(ENDPOINTS)
EXTRAPOLATION = ("vgs", "vds", "geometry")
HOLDOUT = {"vgs": "extra", "vds": "extra", "geometry": "geometry_outside"}
ERRORS = (
    ("rmse_a", "RMSE (µA)", 1e6, "log"),
    ("mae_a", "MAE (µA)", 1e6, "log"),
    ("mse_a2", "MSE (µA²)", 1e12, "log"),
    ("mape_pct", "MAPE (%)", 1, "log"),
    ("r2", "R²", 1, "r2"),
    ("log_rmse_decades", "Log RMSE (decades)", 1, "linear"),
)


def load_runs(folder):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    runs = {}
    for path in sorted((folder / "runs").glob("*/*/*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        runs[result["experiment"], result["seed"], result["model"]] = result
    cohorts = {
        experiment: [seed for seed in config["seeds"]
                     if all(runs.get((experiment, seed, k), {}).get("status") == "ok" for k in MODELS)]
        for experiment in EXPERIMENTS
    }
    return config, runs, cohorts


def values_for(runs, cohorts, experiment, field, partition=None, factor=1):
    def value(seed, model):
        run = runs[experiment, seed, model]
        entry = run.get("metrics", {}).get(partition, {}) if partition else run
        number = entry.get(field)
        return number * factor if number is not None else None

    seeds = [s for s in cohorts[experiment] if all(value(s, k) is not None for k in MODELS)]
    return seeds, {k: [value(s, k) for s in seeds] for k in MODELS}


def draw(ax, seeds, values, scale):
    if scale == "log":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
    elif scale in ("gap", "r2"):
        knee = 1e-5 if scale == "gap" else 1
        ax.set_yscale("symlog", linthresh=knee)
        ax.yaxis.set_major_locator(SymmetricalLogLocator(linthresh=knee, base=10))
        ax.yaxis.get_major_locator().set_params(numticks=6)
        ax.axhline(0, color="#8F9CA9", lw=.8, zorder=0)
    if scale != "linear":
        ax.yaxis.set_minor_formatter(NullFormatter())
    if not seeds:
        ax.text(.5, .5, "No paired results", transform=ax.transAxes, ha="center", va="center", color="#53667B")
        return
    for variant, (_, color) in VARIANTS.items():
        series = [values[f"{variant}_{d}"] for d in DEGREES]
        if len(seeds) > 1:
            ax.fill_between(DEGREES, list(map(min, series)), list(map(max, series)), color=color, alpha=.15, lw=0)
        ax.plot(DEGREES, list(map(mean, series)), color=color, lw=1.6, marker="o", ms=3.5, zorder=3)
    for (model, (_, color)), linestyle in zip(REFERENCES.items(), REFERENCE_LINES, strict=True):
        series = values[model]
        ax.axhline(mean(series), color=color, lw=1.15, ls=linestyle, alpha=.92, zorder=2)
    ax.set_xticks(DEGREES)
    ax.grid(axis="y", which="major", linewidth=.7)


def grid(header, experiments, rows):
    height = 1.95*rows + 1.8
    fig, axes = plt.subplots(rows, len(experiments), squeeze=False, sharey="row", sharex="col",
                             figsize=(3.38*len(experiments)+.55, height))
    fig.subplots_adjust(left=.102, right=.985, bottom=.94/height, top=1-.92/height,
                        hspace=.39, wspace=.28)
    fig.suptitle(header, fontsize=17, fontweight="semibold", x=.025, y=1-.15/height, ha="left")
    fig.supxlabel("X-axis · TaylorHyperNN polynomial degree (2, 6, 10, 14, 18)",
                  fontsize=12, fontweight="semibold", y=.57/height)
    refs = [Line2D([], [], label=name, color=color, lw=1.4, ls=ls)
            for (name, color), ls in zip(REFERENCES.values(), REFERENCE_LINES, strict=True)]
    variants = [Line2D([], [], label=name, color=color, lw=1.6, marker="o", ms=4) for name, color in VARIANTS.values()]
    fig.legend(handles=variants + refs, loc="lower center", bbox_to_anchor=(.50, .03/height),
               frameon=False, ncols=5, fontsize=8.2,
               title="Mean across paired seeds · Taylor shading spans observed seed values", title_fontsize=8.4)
    for ax in axes.flat:
        ax.tick_params(axis="x", labelsize=9.2, labelbottom=True)
        ax.tick_params(axis="y", labelsize=8.5, labelleft=True)
        ax.spines["left"].set_visible(True)
    return fig, axes


def record(out, chart, experiment, source, field, factor, seeds, values):
    for model, sequence in values.items():
        if sequence:
            out.append(dict(figure=chart, experiment=experiment, partition=source,
                            metric=field, displayed_unit_multiplier=factor, model=model,
                            seeds=" ".join(map(str, seeds)), n=len(seeds),
                            mean=mean(sequence), minimum=min(sequence), maximum=max(sequence)))


def heading(experiment, label, n, expected):
    title = label if label else ENDPOINTS[experiment][1]
    return f"{title}\n{n}/{expected} paired seeds"


def plot_loss(runs, cohorts, expected, out, records):
    name = "01_train_test_holdout_loss"
    fig, axes = grid("Normalized drain-current loss", EXPERIMENTS, 3)
    for col, experiment in enumerate(EXPERIMENTS):
        label = f"{experiment.upper()} holdout" if experiment in ("vgs", "vds") else None
        axes[0, col].set_title(heading(experiment, label, len(cohorts[experiment]), expected), fontsize=9.3)
        for row, (partition, label) in enumerate((("train", "Train MSE"), ("test", "Test MSE"),
                                                   (HOLDOUT.get(experiment), "Extrapolation MSE"))):
            ax = axes[row, col]
            if col == 0:
                ax.set_ylabel(f"Y-axis · {label}", fontsize=10.5, fontweight="semibold")
            if partition is None:
                ax.text(.5, .5, "No extrapolation split", transform=ax.transAxes, ha="center", color="#53667B")
                ax.tick_params(bottom=False, labelbottom=False, left=False, labelleft=False)
                continue
            seeds, values = values_for(runs, cohorts, experiment, "loss", partition)
            draw(ax, seeds, values, "log")
            if row == 2 and col == 1:
                ax.tick_params(axis="y", labelleft=True)
            if row == 2 and experiment == "geometry":
                ax.set_title(f"Outside training hull · {len(seeds)}/{expected}", fontsize=8.3)
            record(records, name, experiment, partition, "loss", 1, seeds, values)
    save(fig, out, name)


def plot_errors(runs, cohorts, expected, out, records, extra):
    name = "03_extrapolation_error_metrics" if extra else "02_test_error_metrics"
    experiments = EXTRAPOLATION if extra else EXPERIMENTS
    header = "Extrapolation prediction errors" if extra else "Test-set prediction errors"
    fig, axes = grid(header, experiments, len(ERRORS))
    for col, experiment in enumerate(experiments):
        partition = HOLDOUT[experiment] if extra else "test"
        label = ("Geometry outside training hull" if extra else "All held-out geometries") if experiment == "geometry" else (
            ENDPOINTS[experiment][1] if extra or experiment == "domain" else f"{experiment.upper()} in-domain test")
        for row, (metric, unit, factor, scale) in enumerate(ERRORS):
            ax = axes[row, col]
            seeds, values = values_for(runs, cohorts, experiment, metric, partition, factor)
            draw(ax, seeds, values, scale)
            if col == 0:
                ax.set_ylabel(f"Y-axis · {unit}", fontsize=10.2, fontweight="semibold")
            if row == 0:
                primary_n = len(seeds)
                ax.set_title(heading(experiment, label, len(seeds), expected), fontsize=9.3)
            elif len(seeds) != primary_n:
                ax.text(.98, .98, f"n = {len(seeds)}", transform=ax.transAxes, ha="right", va="top", fontsize=7.2)
            record(records, name, experiment, partition, metric, factor, seeds, values)
    save(fig, out, name)


def plot_gaps(runs, cohorts, expected, out, records):
    name = "04_generalization_gaps"
    fig, axes = grid("Generalization and extrapolation gaps", EXPERIMENTS, 2)
    for col, experiment in enumerate(EXPERIMENTS):
        first = "held_out_geometry_gap" if experiment == "geometry" else "generalization_gap"
        second = "geometry_extrapolation_gap" if experiment == "geometry" else "extrapolation_gap"
        for row, metric in enumerate([first, second]):
            ax = axes[row, col]
            seeds, values = values_for(runs, cohorts, experiment, metric)
            if row == 0:
                label = "Unseen geometry" if experiment == "geometry" else (
                    "In-domain" if experiment == "domain" else f"{experiment.upper()} experiment")
                ax.set_title(heading(experiment, label, len(seeds), expected), fontsize=9.3)
            elif experiment != "domain":
                comparison = "Outside hull − inside hull" if experiment == "geometry" else "Extrapolation − in-domain test"
                ax.set_title(f"{comparison} · {len(seeds)}/{expected} seeds", fontsize=8.4)
            if row == 1 and experiment == "domain":
                ax.text(.5, .5, "No extrapolation split", transform=ax.transAxes, ha="center", color="#53667B")
                ax.tick_params(bottom=False, labelbottom=False, left=False, labelleft=False)
            else:
                draw(ax, seeds, values, "gap")
                if row == 1 and col == 1:
                    ax.tick_params(axis="y", labelleft=True)
            if col == 0:
                term = "Test − train MSE" if row == 0 else "Extrapolation gap"
                ax.set_ylabel(f"Y-axis · {term}", fontsize=10.5, fontweight="semibold")
            record(records, name, experiment, "gap", metric, 1, seeds, values)
    save(fig, out, name)


def plot_overview(runs, cohorts, out):
    endpoints = [
        ("domain", "test", "In-domain test"),
        ("vgs", "test", "VGS in-domain test"),
        ("vds", "test", "VDS in-domain test"),
        ("geometry", "test", "Unseen geometry"),
        ("vgs", "extra", "VGS extrapolation"),
        ("vds", "extra", "VDS extrapolation"),
        ("geometry", "geometry_outside", "Outside-hull geometry"),
    ]
    groups = [("TaylorHyperNN", "#2366A5", "o"), ("Other models", "#8A5939", "D")]
    best = []
    for experiment, partition, label in endpoints:
        seeds, values = values_for(runs, cohorts, experiment, "rmse_a", partition, 1e6)
        if seeds:
            scores = {key: mean(sequence) for key, sequence in values.items()}
            taylor = min((k for k in scores if k not in REFERENCES), key=scores.get)
            reference = min(REFERENCES, key=scores.get)
            best.append((label, len(seeds), [(taylor, scores[taylor]), (reference, scores[reference])]))
    if not best:
        return

    fig, ax = plt.subplots(figsize=(10, 5.7))
    fig.subplots_adjust(left=.28, right=.97, top=.775, bottom=.16)
    fig.text(.05, .94, "Lowest drain-current RMSE by test", fontsize=17, fontweight="semibold")
    fig.text(.05, .878, "Preliminary means across matched full-benchmark seeds", fontsize=10.5, color="#53667B")
    observations = [value for _, _, winners in best for _, value in winners]
    for row, (_, _, winners) in enumerate(best):
        for offset, (key, value), (_, color, marker) in zip((-.17, .17), winners, groups, strict=True):
            position = row + offset
            ax.scatter(value, position, color=color, marker=marker, s=38, zorder=3)
            if key in REFERENCES:
                name = REFERENCES[key][0]
            else:
                variant, degree = key.split("_")
                name = f"{VARIANTS[variant][0]} d={degree}"
            ax.annotate(f"{name} · {value:,.1f}", (value, position), xytext=(7, 0),
                        textcoords="offset points", color=color, va="center", fontsize=8.8)
    labels = [f"{label}\n{count} paired seed{'s' if count > 1 else ''}" for label, count, _ in best]
    ax.set(xscale="log", xlim=(min(observations)*.75, max(observations)*2.65),
           ylim=(len(best)-.5, -.5), yticks=range(len(best)), yticklabels=labels)
    ax.axhline(3.5, color="#B6C2CE", lw=.9)
    ax.set_xlabel("X-axis · Drain-current RMSE (µA, log scale)", fontsize=11, fontweight="semibold")
    ax.set_ylabel("Y-axis · Benchmark test", fontsize=11, fontweight="semibold")
    ax.xaxis.set_major_locator(LogLocator(numticks=6))
    ax.tick_params(axis="y", length=0, pad=6, labelsize=9)
    ax.grid(axis="x", which="major", linewidth=.7)
    handles = [Line2D([], [], label=f"Lowest {name} RMSE", color=color, marker=marker, ls="")
               for name, color, marker in groups]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, ncols=2, fontsize=9)
    save(fig, out, "00_rmse_overview")


def main():
    root = Path(__file__).resolve().parents[1] / "artifacts"
    out = root / "loss_error_generalization"
    out.mkdir(exist_ok=True)
    config, runs, cohorts = load_runs(root / "full")
    expected = len(config["seeds"])
    records = []
    plot_overview(runs, cohorts, out)
    plot_loss(runs, cohorts, expected, out, records)
    plot_errors(runs, cohorts, expected, out, records, extra=False)
    plot_errors(runs, cohorts, expected, out, records, extra=True)
    plot_gaps(runs, cohorts, expected, out, records)
    with (out / "chart_data.csv").open("w", encoding="utf-8", newline="") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps({"paired_seeds": cohorts, "chart_rows": len(records),
                      "successful_neural_runs": sum(model not in PHYSICS and r["status"] == "ok"
                                                   for (_, _, model), r in runs.items())}))


if __name__ == "__main__":
    main()
