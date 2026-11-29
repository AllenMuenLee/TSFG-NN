"""Graph completed physical runs and fully paired neural cohorts from live results."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D

ENDPOINTS = {
    "domain": ("test", "In-domain"),
    "vgs": ("extra", "VGS extrapolation"),
    "vds": ("extra", "VDS extrapolation"),
    "geometry": ("test", "Unseen geometry"),
}
PHYSICS = {"psp": ("PSP 103.6", "#6A4986"), "square_law": ("Square law", "#B35D39")}
BASELINES = {"relu": ("Classical NN (ReLU)", "#49566A"), "tanh": ("Classical NN (Tanh)", "#70869C"),
             "kan": ("KAN", "#A4720C"), "dnn_gan": ("DNN + GAN", "#687C2A")}
VARIANTS = {"polynomial": ("Original", "#2366A5"), "additive": ("Additive exp", "#BB4B36"),
            "multiplicative": ("Multiplicative exp", "#0C806D")}
DEGREES = (2, 6, 10, 14, 18)
SECONDARY = "#53667B"

plt.rcParams.update({
    "font.size": 10, "text.color": "#253448", "axes.labelcolor": "#253448",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#A8B4C0", "axes.axisbelow": True, "grid.color": "#E0E7EE",
    "axes.titleweight": "semibold", "figure.facecolor": "white",
    "savefig.facecolor": "white", "svg.fonttype": "none",
})


def save(fig, output, name):
    for extension in ("png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=300, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def plot_physics(rows, output):
    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    fig.subplots_adjust(left=.24, right=.97, bottom=.20, top=.77)
    fig.text(.06, .94, "Physics baselines on measured NMOS-HV devices", size=16, weight="bold")
    fig.text(.06, .873, "Mean drain-current RMSE across 25 splits", size=11, color=SECONDARY)
    for y, experiment in enumerate(ENDPOINTS):
        for i, (key, (_, color)) in enumerate(PHYSICS.items()):
            values = rows[experiment, key]
            center, spread = mean(values), stdev(values)
            position = y + (i - .5)*.31
            ax.barh(position, center, height=.25, color=color, alpha=.92)
            ax.errorbar(center, position, xerr=spread, fmt="none", capsize=3,
                        color="#263649", elinewidth=1.1, capthick=1.1)
            ax.text(center + spread + 8, position, f"{center:.1f}", va="center", color=color, size=9)
    handles = [Line2D([], [], color=c, lw=6, label=n) for n, c in PHYSICS.values()]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.015), ncols=2, frameon=False)
    maximum = max(mean(v) + stdev(v) for v in rows.values())
    ax.set(xlim=(0, maximum*1.13), ylim=(3.5, -.5), yticks=range(4),
           yticklabels=[name for _, name in ENDPOINTS.values()], xlabel="Drain-current RMSE (µA)")
    ax.tick_params(axis="y", length=0, pad=12)
    ax.grid(axis="x")
    fig.text(.06, .04, "Whiskers show ±1 sample SD. PSP voltage-holdout predictions are fixed across splits.",
             color=SECONDARY, size=8.7)
    save(fig, output, "physics_rmse")


def plot_neural(rows, cohorts, keys, output):
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 8.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.18, right=.98, bottom=.13, top=.83, wspace=.12)
    fig.text(.055, .956, "Neural benchmark in progress", size=18, weight="bold")
    fig.text(.055, .91, "Matched seeds with completed runs for every model in an endpoint", size=11, color=SECONDARY)
    values = [x for sequence in rows.values() for x in sequence if x > 0]
    lower, upper = min(values)*.72, max(values)*1.35
    for ax, (experiment, (_, title)) in zip(axes, ENDPOINTS.items(), strict=True):
        seeds = cohorts[experiment]
        ax.set_title(f"{title}\n{len(seeds)} of 25 paired seeds", fontsize=10.2, pad=11)
        ax.set(xscale="log", xlim=(lower, upper), ylim=(len(keys)-.5, -.5))
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10, numticks=7))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.grid(axis="x", which="major")
        ax.tick_params(axis="y", length=0)
        for y in range(0, len(keys), 2):
            ax.axhspan(y-.5, y+.5, color="#F3F6F9", alpha=.66, zorder=-1)
        if not seeds:
            ax.text(.5, .5, "Awaiting paired results", transform=ax.transAxes, ha="center")
            continue
        for key, (_, color) in PHYSICS.items():
            ax.axvline(mean(rows[experiment, key]), color=color, linestyle="--", lw=1.15, alpha=.85)
        for y, (key, _, color) in enumerate(keys):
            observations = rows[experiment, key]
            if len(observations) > 1:
                ax.hlines(y, min(observations), max(observations), color=color, alpha=.48, lw=1.4)
                ax.scatter(observations, [y]*len(observations), facecolors="white",
                           edgecolors=color, s=20, linewidths=.8, zorder=3)
            ax.scatter(mean(observations), y, marker="D", color=color, s=25,
                       edgecolors="white", linewidths=.6, zorder=4)
    axes[0].set(yticks=range(len(keys)), yticklabels=[label for _, label, _ in keys])
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    for tick, (_, _, color) in zip(axes[0].get_yticklabels(), keys, strict=True):
        tick.set_color(color)
    handles = [Line2D([], [], marker="D", color="#49566A", ls="", label="Neural mean"),
               Line2D([], [], marker="o", markerfacecolor="white", color="#49566A", ls="", label="Individual seed"),
               *[Line2D([], [], color=c, ls="--", label=n + " mean") for n, c in PHYSICS.values()]]
    fig.legend(handles=handles, loc="lower center", ncols=4, frameon=False, bbox_to_anchor=(.56, .043))
    fig.text(.57, .082, "Drain-current RMSE (µA, log scale)", ha="center", size=11)
    fig.text(.055, .016, "Reference lines use the same paired seeds as the neural models in each panel.",
             size=8.7, color=SECONDARY)
    save(fig, output, "neural_rmse_in_progress")


def main():
    root = Path(__file__).resolve().parents[1] / "artifacts"
    full, output = root / "full", root / "preview"
    output.mkdir(exist_ok=True)
    config = json.loads((full / "config.json").read_text(encoding="utf-8"))
    keys = [(k, n, c) for k, (n, c) in BASELINES.items()]
    keys += [(f"{k}_{d}", f"{n} · {d}", c) for k, (n, c) in VARIANTS.items() for d in DEGREES]
    neural = {key for key, _, _ in keys}
    compared = neural | PHYSICS.keys()
    data = {}
    for file in sorted((full / "runs").glob("*/*/*/result.json")):
        row = json.loads(file.read_text(encoding="utf-8"))
        if row["status"] == "ok":
            endpoint = ENDPOINTS[row["experiment"]][0]
            identity = row["experiment"], row["seed"], row["model"]
            data[identity] = row["metrics"][endpoint]["rmse_a"] * 1e6
    cohorts = {
        experiment: [seed for seed in config["seeds"]
                     if all((experiment, seed, key) in data for key in compared)]
        for experiment in ENDPOINTS
    }
    physical = {(e, k): [data[e, s, k] for s in config["seeds"]] for e in ENDPOINTS for k in PHYSICS}
    paired = {(e, k): [data[e, s, k] for s in seeds] for e, seeds in cohorts.items() for k in compared}
    plot_physics(physical, output)
    if any(cohorts.values()):
        plot_neural(paired, cohorts, keys, output)
    with (output / "rmse_data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["experiment", "partition", "seed", "model", "rmse_ua", "used_in_neural_preview"])
        for (e, s, k), value in sorted(data.items()):
            writer.writerow([e, ENDPOINTS[e][0], s, k, value, s in cohorts[e]])
    statuses = {"successful_neural_runs": sum(k in neural for _, _, k in data),
                "successful_physics_evaluations": sum(k in PHYSICS for _, _, k in data),
                "planned_neural_runs": config["planned_neural_runs"], "paired_seeds": cohorts}
    (output / "snapshot.json").write_text(json.dumps(statuses, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(statuses))


if __name__ == "__main__":
    main()
