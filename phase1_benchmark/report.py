"""Aggregate per-seed results and render the six Phase 1 figures."""

from collections import Counter, defaultdict
import math
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run import read_json, write_pair
from .training import atomic

REGRESSION_METRICS = (
    "train_loss",
    "evaluation_loss",
    "rmse",
    "mae",
    "mse",
    "generalization_gap",
    "extrapolation_degradation",
)
CLASSIFICATION_METRICS = (
    "train_loss",
    "test_loss",
    "train_error_rate",
    "test_error_rate",
    "generalization_gap",
)
COLORS = ("#2665A6", "#20866D", "#CE6F22", "#8365B1", "#A94462", "#8A6516", "#806459")
DOMAINS = {
    "in_domain": "In-domain",
    "lower": "Single-variable lower",
    "upper": "Single-variable upper",
    "simultaneous": "Simultaneous",
}


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def stats(values):
    usable = [value for value in values if finite(value)]
    return (
        mean(usable) if usable else None,
        stdev(usable) if len(usable) > 1 else None,
        len(usable),
    )


def summarize(rows, metric_names, group_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    result = []
    for group, records in sorted(groups.items()):
        status = Counter(row["status"] for row in records)
        summary = dict(
            zip(group_fields, group, strict=True),
            parameters=records[0]["parameters"],
            successful_runs=status["ok"],
            failed_runs=sum(
                status[name]
                for name in (
                    "failed",
                    "diverged",
                    "nonfinite_evaluation",
                    "evaluation_failed",
                    "infeasible",
                )
            ),
            pending_runs=status["pending"],
            unavailable_runs=status["unavailable"],
            infeasible_runs=status["infeasible"],
            planned_seeds=len(records),
        )
        for field in metric_names:
            average, deviation, count = stats(row.get(field) for row in records)
            summary.update(
                {
                    f"{field}_mean": average,
                    f"{field}_std": deviation,
                    f"{field}_n": count,
                }
            )
        result.append(summary)
    return result


def domain_kind(name):
    if name.startswith("single_"):
        return "lower" if "lower" in name else "upper"
    return "simultaneous" if name.startswith("simultaneous_") else name


def result_tables(out, plan):
    domain_rows = read_json(out / "domain_manifest.json")
    domains = defaultdict(list)
    for domain in domain_rows:
        domains[domain["dataset"], domain["seed"]].append(domain)
    regression, classification, seeds, failures = [], [], [], []
    curves = {}
    for config in plan["model_configs"]:
        dataset, model, parameters, stage = (
            config[k] for k in ("dataset", "model", "parameters", "stage")
        )
        for seed in plan["seeds"]:
            key = dict(model=model, dataset=dataset, parameters=parameters, seed=seed)
            directory = out / "runs" / str(stage) / dataset / f"{seed:02d}" / model
            result = read_json(directory / "result.json") or dict(
                key, stage=stage, status="pending"
            )
            seeds.append(result)
            metrics = read_json(directory / "metrics.json") or []
            history = read_json(directory / "history.json") or []
            if stage < 4:
                for item in history:
                    value = item["train_loss"]
                    if finite(value):
                        curve_key = (model, seed, item["epoch"])
                        average, count = curves.get(curve_key, (0.0, 0))
                        curves[curve_key] = (
                            average + (value - average) / (count + 1),
                            count + 1,
                        )
            if result["status"] not in {"ok", "pending"}:
                failures.append(result)
            if stage == 4:
                classification.append(
                    metrics[0] if metrics else dict(key, status=result["status"])
                )
                continue
            by_domain = {row["evaluation_domain"]: row for row in metrics}
            expected = [
                dict(domain="train", available=True, reason=None),
                *domains[dataset, seed],
            ]
            for info in expected:
                name = info["domain"]
                row = by_domain.get(name) or dict(
                    key,
                    evaluation_domain=name,
                    status=result["status"] if info["available"] else "unavailable",
                )
                row = dict(
                    row,
                    domain_kind=domain_kind(name),
                    unavailable_reason=info["reason"],
                )
                regression.append(row)
                if row["status"] == "nonfinite_evaluation":
                    failures.append(
                        dict(
                            key,
                            stage=stage,
                            status=row["status"],
                            evaluation_domain=name,
                            error="Raw prediction or metric was nonfinite.",
                        )
                    )
    return regression, classification, seeds, failures, curves


def paired_seed_values(rows, metric):
    """Average directions within each task, then weight datasets equally per seed."""
    grouped = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if finite(value):
            grouped[row["model"], row["dataset"], row["seed"]].append(value)
    per_seed = defaultdict(list)
    for (model, _, seed), values in grouped.items():
        per_seed[model, seed].append(mean(values))
    return {key: mean(values) for key, values in per_seed.items()}


def cross_summary(regression, model_ids):
    rows = []
    for kind in ("train", *DOMAINS):
        measure_rows = [row for row in regression if row["domain_kind"] == kind]
        for metric in (
            "evaluation_loss",
            "generalization_gap",
            "extrapolation_degradation",
        ):
            paired = paired_seed_values(measure_rows, metric)
            for model in model_ids:
                selected = [v for (name, _), v in paired.items() if name == model]
                average, deviation, count = stats(selected)
                datasets = {
                    row["dataset"]
                    for row in measure_rows
                    if row["model"] == model and finite(row.get(metric))
                }
                rows.append(
                    dict(
                        model=model,
                        domain_kind=kind,
                        metric=metric,
                        mean=average,
                        std=deviation,
                        contributing_seeds=count,
                        contributing_datasets=len(datasets),
                    )
                )
    return rows


def display_error(
    axis, x, average, deviation, color, *, orientation="vertical", label=None
):
    if average is None:
        return
    margin = deviation or 0
    log_scale = (
        axis.get_xscale() == "log"
        if orientation == "horizontal"
        else axis.get_yscale() == "log"
    )
    if log_scale and average <= 0:
        return
    lower_error = margin if not log_scale or average > margin else float("nan")
    options = dict(fmt="o", ms=3, capsize=2, color=color, linewidth=0.8, label=label)
    if orientation == "horizontal":
        axis.errorbar(average, x, xerr=[[lower_error], [margin]], **options)
    else:
        axis.errorbar(x, average, yerr=[[lower_error], [margin]], **options)


def legend(fig, models, colors):
    handles = [
        plt.Line2D(
            [],
            [],
            color=colors[name],
            marker="o",
            markersize=4,
            linewidth=1,
            label=label,
        )
        for name, label in models.items()
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=len(models) if len(models) <= 5 else 4,
        frameon=False,
        fontsize=8,
    )


def save_figure(fig, directory, number, slug):
    basename = f"figure_{number}_{slug}"
    for suffix in ("png", "svg"):
        atomic(directory / f"{basename}.{suffix}", lambda p: fig.savefig(p, dpi=300))
    plt.close(fig)


def figures(out, plan, reg, cls, cross, curves, seeds):
    models = plan["models"]
    colors = dict(zip(models, COLORS[: len(models)], strict=True))
    center = (len(models) - 1) / 2
    regression_datasets = sorted({row["dataset"] for row in reg})
    classification_datasets = list(dict.fromkeys(row["dataset"] for row in cls))
    lookup = {(row["model"], row["domain_kind"], row["metric"]): row for row in cross}
    directory = out / "figures"
    unmeasured = sum(row["status"] == "pending" for row in seeds)
    failed = sum(row["status"] not in {"pending", "ok"} for row in seeds)
    note = f"{unmeasured:,} pending runs · {failed:,} failed or infeasible runs. Blank positions have no plottable value."
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )

    fig, (ax, score) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    legend(fig, models, colors)
    epochs = defaultdict(list)
    for (model, _, epoch), (value, _) in curves.items():
        epochs[model, epoch].append(value)
    for i, (model, color) in enumerate(colors.items()):
        points = sorted(
            (epoch, *stats(values)[:2])
            for (name, epoch), values in epochs.items()
            if name == model
        )
        if points:
            ep, avg, sd = map(
                np.array,
                zip(
                    *((a, b, c if c is not None else np.nan) for a, b, c in points),
                    strict=True,
                ),
            )
            ax.plot(ep, avg, color=color)
            ax.fill_between(ep, avg - sd, avg + sd, color=color, alpha=0.12)
        for j, kind in enumerate(("train", "in_domain")):
            item = lookup[model, kind, "evaluation_loss"]
            display_error(
                score, j + (i - center) * 0.11, item["mean"], item["std"], color
            )
    ax.set(
        xlabel="Epoch",
        ylabel="Training relative loss",
        title="Mean training curves among seeds still training",
    )
    score.set(
        xticks=(0, 1),
        xticklabels=("Training", "In-domain test"),
        xlim=(-0.4, 1.4),
        ylabel="Relative loss",
        title=(
            "Final-epoch checkpoints"
            if plan.get("train_test")
            else "Best-validation checkpoints"
        )
        + " · mean ± seed SD",
    )
    score.set_xlabel(note)
    save_figure(fig, directory, 1, "training_and_test_loss")

    in_domain = {
        (row["model"], row["dataset"]): row
        for row in reg
        if row["evaluation_domain"] == "in_domain"
    }
    for number, metrics, slug in (
        (2, ("rmse",), "rmse"),
        (3, ("mae", "mse"), "mae_and_mse"),
    ):
        fig, axes = plt.subplots(
            1,
            len(metrics),
            figsize=(
                8 + 4 * (len(metrics) - 1),
                max(5, 0.24 * len(regression_datasets) + 2),
            ),
            sharey=True,
            squeeze=False,
            layout="constrained",
        )
        legend(fig, models, colors)
        for ax, metric in zip(axes[0], metrics, strict=True):
            ax.set_xscale("symlog", linthresh=1e-10)
            for y, dataset in enumerate(regression_datasets):
                for i, (model, color) in enumerate(colors.items()):
                    item = in_domain[model, dataset]
                    display_error(
                        ax,
                        y + (i - center) * 0.13,
                        item[f"{metric}_mean"],
                        item[f"{metric}_std"],
                        color,
                        orientation="horizontal",
                    )
            ax.set(
                yticks=range(len(regression_datasets)),
                yticklabels=regression_datasets,
                ylim=(len(regression_datasets) - 0.45, -0.55),
                xlabel=f"{metric.upper()} in original target units",
                title=f"In-domain {metric.upper()} · mean ± seed SD",
            )
            ax.grid(axis="y", alpha=0.12)
            ax.tick_params(axis="y", labelsize=7)
        fig.supxlabel(note, fontsize=8)
        save_figure(fig, directory, number, slug)

    for number, panels, slug in (
        (4, (("evaluation_loss", tuple(DOMAINS), "Relative loss"),), "extrapolation"),
        (
            5,
            (
                (
                    "generalization_gap",
                    tuple(DOMAINS),
                    "Evaluation minus training relative loss",
                ),
                (
                    "extrapolation_degradation",
                    tuple(DOMAINS)[1:],
                    "Extreme minus in-domain relative loss",
                ),
            ),
            "generalization",
        ),
    ):
        fig, axes = plt.subplots(
            len(panels),
            1,
            squeeze=False,
            figsize=(9, 4.5 * len(panels)),
            layout="constrained",
        )
        legend(fig, models, colors)
        for ax, (metric, kinds, label) in zip(axes[:, 0], panels, strict=True):
            ax.set_yscale("symlog", linthresh=1e-8)
            for j, kind in enumerate(kinds):
                for i, (model, color) in enumerate(colors.items()):
                    item = lookup[model, kind, metric]
                    display_error(
                        ax, j + (i - center) * 0.11, item["mean"], item["std"], color
                    )
            ax.set(
                xticks=range(len(kinds)),
                xticklabels=[DOMAINS[kind] for kind in kinds],
                ylabel=label,
                xlim=(-0.4, len(kinds) - 0.6),
            )
            ax.axhline(0, color=".6", linewidth=0.6)
        fig.supxlabel(note, fontsize=8)
        save_figure(fig, directory, number, slug)

    if not cls:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    legend(fig, models, colors)
    class_names = {
        "dry_bean": "Dry Bean",
        "mnist": "MNIST",
        "ag_news": "AG News",
        "speech_commands": "Speech Commands",
    }
    classifier = {(row["model"], row["dataset"]): row for row in cls}
    for ax, dataset in zip(axes.flat, classification_datasets, strict=True):
        for j, metric in enumerate(
            ("train_error_rate", "test_error_rate", "generalization_gap")
        ):
            for i, (model, color) in enumerate(colors.items()):
                item = classifier[model, dataset]
                display_error(
                    ax,
                    j + (i - center) * 0.11,
                    item[f"{metric}_mean"],
                    item[f"{metric}_std"],
                    color,
                )
        ax.set(
            title=class_names[dataset],
            xticks=(0, 1, 2),
            xticklabels=("Train", "Test", "Gap"),
            ylabel="Error rate (%) / gap (pp)",
            xlim=(-0.4, 2.4),
        )
        ax.axhline(0, color=".6", linewidth=0.6)
    fig.supxlabel(note, fontsize=8)
    save_figure(fig, directory, 6, "classification")


def summary(out, plan, seeds, cross, classification, failures):
    counts = Counter(row["status"] for row in seeds)
    status = "Interim report" if counts["pending"] else "Final report"
    lines = [
        f"# Phase 1 benchmark · {status}",
        "",
        f"The frozen plan calls for {plan['total_requested_runs']:,} seed runs, "
        f"of which {plan['total_feasible_training_runs']:,} meet the parameter budgets. "
        f"Recorded {counts['ok']:,} successful runs, {sum(counts.values()) - counts['ok'] - counts['pending']:,} "
        f"failed or infeasible runs, and {counts['pending']:,} pending runs.",
        "",
        "| Stage | Datasets | Feasible runs | Complete records |",
        "|---|---:|---:|---:|",
    ]
    for stage, planned in plan["counts"].items():
        done = sum(
            row["stage"] == int(stage) and row["status"] != "pending" for row in seeds
        )
        lines.append(
            f"| {stage} | {planned['datasets']} | {planned['feasible_training_runs']:,} | {done:,} |"
        )
    if families := plan.get("function_families"):
        lines += [
            "",
            "## Selected function families",
            "",
            "| Function family | Dataset |",
            "|---|---|",
        ]
        lines += [f"| {family} | {dataset} |" for dataset, family in families.items()]
    if plan.get("train_test"):
        lines += [
            "",
            "## Train/test split",
            "",
            "Each synthetic dataset uses 6,400 training samples and 1,600 in-domain test samples. "
            "The fixed ODE dataset uses 80% of its rows for training and 20% for testing. "
            "Training uses 500 epochs and the final checkpoint for evaluation.",
        ]
    if plan.get("scope", "").startswith("round-one"):
        lines += [
            "",
            "## Round 1 protocol",
            "",
            "The original eight KANbeFair tasks use 1,000 training, 200 validation and 500 in-domain test samples. "
            "Each seed trains for 100 epochs with batch size 128. Evaluation uses the lowest-validation-loss checkpoint. "
            "Extreme extrapolation is evaluated from that checkpoint for the Phase 2 baseline.",
        ]
    progressive = {
        config["model"]: config["growth"]
        for config in plan["model_configs"]
        if config.get("growth")
    }
    for name, growth in progressive.items():
        runs = [row for row in seeds if row["model"] == name and "final_order" in row]
        lines += [
            "",
            f"## {plan['models'][name]}",
            "",
            f"Training starts at order {growth['starting_order']}. After at least {growth['patience']} epochs at the "
            f"current order, the coefficient head gains {growth['delta']} order(s), up to order {growth['max_order']}, "
            f"when the epoch train loss is not lower than the train loss {growth['patience']} epochs earlier. "
            "New coefficients start at zero, so each growth step preserves the model function, and their Adam state "
            "starts at zero. Hidden layers never change. Widths are sized for the parameter budget at the maximum order. "
            "Evaluation uses the lowest-validation-loss checkpoint at the order it was trained with.",
            "",
            "| Dataset | Seed | Growth epochs | Final order | Checkpoint epoch | Checkpoint order |",
            "|---|---:|---|---:|---:|---:|",
        ]
        lines += [
            f"| {row['dataset']} | {row['seed']} | {', '.join(map(str, row['growth_epochs'])) or '—'} | "
            f"{row['final_order']} | {row['best_epoch']} | {row['best_order']} |"
            for row in sorted(runs, key=lambda row: (row["dataset"], row["seed"]))
        ]
    mlp = plan["models"].get("mlp")
    activation_note = (
        (
            f"The benchmark retains the frozen **{mlp}** baseline. "
            if plan["selection"].get("activation_selection") == "carried_forward"
            else f"The three development tasks selected **{mlp}**. "
        )
        if mlp
        else ""
    )
    lines += [
        "",
        "## Model selection",
        "",
        activation_note
        + "The frozen plan uses "
        + ", ".join(
            f"**{plan['models'][name]}**" for name in plan["selection"]["taylor"]
        )
        + "."
        + (
            f" **{plan['models']['activation_network']}** is an independent reproduction of the dense Activation Network "
            "of Jang et al. (2018), not an official implementation. It uses polynomial order 5, with coefficients generated "
            "per sample by an auxiliary activation network. Its implementation decisions are documented in the README."
            if "activation_network" in plan["models"]
            else ""
        ),
        "",
        "## Mathematical regression",
        "",
        "Each relative loss below weights evaluated directions within a dataset equally, "
        "then weights available datasets equally within each seed. The seed sample standard deviation uses the reported number of contributors. "
        "Models can have different contributing datasets or seeds while runs are incomplete or fail. "
        "The dataset-specific files retain absolute metrics and generalization gaps.",
        "",
        "| Model | Domain | Relative loss mean | Seed SD | Seeds | Datasets |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def fmt(number):
        return f"{number:.6g}" if finite(number) else "—"

    for row in cross:
        if row["metric"] == "evaluation_loss":
            lines.append(
                f"| {plan['models'][row['model']]} | {DOMAINS.get(row['domain_kind'], 'Training')} | "
                f"{fmt(row['mean'])} | {fmt(row['std'])} | {row['contributing_seeds']} | {row['contributing_datasets']} |"
            )
    if classification:
        lines += [
            "",
            "## Classification",
            "",
            "| Dataset | Model | Train error (%) | Test error (%) | Gap (pp) | Successful seeds |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in classification:
            lines.append(
                f"| {row['dataset']} | {plan['models'][row['model']]} | {fmt(row['train_error_rate_mean'])} | "
                f"{fmt(row['test_error_rate_mean'])} | {fmt(row['generalization_gap_mean'])} | {row['successful_runs']} |"
            )
    lines += [
        "",
        "## Records",
        "",
        f"The failure log contains {len(failures):,} run and domain entries. "
        "The domain manifest records the proposed coordinates, verified sample counts, and availability by seed. "
        "Numerically nonfinite values appear as `nan`, `inf`, or `-inf` in results. Aggregate tables list the number of finite values behind each statistic.",
        "",
        "Positive and negative comparisons should use the corresponding per-dataset rows and failure counts.",
        "",
    ]
    atomic(
        out / "SUMMARY.md", lambda p: p.write_text("\n".join(lines), encoding="utf-8")
    )


def report(out, plan):
    regression, classification, seeds, failures, curves = result_tables(out, plan)
    reg = summarize(
        regression, REGRESSION_METRICS, ("model", "dataset", "evaluation_domain")
    )
    cls = summarize(classification, CLASSIFICATION_METRICS, ("model", "dataset"))
    generalization = [row for row in regression if row["evaluation_domain"] != "train"]
    extrapolation = [
        row
        for row in regression
        if row["domain_kind"] in {"lower", "upper", "simultaneous"}
    ]
    generalization_agg = [row for row in reg if row["evaluation_domain"] != "train"]
    extrapolation_agg = [
        row
        for row in reg
        if domain_kind(row["evaluation_domain"]) in {"lower", "upper", "simultaneous"}
    ]
    cross = cross_summary(regression, plan["model_ids"])
    reg_columns = (
        "model",
        "dataset",
        "parameters",
        "seed",
        "evaluation_domain",
        *REGRESSION_METRICS,
    )
    cls_columns = ("model", "dataset", "parameters", "seed", *CLASSIFICATION_METRICS)
    for name, rows, columns in (
        ("regression_runs", regression, reg_columns),
        ("regression_aggregated", reg, ()),
        ("classification_runs", classification, cls_columns),
        ("classification_aggregated", cls, ()),
        ("generalization_runs", generalization, reg_columns),
        ("generalization_aggregated", generalization_agg, ()),
        ("extrapolation_runs", extrapolation, reg_columns),
        ("extrapolation_aggregated", extrapolation_agg, ()),
        (
            "failure_log",
            failures,
            ("model", "dataset", "parameters", "seed", "status", "error"),
        ),
        ("seed_results", seeds, ("model", "dataset", "parameters", "seed", "status")),
        ("relative_loss_across_tasks", cross, ()),
    ):
        if name.startswith("classification_") and not classification:
            continue
        write_pair(out, name, rows, columns)
    figures(out, plan, reg, cls, cross, curves, seeds)
    summary(out, plan, seeds, cross, cls, failures)
