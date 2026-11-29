"""Publish seed-wise results, paired inference, figures and a Markdown report."""

import json
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t, wilcoxon

from .data import SETS, read_frame, replace_atomic, write_json
from .models import BASELINES, DEGREES, FORMS, NEURAL, PHYSICAL, VARIANTS, model_label

MODELS = NEURAL + PHYSICAL
SET_LABEL = dict(domain="In-domain", vgs="VGS holdout", vds="VDS holdout", geometry="Unseen geometry")
COLORS = dict(relu="#49566a", tanh="#70869c", kan="#b27f14", dnn_gan="#687c2a",
              polynomial="#2366a5", additive="#bb4b36", multiplicative="#0c806d",
              psp="#734b89", square_law="#99654a")
STYLES = dict(zip(DEGREES, ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]))
PRIMARY = dict(rmse_a=("RMSE (µA)", 1e6), mae_a=("MAE (µA)", 1e6), mse_a2=("MSE (µA²)", 1e12))
METRIC_LABELS = PRIMARY | dict(loss=("Normalized MSE", 1), mape_pct=("MAPE (%)", 1),
                               generalization_gap=("In-domain gap", 1), held_out_geometry_gap=("Held-out geometry gap", 1),
                               geometry_extrapolation_gap=("Geometry extrapolation gap", 1),
                               extrapolation_gap=("Voltage extrapolation gap", 1))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#27374b", "text.color": "#243244", "axes.titleweight": "semibold",
                     "grid.color": "#e1e7ed", "figure.facecolor": "white", "savefig.facecolor": "white",
                     "svg.fonttype": "none", "axes.axisbelow": True})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records_file(out, name, rows):
    data = pd.DataFrame(rows)
    csv = out / f"{name}.csv"
    temp = out / f".{name}.csv"
    data.to_csv(temp, index=False)
    replace_atomic(temp, csv)
    # Convert Pandas/NumPy scalars and N/A to standard JSON values.
    write_json(out / f"{name}.json", json.loads(data.to_json(orient="records", double_precision=15)))
    return data


def summarize(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, mean=None, sd=None, median=None, minimum=None, maximum=None, iqr=None,
                    ci95_low=None, ci95_high=None)
    mean = x.mean()
    sd = x.std(ddof=1) if len(x) > 1 else None
    half = t.ppf(.975, len(x) - 1) * sd / np.sqrt(len(x)) if sd is not None else None
    return dict(n=len(x), mean=float(mean), sd=sd, median=np.median(x), minimum=x.min(), maximum=x.max(),
                iqr=np.subtract(*np.percentile(x, [75, 25])),
                ci95_low=mean-half if half is not None else None,
                ci95_high=mean+half if half is not None else None)


def load_runs(stage, config):
    runs, metrics, bins, geometries, histories = [], [], [], [], []
    paths = {}
    for experiment in config["sets"]:
        for seed in config["seeds"]:
            for model in config["models"]:
                path = stage / "runs" / experiment / f"{seed:02d}" / model
                base = dict(experiment=experiment, seed=seed, model=model,
                            model_name=model_label(model), model_type="neural" if model in NEURAL else "physical")
                file = path / "result.json"
                result = read_json(file) if file.exists() else {"status": "pending"}
                status = result["status"]
                run = base | {k: v for k, v in result.items() if k not in ("metrics", "distance", "geometry")}
                runs.append(run)
                hist_file = path / "history.csv"
                if hist_file.exists() and status in ("ok", "failed"):
                    histories.append(pd.read_csv(hist_file).assign(**base, run_status=status))
                if status != "ok":
                    continue
                data_path = path / "predictions.npz"
                paths[experiment, seed, model] = data_path
                metrics.extend(base | {"partition": p} | score for p, score in result["metrics"].items())
                bins.extend(base | score for score in result["distance"])
                geometries.extend(base | score for score in result["geometry"])
    scores = pd.DataFrame(metrics)
    if not scores.empty:
        for baseline in ("relu", "tanh"):
            keys = ["experiment", "seed", "partition"]
            ref = scores.loc[scores["model"] == baseline, keys + ["rmse_a"]].rename(
                columns={"rmse_a": f"{baseline}_rmse_a"})
            scores = scores.merge(ref, on=keys, how="left", validate="many_to_one")
            denominator = scores[f"{baseline}_rmse_a"].where(scores[f"{baseline}_rmse_a"] > 0)
            scores[f"rmse_improvement_vs_{baseline}_pct"] = 100 * (1 - scores["rmse_a"] / denominator)
    return (pd.DataFrame(runs), scores, pd.DataFrame(bins), pd.DataFrame(geometries),
            pd.concat(histories, ignore_index=True) if histories else pd.DataFrame(), paths)


def aggregate(runs, scores):
    rows = []
    for (experiment, model), frame in runs.groupby(["experiment", "model"], sort=False):
        n_ok = int((frame["status"] == "ok").sum())
        n_failed = int((frame["status"] == "failed").sum())
        n_unavailable = int((frame["status"] == "unavailable").sum())
        n_pending = int((frame["status"] == "pending").sum())
        common = dict(experiment=experiment, model=model, model_name=model_label(model), successful_runs=n_ok,
                      failed_runs=n_failed, pending_runs=n_pending, unavailable_runs=n_unavailable)
        done = frame[frame["status"] == "ok"]
        for metric in ("parameters", "hyper_parameters", "predictor_parameters", "fit_seconds",
                       "total_training_seconds", "inference_batch_seconds", "simulation_batch_seconds",
                       "epochs", "best_epoch", "generalization_gap", "held_out_geometry_gap",
                       "extrapolation_gap", "geometry_extrapolation_gap", "augmentation_seconds",
                       "generator_parameters", "discriminator_parameters"):
            values = done[metric] if metric in done else []
            rows.append(dict(common, partition="run", metric=metric, **summarize(values)))
        if scores.empty:
            continue
        local = scores[(scores["experiment"] == experiment) & (scores["model"] == model)]
        for partition, subset in local.groupby("partition"):
            for metric in ("loss", "mse_a2", "rmse_a", "mae_a", "mape_pct", "r2", "log_rmse_decades",
                           "threshold_a", "threshold_excluded_fraction", "threshold_excluded",
                           "sign_disagreements", "n", "rmse_improvement_vs_relu_pct", "rmse_improvement_vs_tanh_pct"):
                rows.append(dict(common, partition=partition, metric=metric, **summarize(subset.get(metric, []))))
    return pd.DataFrame(rows)


def paired(scores):
    if scores.empty:
        return pd.DataFrame()
    rows = []
    for (experiment, partition), subset in scores.groupby(["experiment", "partition"]):
        if partition not in ("test", "extra", "geometry_inside", "geometry_outside"):
            continue
        for reference in ("relu", "tanh"):
            anchors = subset[subset["model"] == reference].set_index("seed")
            for key, data in subset.groupby("model"):
                if key == reference:
                    continue
                seeds = data.set_index("seed").index.intersection(anchors.index)
                a = data.set_index("seed").loc[seeds, "rmse_a"].to_numpy()
                b = anchors.loc[seeds, "rmse_a"].to_numpy()
                delta = a-b
                finite = np.isfinite(delta)
                delta = delta[finite]
                ranks = rankdata(np.abs(delta[delta != 0]))
                signed = ranks * np.sign(delta[delta != 0])
                size = np.sum(signed) / np.sum(ranks) if len(ranks) else (0. if len(delta) else None)
                # Two-sided Wilcoxon tests are reported for at least two paired seeds.
                p = ((float(wilcoxon(delta, alternative="two-sided", zero_method="wilcox").pvalue)
                      if len(ranks) else 1.) if len(delta) >= 2 else None)
                rows.append(dict(experiment=experiment, partition=partition, metric="rmse_a",
                                 model=key, reference=reference, seeds=" ".join(map(str, seeds[finite])),
                                 wins=int((delta < 0).sum()), ties=int((delta == 0).sum()),
                                 losses=int((delta > 0).sum()), rank_biserial=size, p=p,
                                 **summarize(delta)))
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["p_holm"] = np.nan
    # A family is the models compared with one reference on one set/partition.
    for _, family in result.groupby(["experiment", "partition", "reference"]):
        ps = family["p"].dropna().sort_values()
        corrected = np.minimum(1., np.maximum.accumulate(ps.to_numpy() * np.arange(len(ps), 0, -1)))
        result.loc[ps.index, "p_holm"] = corrected
    return result


def color(key):
    return COLORS[key if key in COLORS else key.split("_")[0]]


def style(key):
    return STYLES[int(key.split("_")[-1])] if key not in LABEL_KEYS else "-"


LABEL_KEYS = set(BASELINES + PHYSICAL)


def compact(key):
    if key in LABEL_KEYS:
        return {"relu": "ReLU", "tanh": "Tanh", "square_law": "Square law", "psp": "PSP 103.6"}.get(key, model_label(key))
    variant, deg = key.split("_")
    return f"{FORMS[variant]} · {deg}"


def save(fig, output, name, figure_id, figures, title):
    for suffix in ("png", "svg"):
        dest = output / f"{name}.{suffix}"
        tmp = output / f".{name}.{suffix}"
        fig.savefig(tmp, dpi=300, bbox_inches="tight")
        replace_atomic(tmp, dest)
    plt.close(fig)
    figures.append(dict(figure=figure_id, title=title, png=f"figures/{name}.png", svg=f"figures/{name}.svg"))


def make_grid(rows, cols, size, title, **kwargs):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, layout="constrained", **kwargs)
    fig.suptitle(title, fontsize=13, fontweight="semibold")
    return fig, axes


def model_legend(ax, keys, columns=4):
    handles = [Line2D([], [], color=color(key), linestyle=style(key), label=compact(key), lw=1.6) for key in keys]
    ax.legend(handles=handles, loc="center", ncols=columns, frameon=False, fontsize=8)
    ax.axis("off")


def visuals_for_losses(histories, output, figures):
    if histories.empty:
        return
    for experiment in SETS:
        subset = histories[(histories["experiment"] == experiment) & (histories["run_status"] == "ok")]
        if subset.empty:
            continue
        for metric, figure_id in (("training_loss", 1), ("validation_loss", 2)):
            title = f"{SET_LABEL[experiment]} · {metric.replace('_', ' ').capitalize()}"
            fig, axes = make_grid(2, 3, (11, 6.2), title, sharex=True, sharey=True)
            for ax, degree in zip(axes.flat, DEGREES):
                for key in BASELINES + tuple(f"{v}_{degree}" for v in VARIANTS):
                    table = subset[subset["model"] == key].groupby("epoch")[metric].agg(["mean", "std"])
                    if table.empty:
                        continue
                    epochs = table.index.to_numpy()
                    mean, sd = table["mean"].to_numpy(), table["std"].fillna(0).to_numpy()
                    ax.plot(epochs, mean, color=color(key), marker="." if len(epochs) == 1 else None, lw=1.5)
                    ax.fill_between(epochs, np.maximum(mean-sd, np.finfo(float).tiny), mean+sd,
                                    color=color(key), alpha=.13, linewidth=0)
                ax.set(title=f"Degree {degree}", yscale="log", xlabel="Epoch", ylabel="Normalized MSE")
                ax.grid(True, which="major")
            model_legend(axes.flat[-1], BASELINES + tuple(f"{v}_2" for v in VARIANTS), columns=2)
            # Panels encode degree, so simplify the three Taylor legend labels.
            for text, variant in zip(axes.flat[-1].get_legend().texts[-3:], VARIANTS, strict=True):
                text.set_text(FORMS[variant])
            save(fig, output, f"{figure_id:02d}_{metric}_{experiment}", figure_id, figures, title)


def stats_index(agg):
    return {(r.experiment, r.model, r.partition, r.metric): r for r in agg.itertuples()}


def draw_degree(ax, lookup, experiment, partition, metric):
    units, scale = METRIC_LABELS[metric]
    for variant in VARIANTS:
        rows = [lookup.get((experiment, f"{variant}_{degree}", partition, metric)) for degree in DEGREES]
        means = np.array([r.mean if r and r.n else np.nan for r in rows]) * scale
        low = np.array([r.ci95_low if r and r.n > 1 else np.nan for r in rows]) * scale
        high = np.array([r.ci95_high if r and r.n > 1 else np.nan for r in rows]) * scale
        ax.plot(DEGREES, means, "o-", ms=4, color=COLORS[variant], label=FORMS[variant])
        ax.fill_between(DEGREES, low, high, color=COLORS[variant], alpha=.15, lw=0)
    for key in BASELINES:
        r = lookup.get((experiment, key, partition, metric))
        if r and r.n:
            ax.axhline(r.mean*scale, color=color(key), linestyle="--", linewidth=1., label=compact(key))
            if r.n > 1:
                ax.axhspan(r.ci95_low*scale, r.ci95_high*scale, color=color(key), alpha=.07, lw=0)
    ax.set(xticks=DEGREES, xlabel="Polynomial degree", ylabel=units)
    ax.grid(True)


def visuals_for_degree(lookup, output, figures):
    for metric in PRIMARY:
        title = f"Prediction {metric.split('_')[0].upper()} by polynomial degree"
        fig, axes = make_grid(2, 2, (10, 7.2), title)
        for ax, experiment in zip(axes.flat, SETS):
            draw_degree(ax, lookup, experiment, "test", metric)
            ax.set_title(SET_LABEL[experiment])
        axes.flat[0].legend(ncols=2, fontsize=7, frameon=False)
        save(fig, output, f"03_degree_{metric}", 3, figures, title)
    for experiment in ("vgs", "vds"):
        title = f"{SET_LABEL[experiment]} · Extrapolation error by polynomial degree"
        fig, axes = make_grid(1, 3, (12, 4.2), title)
        for ax, metric in zip(axes.flat, PRIMARY):
            draw_degree(ax, lookup, experiment, "extra", metric)
        axes.flat[0].legend(ncols=2, fontsize=7, frameon=False)
        save(fig, output, f"04_degree_{experiment}", 4, figures, title)


def draw_model_bars(ax, values, label, model_keys=MODELS, zero=False):
    for i, key in enumerate(model_keys):
        point = values.get(key)
        if point is None or not point.n:
            continue
        mean, sd = point.mean, point.sd
        ax.barh(i, mean, xerr=sd if np.isfinite(sd) else None, color=color(key),
                alpha=.9, height=.63, error_kw={"linewidth": .65, "capsize": 1.4})
    ax.set(yticks=np.arange(len(model_keys)), yticklabels=[compact(key) for key in model_keys],
           xlabel=label, ylim=(len(model_keys)-.5, -.5))
    ax.tick_params(axis="y", labelsize=7, length=0)
    ax.grid(True, axis="x")
    if zero:
        ax.axvline(0, color="#28384a", lw=.65)


def scaled(r, factor):
    if r is None or not r.n:
        return None
    return SimpleNamespace(n=r.n, mean=r.mean*factor, sd=r.sd*factor if r.n > 1 else np.nan)


def all_bars(ax, lookup, experiment, partition, metric, label, scale=1., zero=False, model_keys=MODELS):
    values = {k: scaled(lookup.get((experiment, k, partition, metric)), scale) for k in model_keys}
    draw_model_bars(ax, values, label, model_keys, zero)


def visuals_for_gaps(lookup, output, figures):
    for experiment in SETS:
        gap = "held_out_geometry_gap" if experiment == "geometry" else "generalization_gap"
        panes = [("train", "loss", "Training normalized MSE"), ("test", "loss", "Test normalized MSE"),
                 ("run", gap, METRIC_LABELS[gap][0])]
        if experiment in ("vgs", "vds"):
            panes.append(("run", "extrapolation_gap", "Voltage extrapolation gap"))
        elif experiment == "geometry":
            panes.append(("run", "geometry_extrapolation_gap", "Geometry extrapolation gap"))
        title = f"{SET_LABEL[experiment]} · Normalized loss and generalization"
        fig, axes = make_grid(1, len(panes), (4*len(panes), 6.4), title, sharey=True)
        for ax, (partition, metric, label) in zip(axes.flat, panes, strict=True):
            all_bars(ax, lookup, experiment, partition, metric, label, zero="gap" in metric)
        save(fig, output, f"05_gaps_{experiment}", 5, figures, title)


def visuals_for_distance(bins, output, figures):
    if bins.empty:
        return
    for experiment in ("vgs", "vds"):
        subset = bins[bins["experiment"] == experiment]
        if subset.empty:
            continue
        nonempty = subset[subset["n"] > 0]
        occupied = set(nonempty["bin"])
        counts = subset[subset["bin"].isin(occupied)].drop_duplicates(["seed", "bin"]).groupby("bin").agg(
            n=("n", "mean"), low=("low", "first"), high=("high", "first"))
        centers = ((counts["low"] + counts["high"].fillna(counts["low"]+.2))/2).to_numpy()
        title = f"{SET_LABEL[experiment]} · Error beyond training"
        fig, axes = make_grid(2, 3, (11, 6.6), title, sharex=True)
        for ax, degree in zip(axes.flat, DEGREES):
            keys = BASELINES + PHYSICAL + tuple(f"{v}_{degree}" for v in VARIANTS)
            for key in keys:
                local = nonempty[nonempty["model"] == key].groupby("bin")["rmse_a"].agg(["mean", "std"]).reindex(counts.index)
                mean, sd = local["mean"].to_numpy()*1e6, local["std"].fillna(0).to_numpy()*1e6
                ax.plot(centers, mean, ".-", color=color(key), lw=1., label=compact(key))
                ax.fill_between(centers, np.maximum(mean-sd, 0), mean+sd, color=color(key), alpha=.10, lw=0)
            ax.set(title=f"Degree {degree}", ylabel="RMSE (µA)")
            ax.grid(True)
        axes.flat[0].legend(ncols=3, fontsize=6.5, frameon=False)
        ax = axes.flat[-1]
        ax.bar(centers, counts["n"], width=(counts["high"].fillna(counts["low"]+.2)-counts["low"])*.75, color="#a0afbd")
        for mid, n in zip(centers, counts["n"]):
            ax.text(mid, n, f"{n:,.0f}", ha="center", va="bottom", fontsize=7)
        ax.set(ylabel="Mean rows per seed", title="Sample counts for shared bins")
        for ax in axes.flat:
            ax.set_xlabel(f"({experiment.upper()} − training maximum) / training span")
        save(fig, output, f"06_distance_{experiment}", 6, figures, title)


def read_predictions(path, subset=None):
    with np.load(path) as stored:
        data = stored["predicted_id_a"]
        return data if subset is None else data[subset]


def characteristics(root, frame, paths, output, figures):
    sizes = frame[["w_m", "l_m"]].drop_duplicates()
    eligible = sizes[(sizes["l_m"] >= .45e-6) & (sizes["w_m"] >= .30e-6)]
    geom = eligible.assign(ratio=eligible["w_m"]/eligible["l_m"]).sort_values(["ratio", "w_m", "l_m"]).iloc[len(eligible)//2]
    device = frame[(frame["w_m"] == geom.w_m) & (frame["l_m"] == geom.l_m) & (frame["vbs_v"] == 0)]
    keys = BASELINES + PHYSICAL + tuple(f"{v}_10" for v in VARIANTS)
    spec = [("vds", "vgs_v", "dc_idvd", "Output characteristics", 7),
            ("vgs", "vds_v", "dc_idvg", "Transfer characteristics", 8)]
    csv_rows = []
    for experiment, fixed, setup, title, figure_id in spec:
        if not any(e == experiment for e, _, _ in paths):
            continue
        infos = [read_json(root / "splits" / f"{experiment}_{s:02d}.json")
                 for s in sorted({s for e, s, _ in paths if e == experiment})]
        boundary = min(info["boundary_v"] for info in infos)
        axis = experiment + "_v"
        rows = device[device["setup"] == setup]
        levels = np.sort(rows[fixed].unique())
        if len(levels) > 3:
            levels = levels[np.round(np.linspace(1, len(levels)-1, 3)).astype(int)]
        if not len(levels):
            continue
        rows = rows[rows[fixed].isin(levels)]
        title = f"{title} · W = {geom.w_m*1e6:g} µm, L = {geom.l_m*1e6:g} µm, VBS = 0 V"
        values = {}
        for key in keys:
            selected = [read_predictions(path, rows["row_id"].to_numpy()) for (e, _, k), path in paths.items()
                        if e == experiment and k == key]
            if selected:
                values[key] = np.mean(selected, axis=0)
                csv_rows.extend(dict(experiment=experiment, row_id=int(row_id), model=key, contributing_seeds=len(selected),
                                     predicted_id_a=pred) for row_id, pred in zip(rows["row_id"], values[key]))
        for log in ([False, True] if figure_id == 8 else [False]):
            fig, axes = make_grid(2, len(levels), (4.2*len(levels), 4.8), title, sharey="row",
                                  gridspec_kw={"height_ratios": [5, 1]})
            for col, (ax, level) in enumerate(zip(axes[0], levels)):
                mask = rows[fixed].to_numpy() == level
                inverse = np.argsort(rows.loc[mask, axis].to_numpy())
                volt = rows.loc[mask, axis].to_numpy()[inverse]
                current = rows.loc[mask, "id_a"].to_numpy()[inverse]
                displayed = lambda a: np.where(a > 0, a, np.nan) if log else a*1e6
                ax.plot(volt, displayed(current), "o", color="#171f27", ms=2.9, label="Measured", zorder=6)
                for key, prediction in values.items():
                    ax.plot(volt, displayed(prediction[mask][inverse]), color=color(key), lw=1.2, linestyle=style(key), label=compact(key))
                if volt.max() > boundary:
                    ax.axvspan(boundary, volt.max(), color="#bfacdb", alpha=.18, label="Beyond training maximum")
                    ax.axvline(boundary, color="#746984", ls=":", lw=.9)
                ax.set(title=f"{fixed[:-2].upper()} = {level:g} V", xlabel=f"{experiment.upper()} (V)",
                       ylabel=("Positive ID (A, log scale)" if log else "ID (µA)"), yscale=("log" if log else "linear"))
                ax.grid(True)
            handles, labels = axes[0, -1].get_legend_handles_labels()
            for ax in axes[1]:
                ax.axis("off")
            fig.legend(handles, labels, ncols=5, loc="outside lower center", frameon=False, fontsize=8)
            save(fig, output, f"{figure_id:02d}_{experiment}_{'log' if log else 'linear'}", figure_id, figures, title)
    return csv_rows


def visuals_for_predictions(root, frame, paths, lookup, output, figures):
    for experiment in SETS:
        partitions = ("test", "extra") if experiment in ("vgs", "vds") else ("test",)
        for partition in partitions:
            if not any(e == experiment for e, _, _ in paths):
                continue
            title = f"{SET_LABEL[experiment]} · Measured versus predicted ({partition})"
            fig, axes = make_grid(5, 5, (13, 11.9), title, sharex=True, sharey=True)
            stored_indices = {}
            for seed in sorted({s for e, s, _ in paths if e == experiment}):
                with np.load(root / "splits" / f"{experiment}_{seed:02d}.npz") as split:
                    ids = split[partition]
                stored_indices[seed] = np.random.default_rng(seed).choice(ids, size=min(192, len(ids)), replace=False)
            all_data = {}
            for key in MODELS:
                selected = [(stored_indices[s], path) for (e, s, k), path in paths.items() if e == experiment and k == key]
                if selected:
                    y = np.concatenate([frame["id_a"].to_numpy()[ids] for ids, _ in selected]) * 1e6
                    pred = np.concatenate([read_predictions(path, ids) for ids, path in selected]) * 1e6
                    all_data[key] = (y, pred)
            # A fixed data-wide measured scale and symmetric log axes display
            # signed errors across current decades and retain large excursions.
            limit = max([1., float(frame["id_a"].max()*1e6)] +
                        [float(np.abs(pred).max()) for _, pred in all_data.values()])
            for ax, key in zip(axes.flat, MODELS):
                if key not in all_data:
                    ax.set_title(f"{compact(key)} · N/A", fontsize=8)
                    continue
                y, pred = all_data[key]
                ax.scatter(y, pred, c=color(key), s=3, alpha=.24, linewidths=0, rasterized=True)
                ax.plot([-limit, limit], [-limit, limit], "-", color="#9b9b9b", lw=.7)
                metrics = [lookup.get((experiment, key, partition, var)) for var in ("rmse_a", "mae_a", "r2")]
                ax.set_title(compact(key), fontsize=8)
                if all(r is not None and r.n for r in metrics):
                    ax.text(.03, .97, f"RMSE {metrics[0].mean*1e6:.2g} µA\nMAE {metrics[1].mean*1e6:.2g} µA\nR² {metrics[2].mean:.3g}",
                            transform=ax.transAxes, va="top", fontsize=6.8,
                            bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=1.6))
                for setter in [ax.set_xscale, ax.set_yscale]:
                    setter("symlog", linthresh=1.)
                ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
                ax.grid(True)
            for ax in list(axes.flat)[len(MODELS):]:
                ax.axis("off")
            fig.supxlabel("Measured ID (µA)")
            fig.supylabel("Predicted ID (µA)")
            save(fig, output, f"09_prediction_{experiment}_{partition}", 9, figures, title)


def visuals_for_distributions(scores, output, figures):
    if scores.empty:
        return
    for experiment in SETS:
        panes = [("test", item) for item in PRIMARY]
        if experiment in ("vgs", "vds"):
            panes.append(("extra", "rmse_a"))
        if experiment == "geometry":
            panes.append(("geometry_outside", "rmse_a"))
        title = f"{SET_LABEL[experiment]} · Seed performance distributions"
        fig, axes = make_grid(1, len(panes), (4.2*len(panes), 6.5), title, sharey=True)
        for ax, (partition, metric) in zip(axes.flat, panes, strict=True):
            label, scale = PRIMARY[metric]
            local = scores[(scores["experiment"] == experiment) & (scores["partition"] == partition)]
            for index, key in enumerate(MODELS):
                data = local.loc[local["model"] == key, metric].dropna().to_numpy() * scale if metric in local else []
                if len(data):
                    ax.boxplot([data], positions=[index], orientation="horizontal", widths=.55, patch_artist=True,
                               boxprops=dict(facecolor=color(key), edgecolor=color(key), alpha=.55),
                               medianprops=dict(color="#2b3b4d"), flierprops=dict(marker=".", markersize=2.))
                    ax.scatter(data, np.full(len(data), index), s=8, c=color(key), alpha=.4, linewidths=0, zorder=3)
            ax.set(yticks=np.arange(len(MODELS)), yticklabels=[compact(key) for key in MODELS],
                   ylim=(len(MODELS)-.5, -.5), xlabel=f"{partition.replace('_', ' ').capitalize()} {label}")
            ax.tick_params(axis="y", labelsize=7, length=0)
            ax.grid(True, axis="x")
        save(fig, output, f"10_seed_distributions_{experiment}", 10, figures, title)


def visuals_for_geometry(geometries, output, figures):
    if geometries.empty:
        return
    for group in ("geometry_inside", "geometry_outside"):
        subset = geometries[geometries["domain"] == group]
        # Domain classes may be absent in some seeds. Keep that visible in the figure.
        title = f"Held-out geometry · {'Inside' if group.endswith('inside') else 'Outside'} the training convex hull"
        groups = (BASELINES, PHYSICAL, *(tuple(f"{v}_{d}" for v in VARIANTS) for d in DEGREES))
        titles = ("Neural baselines", "Physics baselines", *(f"Degree {d}" for d in DEGREES))
        fig, axes = make_grid(2, len(groups), (21, 7.4), title, sharex="row", sharey="row")
        for row, axis in enumerate(("w_m", "l_m")):
            for col, (ax, models) in enumerate(zip(axes[row], groups)):
                for key in models:
                    pool = subset[subset["model"] == key]
                    for dimension, points in pool.groupby(axis):
                        vals = points["rmse_a"].to_numpy() * 1e6
                        ax.scatter(np.full(len(vals), dimension*1e6), vals, color=color(key), s=9, alpha=.30)
                    center = pool.groupby(axis)["rmse_a"].median()
                    ax.plot(center.index*1e6, center.to_numpy()*1e6, "o-", ms=3., color=color(key), label=compact(key))
                if not subset.empty:
                    ax.legend(fontsize=7, frameon=False)
                else:
                    ax.text(.5, .5, "No held-out groups in this class", transform=ax.transAxes, ha="center")
                ax.set(xscale="log", xlabel=f"{'Width' if row == 0 else 'Length'} (µm)", ylabel="Geometry RMSE (µA)",
                       title=titles[col])
                ax.grid(True)
        save(fig, output, f"11_{group}", 11, figures, title)


def visuals_for_benchmark(lookup, output, figures):
    for experiment in SETS:
        title = f"{SET_LABEL[experiment]} · Model benchmark"
        fig, axes = make_grid(2, 4, (17, 11.6), title, sharey=True)
        gap = "held_out_geometry_gap" if experiment == "geometry" else "generalization_gap"
        panes = [("train", "loss", "Training normalized MSE", 1),
                 ("test", "loss", "Test normalized MSE", 1),
                 *(("test", key, label, scale) for key, (label, scale) in PRIMARY.items()),
                 ("test", "mape_pct", "Thresholded test MAPE (%)", 1),
                 ("run", gap, METRIC_LABELS[gap][0], 1)]
        if experiment in ("vgs", "vds"):
            panes.append(("extra", "rmse_a", "Extrapolation RMSE (µA)", 1e6))
        if experiment == "geometry":
            panes.append(("geometry_outside", "rmse_a", "Outside-hull RMSE (µA)", 1e6))
        for ax, (partition, metric, label, factor) in zip(axes.flat, panes):
            all_bars(ax, lookup, experiment, partition, metric, label, factor, zero="gap" in metric)
        if len(panes) == 7:
            axes.flat[-1].axis("off")
        save(fig, output, f"12_benchmark_{experiment}", 12, figures, title)


def visuals_for_efficiency(lookup, output, figures):
    for experiment in SETS:
        title = f"{SET_LABEL[experiment]} · Computational efficiency"
        fig, axes = make_grid(1, 4, (16, 6.4), title, sharey=True)
        panes = [("parameters", "Trainable parameters", 1.), ("total_training_seconds", "Training wall time (s)", 1.),
                 ("inference_batch_seconds", "Inference (ms per 256 rows)", 1e3), ("epochs", "Epochs executed", 1.)]
        for ax, (metric, label, factor) in zip(axes.flat, panes, strict=True):
            all_bars(ax, lookup, experiment, "run", metric, label, factor)
        save(fig, output, f"13_efficiency_{experiment}", 13, figures, title)
    title = "Accuracy and forward-pass cost"
    fig, axes = make_grid(2, 2, (10.5, 7.5), title)
    for ax, experiment in zip(axes.flat, SETS, strict=True):
        for key in MODELS:
            elapsed = lookup.get((experiment, key, "run", "inference_batch_seconds"))
            score = lookup.get((experiment, key, "test", "rmse_a"))
            if not elapsed or not elapsed.n or not score or not score.n:
                continue
            xx, yy = elapsed.mean*1e3, score.mean*1e6
            ax.scatter(xx, yy, color=color(key), s=18, zorder=3)
            ax.annotate(compact(key) if key in LABEL_KEYS else key.split("_")[-1], (xx, yy),
                        xytext=(2, 2), textcoords="offset points", fontsize=6.5, color=color(key))
        ax.set(title=SET_LABEL[experiment], xlabel="Inference (ms per 256 rows)", ylabel="Test RMSE (µA)", xscale="log")
        ax.grid(True)
    save(fig, output, "13_accuracy_efficiency", 13, figures, title)


def visuals_for_heatmaps(lookup, output, figures):
    endpoints = (("domain", "test", "In-domain"), ("vgs", "extra", "VGS extrapolation"),
                 ("vds", "extra", "VDS extrapolation"), ("geometry", "test", "Held-out geometry"))
    matrix = {}
    for experiment, partition, title in endpoints:
        values = [[lookup.get((experiment, f"{variant}_{d}", partition, "rmse_a")) for d in DEGREES] for variant in VARIANTS]
        matrix[title] = np.array([[v.mean*1e6 if v and v.n else np.nan for v in row] for row in values])
    all_values = np.concatenate([v.ravel() for v in matrix.values()])
    vmax = max(float(np.nanmax(all_values)), 1e-9) if np.isfinite(all_values).any() else 1.
    for experiment, _, title in endpoints:
        fig, axes = make_grid(1, 1, (6.8, 3.25), f"{title} · Mean RMSE")
        ax = axes[0, 0]
        data = matrix[title]
        cmap = matplotlib.colormaps["viridis"].copy()
        cmap.set_bad("#eceff1")
        blocks = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
        for (row, col), value in np.ndenumerate(data):
            ax.text(col, row, f"{value:.3g}" if np.isfinite(value) else "N/A", ha="center", va="center",
                    fontsize=9, color="white" if value < vmax*.55 else "#202020")
        ax.set(xticks=range(len(DEGREES)), xticklabels=DEGREES, yticks=range(len(VARIANTS)),
               yticklabels=[FORMS[v] for v in VARIANTS], xlabel="Polynomial degree")
        fig.colorbar(blocks, ax=ax, label="RMSE (µA)")
        save(fig, output, f"14_heatmap_{experiment}", 14, figures, title)


def distribution_figure(frame, output, figures):
    title = "IHP SG13G2 NMOS-HV · Measured drain-current distribution"
    fig, axes = make_grid(1, 2, (9, 3.7), title)
    current = frame["id_a"].to_numpy()
    nonzero = current[current != 0]
    edges = np.geomspace(np.abs(nonzero).min(), np.abs(nonzero).max()*1.0001, 61)
    ax = axes[0, 0]
    ax.hist(nonzero[nonzero > 0], edges, histtype="stepfilled", alpha=.55, color=COLORS["polynomial"], label="Positive ID")
    ax.hist(np.abs(nonzero[nonzero < 0]), edges, histtype="step", lw=1.6, color=COLORS["additive"], label="Negative ID magnitude")
    ax.set(xscale="log", xlabel="Current magnitude (A)", ylabel="Measurements")
    ax.legend(frameon=False)
    ax = axes[0, 1]
    ax.hist(current*1e6, 75, color=COLORS["polynomial"], alpha=.8)
    ax.set(yscale="log", xlabel="Signed drain current (µA)", ylabel="Measurements")
    ax.text(.98, .96, f"Zero current: {int((current == 0).sum()):,}", transform=ax.transAxes, ha="right", va="top")
    for ax in axes.flat:
        ax.grid(True)
    save(fig, output, "s01_current_distribution", "S1", figures, title)


def corrections(scores):
    if scores.empty:
        return pd.DataFrame()
    results = []
    ends = [("domain", "test"), ("vgs", "extra"), ("vds", "extra"), ("geometry", "test")]
    for experiment, partition in ends:
        local = scores[(scores["experiment"] == experiment) & (scores["partition"] == partition)]
        for degree in DEGREES:
            base = local[local["model"] == f"polynomial_{degree}"].set_index("seed")["rmse_a"]
            for variant in VARIANTS[1:]:
                alternative = local[local["model"] == f"{variant}_{degree}"].set_index("seed")["rmse_a"]
                delta = (alternative-base).dropna()
                results.append(dict(experiment=experiment, partition=partition, degree=degree, variant=variant,
                                    wins=int((delta < 0).sum()), losses=int((delta > 0).sum()), **summarize(delta)))
    return pd.DataFrame(results)


def fmt(r, factor=1.):
    if r is None or not r.n or not np.isfinite(r.mean):
        return "N/A"
    return f"{r.mean*factor:.4g} ± {r.sd*factor:.3g}" if r.n > 1 else f"{r.mean*factor:.4g}"


def degree_tables(scores):
    tasks = (
        ("domain", "test", "In-domain test"),
        ("vgs", "test", "VGS in-domain test"),
        ("vds", "test", "VDS in-domain test"),
        ("geometry", "test", "Unseen geometry"),
        ("vgs", "extra", "VGS extrapolation"),
        ("vds", "extra", "VDS extrapolation"),
        ("geometry", "geometry_outside", "Outside training geometry hull"),
    )
    overview, sweep = [], []
    if "rmse_a" not in scores:
        return overview, sweep
    for experiment, partition, task in tasks:
        local = scores[(scores["experiment"] == experiment) & (scores["partition"] == partition)]
        paired = local.pivot(index="seed", columns="model", values="rmse_a").reindex(columns=MODELS).dropna()
        if paired.empty:
            continue
        means = paired.mean() * 1e6
        options = {degree: means[[f"{variant}_{degree}" for variant in VARIANTS]].idxmin() for degree in DEGREES}
        degree = min(DEGREES, key=lambda d: means[options[d]])
        taylor = options[degree]
        other = means[list(BASELINES + PHYSICAL)].idxmin()
        context = dict(task=task, experiment=experiment, partition=partition,
                       matched_seeds=len(paired), seeds=" ".join(map(str, paired.index)))
        overview.append(dict(
            context, taylor=taylor, degree=degree, taylor_rmse_ua=float(means[taylor]),
            other=other, other_rmse_ua=float(means[other]),
            taylor_advantage_ua=float(means[other] - means[taylor]),
            taylor_advantage_pct=float(100*(1 - means[taylor]/means[other])) if means[other] > 0 else None,
        ))
        for d, key in options.items():
            sweep.append(dict(context, degree=d, model=key, rmse_ua=float(means[key])))
    return overview, sweep


def degree_markdown(overview, sweep):
    lines = [
        "## Matched TaylorHyperNN comparisons",
        "",
        "Each row averages RMSE over seeds with a result for every model in that test. Each Taylor degree uses its lowest-RMSE "
        "variant for that test. Positive Taylor advantages favor TaylorHyperNN.",
        "",
        "| Test | Seeds | Best TaylorHyperNN | RMSE (µA) | Best other model | RMSE (µA) | Taylor advantage (µA) | Taylor advantage (%) |",
        "|---|---:|---|---:|---|---:|---:|---:|",
    ]
    for row in overview:
        pct = row["taylor_advantage_pct"]
        relative = f"{pct:+.1f}%" if pct is not None else "N/A"
        lines.append(f"| {row['task']} | {row['matched_seeds']} | {model_label(row['taylor'])} | {row['taylor_rmse_ua']:.2f} | "
                     f"{model_label(row['other'])} | {row['other_rmse_ua']:.2f} | {row['taylor_advantage_ua']:+.2f} | {relative} |")
    lines += [
        "",
        "### Best variant at each TaylorHyperNN degree",
        "",
        "Cells show mean RMSE in µA. Bold marks the lowest TaylorHyperNN RMSE in each test.",
        "",
        "| Test | " + " | ".join(f"Degree {d}" for d in DEGREES) + " |",
        "|---|" + "---:|" * len(DEGREES),
    ]
    for row in overview:
        values = [f"{item['rmse_ua']:.2f}" if item["degree"] != row["degree"] else f"**{item['rmse_ua']:.2f}**"
                  for item in sweep if item["task"] == row["task"]]
        lines.append(f"| {row['task']} | " + " | ".join(values) + " |")
    lines.append("")
    return lines


def make_report(root, stage, config, runs, lookup, comparisons, correction_summary, figures, overview, sweep, residuals):
    metadata = read_json(root / "processed" / "metadata.json")
    physical = root / "physical"
    psp_meta = read_json(physical / "psp.json") if (physical / "psp.json").exists() else None
    neural = runs[runs["model_type"] == "neural"]
    counts = neural["status"].value_counts()
    full = config["stage"] == "full"
    complete = full and int(counts.get("pending", 0)) == 0
    lines = [
        "# IHP SG13G2 NMOS-HV modeling benchmark",
        "",
        f"**{'Complete 25-seed analysis' if complete else 'Full benchmark in progress' if full else 'One-epoch implementation smoke test'}**",
        "",
        f"The neural run matrix has {len(neural):,} entries. {int(counts.get('ok', 0)):,} succeeded, "
        f"{int(counts.get('failed', 0)):,} failed and {int(counts.get('pending', 0)):,} are pending. "
        f"Physical evaluations have {(runs[runs.model_type == 'physical'].status == 'ok').sum():,} successful entries.",
        "",
        "## Measurements",
        "",
        f"The pinned IHP revision is {metadata['commit']}. The five DC sweep types supply **{metadata['points']:,} measurements** "
        f"and **{metadata['geometries']} distinct W/L geometries** across {metadata['files']} source files. "
        f"The parser found {metadata['invalid_points']} invalid records and "
        f"{metadata['exact_within_sweep_duplicates']} exact duplicates within a sweep. "
        f"The {metadata['repeated_operating_groups']} shared operating-point groups include independent sweep observations, "
        "which remain grouped during splitting. [IHP measurement source](https://github.com/IHP-GmbH/IHP-Open-PDK/tree/e73adb4045731ddec21634146d536380057f6a26/ihp-sg13g2/libs.doc/meas/MOS)",
        "",
        "The MDM files label the sweep family 300 K and specify 27 °C in the temperature field. "
        "The NMOS-HV devices use one finger and one parallel device. VGS, VDS and VBS are the gate, drain and bulk voltages "
        "relative to source. ID is positive into the drain in forward conduction. The low-current signed readings were retained. "
        "Dimensions and junction areas/perimeters come from the per-file device metadata. "
        "[IHP verification project](https://gitlab.com/dmt-development/ihp_sg13g2_compact_models)",
        "",
        "| Variable | Minimum | Maximum |",
        "|---|---:|---:|",
    ]
    for key, (lo, hi) in metadata["ranges"].items():
        unit = metadata["units"][key]
        lines.append(f"| {key} | {lo:.7g} {unit} | {hi:.7g} {unit} |")
    lines.extend([
        "",
        f"The median drain current was {metadata['current_quantiles_a']['0.5']:.4g} A. "
        f"There were {metadata['negative_currents']:,} negative and {metadata['zero_currents']:,} zero readings. "
        "See the current distribution and the row and geometry counts in the processed metadata.",
        "",
        "Bafarassat, Yazici and Tokgöz report 78,972 records across 27 geometries and an 80/20 split, with "
        "11.16% DNN MAPE and 9.84% DNN + GAN MAPE. The different record counts and evaluation protocols limit those "
        "numbers to literature context. [2025 IEEE paper](https://ieeexplore.ieee.org/abstract/document/11092163)",
        "",
        "## Protocol",
        "",
        "- Every trial uses the same seed-specific partition as the other models. The in-domain and voltage "
        "experiments shuffle unique operating-point groups, with rounded 70/15/15 group counts. The voltage experiments reserve "
        "the top ceil(0.2 × levels) distinct voltages before splitting and verify that all reserved voltages exceed the training maximum.",
        "- The geometry experiment partitions entire W/L groups and classifies test devices with a convex hull fitted to training "
        "W/L coordinates. The held-out geometry gap compares all held-out devices to training. The geometry extrapolation gap "
        "compares the outside-hull subset to the inside-hull subset when both are present.",
        "- Training minima and ranges define the affine maps to [−1, 1] for features and target. "
        "Extrapolation inputs retain values outside these bounds. The epoch-selected checkpoint minimizes validation normalized MSE. "
        "The final training losses use measured training rows, including for DNN + GAN.",
        "- MSE, RMSE and MAE are computed in physical units after inversion. Both MAPE and log RMSE use a common "
        "split-specific threshold equal to the first percentile of nonzero absolute training ID. They exclude measured currents below "
        "that threshold. Log RMSE uses log10 magnitude and floors prediction magnitudes at the threshold. "
        "Metrics include the threshold, exclusion fraction and sign disagreements.",
        f"- Float64, AdamW, batch size 256, LR 0.001 and weight decay 0.00001. This stage caps training at "
        f"{config['protocol']['max_epochs']} epochs. The full protocol uses 50-epoch early stopping, 15-epoch scheduler patience, "
        "0.5 LR factor, 0.000001 minimum LR and gradient norm clipping at 1. Epoch curves show active successful runs at each epoch, "
        "with ±1 sample SD when available. The accompanying CSV includes per-epoch contributor counts.",
        "- TaylorHyperNN uses the existing Horner polynomial and exponential corrections. Degree d has d + 1 polynomial slots "
        "for each of five inputs and one output. Additive adds a·exp(bx) and multiplicative scales by exp(λx), with generated "
        "coefficients and unrestricted exponential arguments. The predictor uses 1,995 trainable parameters and the hypernetwork width "
        "search targets the repository's 500-parameter allocation. Hypernetwork widths vary by degree and correction. Predictor initializations "
        "match across all Taylor variants, and corresponding hypernetwork draws are shared where shapes overlap. The multiplicative "
        "slope was active in smoke gradient checks, so each multiplicative run uses its own checkpoint.",
        "- KAN uses official pykan 0.2.8, numeric cubic splines on a fixed three-interval grid and no symbolic branch. The KAN "
        "and classical predictors use the same optimizer and validation protocol. [pykan](https://github.com/KindXiaoming/pykan)",
        f"- DNN + GAN uses a separate three-hidden-layer ReLU predictor sized to the parameter budget. Its conditional GAN trains only on measured training rows for "
        f"{config['gan']['epochs']} epochs in this stage, then adds one generated ID for a seeded 50% subset of training bias/geometry inputs. "
        "The GAN uses a BCE adversarial loss with a paired L1 generator term. The generator and discriminator are training-only "
        "components and are counted and timed separately from the inference predictor. Evaluation targets are all measured. "
        "The DNN + GAN epoch training curve includes the generated labels. Comparisons with the classical ReLU include "
        "the effects of predictor depth and augmentation.",
        "- Square law uses cutoff, the linear and saturation regions, body-effect threshold and channel-length modulation. "
        "Five bounded coefficients are fit by least squares using measured training rows only. The physical baselines are exempt "
        "from parameter matching.",
        "- Neural inference is timed with float64 inputs in identical 256-row batches, after 12 warm-up passes, using 32 "
        "synchronized repetitions. CPU timing forwards use the same reserved logical CPU. The square-law NumPy forward is "
        "timed separately from fitting. The ngspice wall time includes process startup, netlist parsing, solve and output.",
        "",
    ])
    if psp_meta:
        inside = psp_meta["within_card_documented_w_l_vds_limits"]
        lines.extend([
            f"Official PSP 103.6 uses cornerMOShv.lib with mos_tt, 27 °C, and the measured W/L, bias, junction geometry and finger count. "
            f"ngspice returned {psp_meta['unique_operating_points']:,} unique operating-point currents for {psp_meta['points']:,} "
            f"measurements. The card's published W/L/VDS bounds cover {inside:,} measurement "
            f"rows, or {100*inside/metadata['points']:.1f}%. The same card was evaluated across the full measured domain. "
            "[IHP card](https://github.com/IHP-GmbH/IHP-Open-PDK/blob/e73adb4045731ddec21634146d536380057f6a26/ihp-sg13g2/libs.tech/ngspice/models/cornerMOShv.lib) "
            "[IHP model compilation](https://ihp-open-pdk-docs.readthedocs.io/en/latest/install/installation.html)",
            "",
            f"PSP 256-point end-to-end simulation batches took {psp_meta['simulation_batch_seconds']*1e3:.3g} ms on average. "
            "See the seven-point current verification and simulator logs in the physical artifacts.",
            "",
        ])
    else:
        lines += ["PSP execution is pending or unavailable. The physical artifact folder contains the simulator status.", ""]
    lines.extend([
        "## Benchmark tables",
        "",
        "Entries are mean ± sample SD across successful runs. A single available run is shown without a dispersion estimate. "
        "N/A denotes an unavailable or inapplicable metric. MSE and normalized loss use distinct units. "
        "Held-out geometry RMSE is the geometry test result. The geometry extrapolation column uses only outside-hull devices.",
        "",
    ])
    parameters = read_json(stage / "parameters.json")
    counts_by_model = {row["model"]: str(row["parameters"]) for row in parameters}
    for experiment in SETS:
        lines.extend([f"### {SET_LABEL[experiment]}", "",
                      "| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key in MODELS:
            def get(partition, metric):
                return lookup.get((experiment, key, partition, metric))
            degree = key.split("_")[-1] if key not in LABEL_KEYS else "N/A"
            pretty = model_label(key).split(" (d=")[0]
            gap = "held_out_geometry_gap" if experiment == "geometry" else "generalization_gap"
            values = [fmt(get("train", "loss")), fmt(get("test", "loss")),
                      *(fmt(get("test", metric)) for metric in PRIMARY),
                      fmt(get("run", gap)), fmt(get("geometry_outside" if experiment == "geometry" else "extra", "rmse_a")),
                      fmt(get("run", "inference_batch_seconds"), 1000)]
            count = get("run", "parameters")
            status = f"{count.successful_runs} / {count.failed_runs} / {count.pending_runs} / {count.unavailable_runs}"
            lines.append("| " + " | ".join([pretty, degree, counts_by_model.get(key, "N/A"), *values, status]) + " |")
        lines.append("")
    lines.extend([
        "## Statistical interpretation",
        "",
        "The aggregate CSV and JSON include mean, sample SD, median, minimum, maximum, IQR and a two-sided t interval "
        "for the mean across available seeds. These intervals describe repeated split and training variability. "
        "Paired, two-sided Wilcoxon signed-rank tests compare seed-matched RMSE with ReLU and with Tanh. "
        "Holm adjustment is applied within each reference × experimental set × test partition family. "
        "The effect is signed rank-biserial correlation and the difference is model minus reference, so negative values favor the model. "
        "The paired tables retain the seed list and count for each comparison. Successful-run summaries may differ in coverage when a model fails.",
        "",
    ])
    if full and overview:
        lines.extend(degree_markdown(overview, sweep))
    if len(residuals):
        lines.extend([
            "## Current prediction error percentages",
            "",
            "Each signed percentage is 100 × (predicted current − measured current) / |measured current|. "
            "Negative values indicate underprediction. The percentages use matched prediction rows and exclude measured "
            "magnitudes below the split's training-only current threshold and all zero-current rows.",
            "",
            "| Test | Seeds | Best Taylor by median absolute % | Median absolute % | Best other model | Median absolute % |",
            "|---|---:|---|---:|---|---:|",
        ])
        pooled = residuals[residuals["current_band"] == "all"].dropna(subset=["median_abs_relative_pct"])
        for row in overview:
            part = pooled[(pooled["experiment"] == row["experiment"]) & (pooled["partition"] == row["partition"])]
            other_mask = part["model"].isin(BASELINES + PHYSICAL)
            taylor, other = (c.sort_values("median_abs_relative_pct").head(1)
                            for c in (part[~other_mask], part[other_mask]))
            if not taylor.empty and not other.empty:
                taylor, other = taylor.iloc[0], other.iloc[0]
                lines.append(f"| {row['task']} | {row['matched_seeds']} | {model_label(taylor.model)} | "
                             f"{taylor.median_abs_relative_pct:.3g}% | {model_label(other.model)} | {other.median_abs_relative_pct:.3g}% |")
        lines.extend([
            "",
            "The percentage CSV shows median absolute percentage, MAPE, the 95th percentile of absolute percentage, "
            "signed percentage intervals and threshold exclusions for every matched model and measured-current band.",
            "",
        ])
    lines += ["## Research questions", ""]
    if complete:
        lines.extend(research_results(lookup, comparisons, correction_summary, len(config["seeds"])))
    else:
        lines.extend(["The six research questions remain open while the full seed matrix is pending. The tables "
                      "in an incomplete stage describe completed trials and checkpoint behavior.", ""])
    if figures:
        lines += ["## Figures", ""]
    for number in [*range(1, 15), "S1"]:
        entries = [f for f in figures if f["figure"] == number]
        if entries:
            lines.extend([f"### Figure {number}", ""])
            for i, figure in enumerate(entries):
                if i == 0:
                    lines += [f"![{figure['title']}]({figure['png']})", ""]
                lines.append(f"- [{figure['title']}]({figure['png']}) · [SVG]({figure['svg']})")
            lines.append("")
    lines.extend([
        "## Artifacts",
        "",
        "- [Protocol and environment](config.json) · [Parameter counts](parameters.csv) · [Run outcomes](runs.csv)",
        "- [Per-partition metrics](metrics.csv) · [Full summary statistics](aggregated.csv) · "
        "[Paired tests](paired_wilcoxon.csv) · [Correction contrasts](correction_contrasts.csv)",
        "- [Per-epoch training histories](histories.csv) · "
        "[Extrapolation distance bins](distance_metrics.csv) · [Held-out geometry metrics](geometry_metrics.csv)",
        "- [Data metadata](../processed/metadata.json) · [Geometry counts](../processed/geometries.csv) · "
        "[Raw file manifest](../raw/manifest.json) · [PSP verification](../physical/verification.csv)",
    ])
    if (stage / "epoch_summary.csv").exists():
        lines.append("- [Per-epoch active seed counts](epoch_summary.csv)")
    if full and overview:
        lines.append("- [Matched TaylorHyperNN comparisons](matched_taylor_comparisons.csv) · [Matched polynomial degree sweep](matched_degree_sweep.csv)")
    if len(residuals):
        lines.append("- [Current error percentages by model and measured-current band](current_error_percentages.csv)")
    if figures:
        lines.append("- [Measured characteristic curve predictions](characteristics.csv)")
    if (stage / "infrastructure_interruptions.json").exists():
        lines.append("- [Infrastructure interruptions](infrastructure_interruptions.csv)")
    lines.append("")
    destination = stage / "REPORT.md"
    temp = destination.with_suffix(".tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    replace_atomic(temp, destination)


def research_results(lookup, comparisons, correction_summary, n_seeds):
    lines = []
    endpoints = (("domain", "test", "in-domain"), ("vgs", "extra", "VGS extrapolation"),
                 ("vds", "extra", "VDS extrapolation"), ("geometry", "test", "held-out geometry"))
    for experiment, partition, task in endpoints:
        def score(key):
            r = lookup.get((experiment, key, partition, "rmse_a"))
            return r.mean if r and r.n == n_seeds else np.inf
        taylors = [key for key in NEURAL if key not in BASELINES]
        ranked = sorted(taylors, key=score)
        best = ranked[0]
        if not np.isfinite(score(best)):
            lines += [f"- **{task.capitalize()}** has no Taylor configuration with {n_seeds} successful trials."]
            continue
        ranking = [(model_label(k), score(k)*1e6) for k in [best, *BASELINES, *PHYSICAL] if np.isfinite(score(k))]
        comparisons_str = ", ".join(f"{name} {error:.4g} µA" for name, error in ranking)
        lines.append(f"- **{task.capitalize()}** mean RMSE across all seeds was {comparisons_str}. "
                     f"The listed Taylor model is the descriptive sweep minimum.")
        paired_rows = comparisons[(comparisons["experiment"] == experiment) & (comparisons["partition"] == partition)
                                  & (comparisons["model"] == best)]
        for row in paired_rows.itertuples():
            if row.n == n_seeds and np.isfinite(row.p_holm):
                lines[-1] += (f" The paired difference versus {compact(row.reference)} was {row.mean*1e6:.4g} µA "
                              f"(Holm-adjusted p = {row.p_holm:.3g}, rank-biserial r = {row.rank_biserial:.3g}).")
        physics_and_neural = [key for key in (*BASELINES, *PHYSICAL) if np.isfinite(score(key))]
        lower = [compact(key) for key in physics_and_neural if score(best) < score(key)]
        higher = [compact(key) for key in physics_and_neural if score(best) > score(key)]
        if lower:
            lines[-1] += " Its average error was lower than " + ", ".join(lower) + "."
        if higher:
            lines[-1] += " Its average error was higher than " + ", ".join(higher) + "."
        degree_rows = [[score(f"{variant}_{d}") for d in DEGREES] for variant in VARIANTS]
        degree_text = [f"{FORMS[v]} reached {np.min(row)*1e6:.4g} µA at degree {DEGREES[int(np.argmin(row))]}"
                       for v, row in zip(VARIANTS, degree_rows, strict=True) if np.isfinite(row).any()]
        if degree_text:
            lines[-1] += " " + ", ".join(degree_text) + "."
        if experiment in ("vgs", "vds") and not correction_summary.empty:
            subset = correction_summary[(correction_summary["experiment"] == experiment) & (correction_summary["n"] == n_seeds)]
            for variant, group in subset.groupby("variant"):
                favorable = group[group["mean"] < 0]["degree"].tolist()
                lines[-1] += f" {FORMS[variant]} lowered paired mean RMSE at degrees {', '.join(map(str, favorable)) if favorable else 'none'}."
    lines.append("")
    lines.append("### Accuracy and computational cost")
    lines.append("")
    for experiment, partition, task in endpoints:
        candidates = [(r.mean, key)
                      for key in NEURAL if key not in BASELINES
                      and (r := lookup.get((experiment, key, partition, "rmse_a"))) and r.n == n_seeds]
        comparison = lookup.get((experiment, "relu", "run", "inference_batch_seconds"))
        if candidates and comparison and comparison.n == n_seeds:
            key = min(candidates)[1]
            best = lookup.get((experiment, key, "run", "inference_batch_seconds"))
            ratio = best.mean / comparison.mean
            training = lookup.get((experiment, key, "run", "total_training_seconds"))
            relu = lookup.get((experiment, "relu", "run", "total_training_seconds"))
            lines.append(f"- **{task.capitalize()}** {model_label(key)} averaged {best.mean*1e3:.4g} ms "
                         f"per batch, or {ratio:.3g}× ReLU inference time. It trained for {training.mean:.4g} s "
                         f"on average, or {training.mean/relu.mean:.3g}× ReLU training time.")
    lines.append("")
    return lines


def generate(root, stage_name, render=False):
    stage = root / stage_name
    config = read_json(stage / "config.json")
    output = stage / "figures"
    if render:
        output.mkdir(exist_ok=True)
    runs, scores, bins, geometries, histories, paths = load_runs(stage, config)
    records_file(stage, "runs", runs)
    records_file(stage, "metrics", scores)
    records_file(stage, "histories", histories)
    records_file(stage, "distance_metrics", bins)
    records_file(stage, "geometry_metrics", geometries)
    records_file(stage, "failed_runs", runs[runs["status"].isin(["failed", "unavailable"])])
    interruptions = []
    for path in (stage / "runs").glob("*/*/*/infrastructure_failure_*.json"):
        interruptions.append(read_json(path) | {"log": str(path.with_suffix(".log").relative_to(stage))})
    records_file(stage, "infrastructure_interruptions", interruptions)
    if not histories.empty:
        epoch_summary = histories[histories["run_status"] == "ok"].groupby(["experiment", "model", "epoch"])[
            ["training_loss", "validation_loss"]].agg(["count", "mean", "std"])
        epoch_summary.columns = ["_".join(col) for col in epoch_summary.columns]
        records_file(stage, "epoch_summary", epoch_summary.reset_index())
    agg = records_file(stage, "aggregated", aggregate(runs, scores))
    comparisons = records_file(stage, "paired_wilcoxon", paired(scores))
    correction_summary = records_file(stage, "correction_contrasts", corrections(scores))
    overview, sweep = degree_tables(scores) if stage_name == "full" else ([], [])
    residuals = pd.DataFrame()
    if overview:
        from .analysis.current_errors import PERCENT_COLUMNS, summarize_current_errors

        records_file(stage, "matched_taylor_comparisons", overview)
        records_file(stage, "matched_degree_sweep", sweep)
        residuals = records_file(stage, "current_residual_metrics", summarize_current_errors(root, scores, paths, MODELS))
        if len(residuals):
            records_file(stage, "current_error_percentages", residuals[list(PERCENT_COLUMNS)])
    lookup, figures = stats_index(agg), []
    if not render:
        make_report(root, stage, config, runs, lookup, comparisons, correction_summary, figures, overview, sweep, residuals)
        print(f"Benchmark tables saved to {stage}", flush=True)
        return
    frame = read_frame(root)
    distribution_figure(frame, output, figures)
    visuals_for_losses(histories, output, figures)
    visuals_for_degree(lookup, output, figures)
    visuals_for_gaps(lookup, output, figures)
    visuals_for_distance(bins, output, figures)
    records_file(stage, "characteristics", characteristics(root, frame, paths, output, figures))
    visuals_for_predictions(root, frame, paths, lookup, output, figures)
    visuals_for_distributions(scores, output, figures)
    visuals_for_geometry(geometries, output, figures)
    visuals_for_benchmark(lookup, output, figures)
    visuals_for_efficiency(lookup, output, figures)
    visuals_for_heatmaps(lookup, output, figures)
    records_file(stage, "figure_manifest", figures)
    make_report(root, stage, config, runs, lookup, comparisons, correction_summary, figures, overview, sweep, residuals)
    print(f"Report and {len(figures)} figure pairs saved to {stage}", flush=True)
