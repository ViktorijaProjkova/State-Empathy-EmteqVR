"""Descriptive matched metrics, feature frequencies and fixed diagnostics for F0–F2."""

from collections import Counter
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from ..plotting import INK, MODEL_COMPARISON_COLORS, PRIMARY, REFERENCE_LINE, VALENCE_CLASS_COLORS, new_figure, save_figure
from .balancing_reporting import CLASS_ORDER, METRICS, _confusion_figure
from .io import artifact_paths, read_json, write_csv
from .models import model_family

STRATEGIES = {"F0": "All sensors", "F1": "Redundancy filtering", "F2": "Filtering + mutual information"}
COLOURS = {"F0": MODEL_COMPARISON_COLORS["E01"], "F1": PRIMARY, "F2": VALENCE_CLASS_COLORS[1]}
PAIR_KEYS = ["model", "sensor_features"]
REPORT_METRICS = (*METRICS, "low_precision", "high_precision")


def _tables(run, results):
    if len(results) != len(run.experiments) or {row["configuration_id"] for row in results} != {
        item.identifier for item in run.experiments
    }:
        raise ValueError("The full feature selection matrix is required.")
    metrics, classes, outer, frequencies = [], [], [], []
    lookup = {row["configuration_id"]: row for row in results}
    for item in (item for item in run.experiments if item.strategy == "F1"):
        experiment = item.experiment
        name = experiment.identifier
        sensor = experiment.representation.removesuffix("-V")
        all_names = run.feature_names[sensor]
        label = model_family("binary", experiment.model).label
        reference = run.references[name]
        for strategy in STRATEGIES:
            identifier = name if strategy == "F0" else f"{name}_{strategy}"
            record = reference if strategy == "F0" else lookup[identifier]
            values = record["metrics"]
            identity = {"experiment": run.arm, "configuration_id": identifier, "model": experiment.model,
                        "model_label": label, "sensor_features": sensor, "feature_strategy": strategy}
            class_metrics = values["per_class"]
            if strategy == "F0":
                feature_counts = Counter({feature: len(run.data.folds) for feature in all_names})
                totals = [len(all_names)]
            else:
                saved = read_json(artifact_paths(run.output, identifier)["training_metadata"])["folds"]
                feature_counts = Counter(feature for row in saved for feature in row["selected_sensor_features"])
                totals = [row["retained_sensor_count"] for row in saved]
                outer.extend({
                    **identity, **{key: row[key] for key in ("outer_fold", "retained_sensor_count",
                                                            "selected_sensor_count_candidate", "valence_retained")},
                    "selected_sensor_features": " | ".join(row["selected_sensor_features"]),
                } for row in saved)
            metrics.append({
                **identity, "reference_id": name, "observations": record.get("observations", len(run.data.frame)),
                "participants": record.get("participants", run.data.frame["participant_id"].nunique()),
                "median_retained_sensors": float(np.median(totals)), "min_retained_sensors": min(totals),
                "max_retained_sensors": max(totals), "valence_inputs": int(run.arm == "E02"),
                **{key: values[key] for key in ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc")},
                **{f"{key.lower()}_{metric}": class_metrics[key][metric] for key in CLASS_ORDER
                   for metric in ("recall", "precision")},
            })
            classes.extend({**identity, "class": key, **details} for key, details in class_metrics.items())
            frequencies.extend({
                **identity, "sensor_feature": feature, "selected_outer_folds": feature_counts[feature],
                "total_outer_folds": len(run.data.folds),
            } for feature in all_names)
    return pd.DataFrame(metrics), pd.DataFrame(classes), pd.DataFrame(outer), pd.DataFrame(frequencies)


def _change_table(table):
    rows = []
    for comparison, before, after in (("F1 minus F0", "F0", "F1"), ("F2 minus F0", "F0", "F2"),
                                       ("F2 minus F1", "F1", "F2")):
        first = table.loc[table["feature_strategy"].eq(before)].set_index(PAIR_KEYS)
        second = table.loc[table["feature_strategy"].eq(after)].set_index(PAIR_KEYS)
        pd.testing.assert_index_equal(first.index, second.index)
        result = (100 * (second[list(REPORT_METRICS)] - first[list(REPORT_METRICS)])).reset_index()
        result["comparison"] = comparison
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def _summary(changes, grouping):
    records = []
    for label, frame in changes.groupby(grouping, sort=False):
        for metric in REPORT_METRICS:
            values = frame[metric]
            records.append({
                grouping: label, "metric": metric, "comparisons": len(values),
                "improved": int(values.gt(1e-10).sum()), "tied": int(values.abs().le(1e-10).sum()),
                "degraded": int(values.lt(-1e-10).sum()), "median_change_pp": float(values.median()),
                "minimum_change_pp": float(values.min()), "maximum_change_pp": float(values.max()),
            })
    return pd.DataFrame(records)


def _paired_arms(e01, e02):
    indices = [*PAIR_KEYS, "feature_strategy"]
    fields = [*REPORT_METRICS, "median_retained_sensors"]
    e01 = e01.set_index(indices).sort_index()
    e02 = e02.set_index(indices).sort_index()
    pd.testing.assert_index_equal(e01.index, e02.index)
    differences = 100 * (e02[list(REPORT_METRICS)] - e01[list(REPORT_METRICS)])
    unfiltered = differences.xs("F0", level="feature_strategy")
    delta = differences.subtract(unfiltered.reindex(differences.index.droplevel("feature_strategy"))
                                 .set_axis(differences.index))
    details = e01[fields].add_suffix("_e01").join(e02[fields].add_suffix("_e02"))
    details = details.join(differences.add_suffix("_e02_minus_e01_pp")).join(delta.add_suffix("_change_in_valence_gain_pp"))
    return details.reset_index(), _summary(differences.reset_index(), "feature_strategy"), _summary(
        delta.reset_index(), "feature_strategy")


def _point_comparison(table, arm, metric, label):
    figure, axis = new_figure(f"{arm} · {label} by sensor feature strategy", kind="horizontal")
    pivot = table.pivot(index=["model_label", "sensor_features"], columns="feature_strategy", values=metric)
    y = np.arange(len(pivot))
    axis.hlines(y, pivot.min(axis=1) * 100, pivot.max(axis=1) * 100, color="#D1D5DB", linewidth=.7)
    for position, (strategy, name) in enumerate(STRATEGIES.items()):
        axis.scatter(100 * pivot[strategy], y + (position - 1) * .16, s=34, color=COLOURS[strategy],
                     marker=("o", "s", "D")[position], label=f"{strategy} · {name}", zorder=3)
    axis.axvline(50, **REFERENCE_LINE, label="50% reference")
    axis.set_yticks(y, [f"{model} · {sensor}" for model, sensor in pivot.index])
    axis.set(xlabel=f"{label} (%)", xlim=(40, 65), ylim=(len(y) - .5, -.5))
    axis.grid(axis="x")
    figure.set_figheight(5.6)
    figure.legend(loc="outside lower center", ncols=2)
    return figure


def _figures(run, table):
    for pos, (label, metric) in enumerate((("Balanced accuracy", "balanced_accuracy"), ("ROC AUC", "roc_auc")), 1):
        yield f"figure_{pos:02d}_{metric}_by_strategy", None, _point_comparison(table, run.arm, metric, label)
    representative = table.loc[table["model"].eq("logistic") & table["sensor_features"].eq("FS01")].set_index("feature_strategy")
    curves = []
    for pos, strategy in enumerate(STRATEGIES, 3):
        record = representative.loc[strategy]
        directory = run.data.output if strategy == "F0" else run.output
        path = artifact_paths(directory, record["configuration_id"])["predictions"]
        pred = pd.read_csv(path, float_precision="round_trip")
        counts = pd.crosstab(pred["target_label"], pred["prediction_label"]).reindex(
            index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0,
        ).rename_axis(index="actual_class", columns="predicted_class").stack().rename("count").reset_index()
        counts["percent"] = 100 * counts["count"] / counts.groupby("actual_class")["count"].transform("sum")
        yield (f"figure_{pos:02d}_{strategy.lower()}_confusion_fs01_logistic", counts,
               _confusion_figure(counts, f"{run.arm} · FS01 logistic · {strategy}"))
        fpr, tpr, _ = roc_curve(pred["encoded_target"].eq(0), pred["probability_class_0"])
        curves.append(pd.DataFrame({"feature_strategy": strategy, "false_positive_rate": fpr,
                                    "true_positive_rate": tpr, "roc_auc": record["roc_auc"]}))
    figure, axis = new_figure(f"{run.arm} · FS01 logistic ROC", kind="scatter")
    axis.plot([0, 1], [0, 1], **REFERENCE_LINE)
    for (strategy, name), frame in zip(STRATEGIES.items(), curves):
        area = frame["roc_auc"].iat[0]
        axis.plot(frame["false_positive_rate"], frame["true_positive_rate"],
                  color=COLOURS[strategy], label=f"{strategy} ({area:.3f})",
                  linestyle={"F0": "-", "F1": "--", "F2": ":"}[strategy], linewidth=1.8)
    axis.set(xlabel="False-positive rate for Low", ylabel="True-positive rate for Low",
             xlim=(-.02, 1.02), ylim=(-.02, 1.02), aspect="equal")
    axis.legend(loc="lower right")
    yield "figure_06_fs01_logistic_roc", pd.concat(curves, ignore_index=True), figure


def save_feature_selection_report(root: Path, run, results):
    """Persist fold lists and paired score tables and return the fixed notebook figures."""
    output = run.output.parents[2]
    phase = "feature_selection"
    directory = output / "tables" / phase
    table, classes, retained, frequencies = _tables(run, results)
    changes = _change_table(table)
    summary = _summary(changes, "comparison")
    for name, values in (
        ("feature_selection_performance", table), ("feature_selection_per_class", classes),
        ("selected_sensors_by_outer_fold", retained), ("sensor_selection_frequencies", frequencies),
        ("feature_strategy_paired_changes_pp", changes), ("feature_strategy_summary", summary),
    ):
        write_csv(directory / f"{name}.csv", values)
    matched_summary = gain_summary = None
    if run.arm == "E02":
        e01 = pd.read_csv(root / "outputs/07_baseline_models/tables" / phase / "feature_selection_performance.csv",
                          float_precision="round_trip")
        matched, matched_summary, gain_summary = _paired_arms(e01, table)
        write_csv(directory / "matched_e01_e02_feature_selection.csv", matched)
        write_csv(directory / "matched_e01_e02_feature_selection_summary.csv", matched_summary)
        write_csv(directory / "matched_valence_gain_change_summary.csv", gain_summary)
    figures = []
    for stem, data, figure in _figures(run, table):
        if data is not None:
            write_csv(directory / f"{stem}.csv", data)
        save_figure(figure, output / "figures" / phase, stem)
        plt.close(figure)
        figures.append(figure)
    return table, summary, matched_summary, gain_summary, figures
