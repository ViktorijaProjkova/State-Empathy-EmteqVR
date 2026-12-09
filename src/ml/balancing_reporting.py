"""Shared tables and figures for the matched T02-A class balancing phase."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from ..plotting import (
    BALANCING_COLORS, EMPATHY_CLASS_COLORS, INDIVIDUAL, REFERENCE_LINE, new_figure,
)
from .io import artifact_paths, write_csv

STRATEGY_LABELS = {"none": "None", "class_weight": "Class weighting",
                   "random_oversampling": "Random oversampling"}
METRICS = ("balanced_accuracy", "accuracy", "macro_f1", "low_recall", "high_recall", "roc_auc")
CLASS_ORDER = ("Low", "High")


def binary_tables(run, results: list[dict], arm: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build evaluated model and per-class tables with the verified archived references."""
    if arm == run.config["experiment"]:
        initial, balanced = run.initial_results, {row["configuration_id"]: row for row in results}
    else:
        initial, balanced = run.baseline_results, run.matched_results
    rows, classes = [], []
    matched_configs = {item.identifier for item in run.experiments}
    if arm == run.config["experiment"] and set(balanced) != matched_configs:
        raise ValueError(f"The full {arm} matrix must be verified before reporting.")
    representatives = {(item.model, item.representation.removesuffix("-V")) for item in run.experiments}
    for model, sensor in sorted(representatives):
        representation = f"{sensor}-V" if arm == "E02" else sensor
        initial_id = f"T02-A_{representation}_{model}"
        dummy_id = f"T02-A_{sensor}_dummy"
        dummy_metrics = (run.baseline_results if arm == "E02" else initial)[dummy_id]["metrics"]
        reference = initial[initial_id]
        original = reference["metrics"]
        for strategy in STRATEGY_LABELS:
            result = reference if strategy == "none" else balanced[f"{initial_id}_{strategy}"]
            metrics = result["metrics"]
            labels = metrics["per_class"]
            row = {
                "experiment": arm, "configuration_id": result["configuration_id"],
                "configuration_fingerprint": result["configuration_fingerprint"],
                "unbalanced_configuration_id": initial_id, "dummy_configuration_id": dummy_id,
                "model": model, "model_label": result["model_label"],
                "sensor_features": sensor, "inputs": representation, "balancing": strategy,
                "observations": result["observations"], "participants": result["participants"],
                "folds_with_fit_warnings": result["folds_with_fit_warnings"],
                **{key: metrics[key] for key in ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc")},
                "low_recall": labels["Low"]["recall"], "high_recall": labels["High"]["recall"],
                "dummy_balanced_accuracy": dummy_metrics["balanced_accuracy"],
            }
            comparators = {"unbalanced": (original, row), "dummy": (dummy_metrics, row)}
            for label, (before, after) in comparators.items():
                for key in METRICS:
                    if key in ("low_recall", "high_recall"):
                        value = before["per_class"][key.split("_")[0].capitalize()]["recall"]
                    else:
                        value = before.get(key)
                    row[f"{key}_vs_{label}_pp"] = (
                        100 * (after[key] - value) if after[key] is not None and value is not None else None
                    )
            rows.append(row)
            classes.extend({
                "experiment": arm, "configuration_id": row["configuration_id"], "model": model,
                "sensor_features": sensor, "balancing": strategy, "class": name, **values,
            } for name, values in labels.items())
    return pd.DataFrame(rows), pd.DataFrame(classes)


def paired_architectures(e01: pd.DataFrame, e02: pd.DataFrame) -> pd.DataFrame:
    """Pair held-out model metrics by balancing strategy, model and sensor representation."""
    columns = ["model", "model_label", "sensor_features", "balancing"]
    paired = e01[[*columns, "configuration_id", *METRICS]].merge(
        e02[[*columns, "configuration_id", *METRICS]], on=columns, suffixes=("_e01", "_e02"), validate="one_to_one",
    )
    if len(paired) != len(e01) or len(paired) != len(e02):
        raise ValueError("A strategy is missing a matched E01 or E02 configuration.")
    for metric in METRICS:
        paired[f"{metric}_change_pp"] = 100 * (paired[f"{metric}_e02"] - paired[f"{metric}_e01"])
    return paired


def summarise_changes(table: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Describe paired changes without treating configurations as independent samples."""
    rows = []
    for strategy, group in table.groupby("balancing", sort=False):
        for metric in METRICS:
            values = group[f"{metric}_{suffix}"].dropna()
            rows.append({
                "balancing": strategy, "metric": metric, "comparisons": len(values),
                "improved": int(values.gt(1e-10).sum()), "tied": int(values.abs().le(1e-10).sum()),
                "degraded": int(values.lt(-1e-10).sum()), "median_change_pp": values.median(),
                "min_change_pp": values.min(), "max_change_pp": values.max(),
            })
    return pd.DataFrame(rows)


def _performance_figure(table: pd.DataFrame, arm: str):
    figure, axis = new_figure(f"{arm} · Midpoint classification by balancing strategy", kind="horizontal")
    plot = table.pivot(index=["model_label", "sensor_features"], columns="balancing", values="balanced_accuracy")
    y = np.arange(len(plot))
    for index, (strategy, label) in enumerate(STRATEGY_LABELS.items()):
        axis.scatter(100 * plot[strategy], y + (index - 1) * 0.20, color=BALANCING_COLORS[strategy], label=label,
                     marker=("o", "s", "D")[index], s=29)
    axis.hlines(y + 0.46, 0, 100, color=INDIVIDUAL, linewidth=0.35, alpha=0.4)
    axis.axvline(100 * table["dummy_balanced_accuracy"].iat[0], **REFERENCE_LINE, label="Dummy")
    axis.set_yticks(y, [f"{model} · {sensor}" for model, sensor in plot.index])
    axis.set(xlabel="Balanced accuracy (%)", xlim=(45, 57), ylim=(len(y) - 0.5, -0.5))
    axis.grid(axis="x")
    figure.set_figheight(5.5)
    figure.legend(loc="outside lower center", ncols=4)
    return figure


def _confusion_figure(counts: pd.DataFrame, title: str):
    figure, axis = new_figure(title, kind="correlation")
    values = counts.pivot(index="actual_class", columns="predicted_class", values="percent").loc[
        list(CLASS_ORDER), list(CLASS_ORDER)]
    cells = axis.pcolormesh(values, cmap="Blues", vmin=0, vmax=100)
    figure.colorbar(cells, ax=axis, label="Share of actual class (%)", shrink=0.85)
    for row in counts.itertuples(index=False):
        x, y = CLASS_ORDER.index(row.predicted_class), CLASS_ORDER.index(row.actual_class)
        axis.text(x + 0.5, y + 0.5, f"{row.count:d}\n({row.percent:.1f}%)", ha="center", va="center",
                  color="white" if row.percent > 60 else REFERENCE_LINE["color"])
    ticks = (0.5, 1.5)
    axis.set_xticks(ticks, CLASS_ORDER)
    axis.set_yticks(ticks, CLASS_ORDER)
    for tick, label in zip([*axis.get_xticklabels(), *axis.get_yticklabels()], CLASS_ORDER * 2):
        tick.set_bbox({"facecolor": EMPATHY_CLASS_COLORS[label], "edgecolor": "none", "alpha": 0.24, "pad": 1.5})
    axis.set(xlabel="Predicted empathy class", ylabel="Actual empathy class", aspect="equal")
    axis.invert_yaxis()
    return figure


def standard_figures(run, table: pd.DataFrame):
    """Yield strategy comparison and predeclared FS01 logistic diagnostics for one architecture."""
    arm = run.config["experiment"]
    # The complete binary_performance.csv already contains these plotted values.
    yield "figure_01_balanced_accuracy_by_strategy", None, _performance_figure(table, arm)
    examples = table.loc[table["model"].eq("logistic") & table["sensor_features"].eq("FS01")].set_index("balancing")
    curves = []
    short_labels = {"none": "unbalanced", "class_weight": "weighted", "random_oversampling": "oversampled"}
    for index, strategy in enumerate(STRATEGY_LABELS, 2):
        row = examples.loc[strategy]
        directory = run.initial_output if strategy == "none" else run.output
        files = artifact_paths(directory, row["configuration_id"])
        pred = pd.read_csv(files["predictions"])
        counts = pd.crosstab(pred["target_label"], pred["prediction_label"]).reindex(
            index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0,
        ).rename_axis(index="actual_class", columns="predicted_class").stack().rename("count").reset_index()
        counts["percent"] = 100 * counts["count"] / counts.groupby("actual_class")["count"].transform("sum")
        title = f"{arm} · FS01 logistic · {short_labels[strategy]}"
        yield f"figure_{index:02d}_confusion_{strategy}", counts, _confusion_figure(counts, title)
        fpr, tpr, threshold = roc_curve(pred["encoded_target"].eq(0), pred["probability_class_0"])
        curves.append(pd.DataFrame({
            "balancing": strategy, "false_positive_rate": fpr, "true_positive_rate": tpr,
            "threshold_low_empathy": threshold, "auc": row["roc_auc"],
        }))
    figure, axis = new_figure(f"{arm} · FS01 logistic ROC", kind="scatter")
    axis.plot([0, 1], [0, 1], **REFERENCE_LINE)
    for strategy, curve in zip(STRATEGY_LABELS, curves):
        auc = curve["auc"].iat[0]
        axis.plot(curve["false_positive_rate"], curve["true_positive_rate"], color=BALANCING_COLORS[strategy],
                  linestyle={"none": "-", "class_weight": "--", "random_oversampling": ":"}[strategy], linewidth=1.9,
                  label=f"{STRATEGY_LABELS[strategy]} ({auc:.3f})")
    axis.set(xlabel="False-positive rate", ylabel="Low-empathy true-positive rate",
             xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal")
    axis.legend(loc="lower right")
    yield "figure_05_roc_fs01_logistic", pd.concat(curves, ignore_index=True), figure


def save_class_tables(notebook_output, run, results):
    """Persist both architecture reports and the matched comparisons under Notebook 08."""
    table_dir = notebook_output / "tables" / "class_balancing"
    arm = run.config["experiment"]
    table, classes = binary_tables(run, results, arm)
    changes = summarise_changes(table, "vs_unbalanced_pp")
    for name, values in (("binary_performance", table), ("binary_per_class", classes),
                         ("balancing_vs_unbalanced", changes), ("balancing_vs_dummy",
                          summarise_changes(table, "vs_dummy_pp"))):
        write_csv(table_dir / f"{name}.csv", values)
    paired_summary = None
    if arm == "E02":
        sensor, _ = binary_tables(run, results, "E01")
        paired = paired_architectures(sensor, table)
        paired_summary = summarise_changes(paired, "change_pp")
        write_csv(table_dir / "matched_e01_e02_balancing.csv", paired)
        write_csv(table_dir / "matched_e01_e02_summary.csv", paired_summary)
    return table, changes, paired_summary
