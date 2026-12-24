"""Tables and representative diagnostics for the matched operating-point phase."""

from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from ..plotting import BALANCING_COLORS, INK, REFERENCE_LINE, new_figure, save_figure
from .balancing_reporting import CLASS_ORDER, METRICS, STRATEGY_LABELS, _confusion_figure, summarise_changes
from .io import artifact_paths, read_json, write_csv

REPORT_METRICS = (*METRICS, "low_precision", "high_precision")
PAIR_KEYS = ["model", "sensor_features", "balancing"]


def _metrics(report: dict) -> dict:
    return {
        **{key: report[key] for key in ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc")},
        **{f"{label.lower()}_{metric}": report["per_class"][label][metric]
           for label in CLASS_ORDER for metric in ("precision", "recall")},
    }


def _tables(run, results):
    if {row["configuration_id"] for row in results} != {item.identifier for item in run.experiments}:
        raise ValueError("Every planned configuration is required for the threshold report.")
    dummy = run.data.initial_results if run.arm == "E01" else run.data.baseline_results
    metrics, per_class, thresholds = [], [], []
    for row in results:
        name = row["configuration_id"]
        sensor = row["representation"].removesuffix("-V")
        identity = {"experiment": run.arm, "configuration_id": name, "model": row["model"],
                    "model_label": row["model_label"], "sensor_features": sensor, "balancing": row["balancing"]}
        reference = _metrics(dummy[f"T02-A_{sensor}_dummy"]["metrics"])
        default = _metrics(row["default_metrics"])
        optimised = _metrics(row["optimised_metrics"])
        output = {
            **identity, "observations": row["observations"], "participants": row["participants"],
            "folds_keeping_default": row["folds_keeping_default"], "archived_raw_roc_auc": row["archived_raw_roc_auc"],
            "inner_model_fits": row["inner_model_fits"], "outer_model_refits": row["outer_model_refits"],
            "held_scores_reused": row["held_scores_reused"],
        }
        for metric in REPORT_METRICS:
            output[f"dummy_{metric}"] = reference[metric]
            output[f"default_{metric}"] = default[metric]
            output[f"optimised_{metric}"] = optimised[metric]
            output[f"{metric}_change_pp"] = 100 * (optimised[metric] - default[metric])
            output[f"{metric}_vs_dummy_pp"] = (
                100 * (optimised[metric] - reference[metric]) if reference[metric] is not None else None
            )
        metrics.append(output)
        for mode in ("default", "optimised"):
            per_class.extend({**identity, "threshold_rule": mode, "class": label, **values}
                             for label, values in row[f"{mode}_metrics"]["per_class"].items())
        files = artifact_paths(run.output, name)
        thresholds.extend({
            **identity, **{key: value for key, value in entry.items()
                           if key not in {"candidate_results", "inner_scores", "warnings"}},
        } for entry in read_json(files["training_metadata"])["folds"])
    table = pd.DataFrame(metrics)
    if len(table) != len(results):
        raise ValueError("Duplicate threshold results.")
    return table, pd.DataFrame(per_class), pd.DataFrame(thresholds)


def _strategies(table):
    """Pair balancing and threshold effects for each fixed model and sensor representation."""
    keys = PAIR_KEYS[:2]
    unbalanced = table.loc[table["balancing"].eq("none")].set_index(keys)
    rows = []
    for model in table.loc[table["balancing"].ne("none")].to_dict("records"):
        reference = unbalanced.loc[model["model"], model["sensor_features"]]
        comparisons = {
            "unbalanced_optimised_minus_balanced_default": ("default", "optimised", model, reference),
            "balanced_optimised_minus_unbalanced_optimised": ("optimised", "optimised", reference, model),
        }
        for label, (first, second, before, after) in comparisons.items():
            rows.append({**{key: model[key] for key in PAIR_KEYS}, "comparison": label,
                         **{f"{key}_change_pp": 100 * (after[f"{second}_{key}"] - before[f"{first}_{key}"])
                            for key in REPORT_METRICS}})
    return pd.DataFrame(rows)


def matched_threshold_arms(e01: pd.DataFrame, e02: pd.DataFrame) -> pd.DataFrame:
    """Compare E01 and E02 under identical threshold policy and training strategy."""
    columns = [*PAIR_KEYS, "configuration_id",
               *(f"{mode}_{metric}" for mode in ("default", "optimised") for metric in REPORT_METRICS)]
    matched = e01[columns].merge(e02[columns], on=PAIR_KEYS, suffixes=("_e01", "_e02"), validate="one_to_one")
    if len(matched) != len(e01) or len(matched) != len(e02):
        raise ValueError("Missing a matched threshold configuration.")
    for mode in ("default", "optimised"):
        for metric in REPORT_METRICS:
            key = f"{mode}_{metric}"
            matched[f"{key}_change_pp"] = 100 * (matched[f"{key}_e02"] - matched[f"{key}_e01"])
    return matched


def _performance(table, arm):
    fig, ax = new_figure(f"{arm} · Balanced accuracy after threshold optimisation", kind="horizontal")
    k = "balanced_accuracy_change_pp"
    changes = table[k]
    bound = max(abs(changes.min()), abs(changes.max()), 0.1)
    # Both notebooks use the same symmetric extent for the observed phase.
    limit = max(6, np.ceil(bound))
    for index, (strategy, label) in enumerate(STRATEGY_LABELS.items()):
        xs = table.loc[table["balancing"].eq(strategy), k].to_numpy()
        offsets = np.linspace(-.24, .24, len(xs))
        ax.scatter(xs, index + offsets, color=BALANCING_COLORS[strategy], s=31, alpha=.82)
        ax.vlines(np.median(xs), index - .28, index + .28, color=INK, linewidth=1.6)
    ax.axvline(0, **REFERENCE_LINE)
    ax.set_yticks(np.arange(3), list(STRATEGY_LABELS.values()))
    ax.set(xlabel="Optimised minus default balanced accuracy (pp)", xlim=(-limit, limit), ylim=(2.5, -.5))
    ax.grid(axis="x")
    return fig


def _figures(run, table):
    yield "figure_01_balanced_accuracy_change", None, _performance(table, run.arm)
    example = table.loc[table["model"].eq("logistic") & table["sensor_features"].eq("FS01")
                        & table["balancing"].eq("none")].iloc[0]
    files = artifact_paths(run.output, example["configuration_id"])
    pred = pd.read_csv(files["predictions"], float_precision="round_trip")
    for index, (mode, column) in enumerate((("default", "prediction_label"),
                                            ("optimised", "optimised_prediction_label")), 2):
        counts = pd.crosstab(pred["target_label"], pred[column]).reindex(
            index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0,
        ).rename_axis(index="actual_class", columns="predicted_class").stack().rename("count").reset_index()
        counts["percent"] = 100 * counts["count"] / counts.groupby("actual_class")["count"].transform("sum")
        yield (f"figure_{index:02d}_fs01_logistic_{mode}_confusion", counts,
               _confusion_figure(counts, f"{run.arm} · FS01 logistic · {mode}"))
    low = pred["encoded_target"].eq(0)
    fpr, tpr, cuts = roc_curve(low, 1 - pred["roc_score"])
    points = []
    for mode, key in (("Default", "prediction"), ("Optimised", "optimised_prediction")):
        predicts_low = pred[key].eq(0)
        points.append({"kind": mode, "false_positive_rate": float(predicts_low[~low].mean()),
                       "true_positive_rate": float(predicts_low[low].mean())})
    curve = pd.DataFrame({"kind": "Common threshold ROC", "false_positive_rate": fpr,
                          "true_positive_rate": tpr, "common_low_score_cut": cuts})
    figure, ax = new_figure(f"{run.arm} · FS01 logistic ROC and operating points", kind="scatter")
    ax.plot([0, 1], [0, 1], **REFERENCE_LINE)
    ax.plot(fpr, tpr, label=f"Shared ROC ({example['default_roc_auc']:.3f})", color=INK, linewidth=1.3)
    for point, color, marker in zip(points, ("#7A8594", "#287B80"), ("o", "D")):
        ax.scatter(point["false_positive_rate"], point["true_positive_rate"], marker=marker,
                   color=color, edgecolors="white", label=point["kind"], s=55, zorder=4)
    ax.set(xlabel="False-positive rate for Low", ylabel="True-positive rate for Low",
           xlim=(-.035, 1.02), ylim=(-.035, 1.02), aspect="equal")
    ax.legend(loc="lower right")
    yield "figure_04_fs01_logistic_roc", pd.concat([curve, pd.DataFrame(points)], ignore_index=True), figure


def save_threshold_report(root: Path, run, results):
    """Persist detailed comparisons and produce four fixed diagnostic figures."""
    output = run.output.parents[2]
    directory = output / "tables" / "threshold_optimisation"
    table, classes, thresholds = _tables(run, results)
    changes = summarise_changes(table, "change_pp")
    strategies = _strategies(table)
    strategy_summary = pd.concat(
        [summarise_changes(group, "change_pp").assign(comparison=key)
         for key, group in strategies.groupby("comparison")], ignore_index=True,
    )
    svm = thresholds.loc[thresholds["model"].eq("rbf_svm")]
    svm_audit = svm.groupby("balancing", sort=False).agg(
        checked_outer_folds=("outer_fold", "size"),
        median_inner_margin_width_ratio=("raw_inner_margin_width_ratio", "median"),
        p95_inner_margin_width_ratio=("raw_inner_margin_width_ratio", lambda values: values.quantile(.95)),
        median_inner_margin_location_span=("raw_inner_margin_median_span", "median"),
        maximum_inner_margin_width_ratio=("raw_inner_margin_width_ratio", "max"),
        degenerate_inner_margin_widths=("raw_inner_margin_width_ratio", lambda values: values.isna().sum()),
    ).reset_index()
    for name, data in (
        ("threshold_performance", table), ("threshold_per_class", classes), ("threshold_changes", changes),
        ("threshold_by_outer_fold", thresholds), ("training_strategy_comparisons", strategies),
        ("training_strategy_comparison_summary", strategy_summary), ("svm_margin_scale_audit", svm_audit),
    ):
        write_csv(directory / f"{name}.csv", data)
    matched_summary = None
    if run.arm == "E02":
        e01 = pd.read_csv(root / "outputs/07_baseline_models/tables/threshold_optimisation/threshold_performance.csv",
                          float_precision="round_trip")
        matched = matched_threshold_arms(e01, table)
        matched_summary = summarise_changes(
            matched.rename(columns={f"optimised_{metric}_change_pp": f"{metric}_change_pp" for metric in METRICS}),
            "change_pp",
        )
        write_csv(directory / "matched_e01_e02_thresholds.csv", matched)
        write_csv(directory / "matched_e01_e02_threshold_summary.csv", matched_summary)
    figures = []
    for stem, data, fig in _figures(run, table):
        if data is not None:
            write_csv(directory / f"{stem}.csv", data)
        save_figure(fig, output / "figures" / "threshold_optimisation", stem)
        plt.close(fig)
        figures.append(fig)
    return table, changes, strategy_summary, matched_summary, svm_audit, figures
