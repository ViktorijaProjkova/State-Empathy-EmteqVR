"""Generate Notebook 08's aggregate tables and standalone paired figures."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..plotting import (
    INDIVIDUAL, MODEL_COMPARISON_COLORS, REFERENCE_LINE, SCENE_ORDER, VALENCE_CLASS_COLORS,
    baseline_confusion_plot, count_bars, grouped_count_bars, new_figure, observed_empathy_plot,
)
from ..scene_mapping import SCENE_MAPPING
from .data import KEYS, TARGET, by_scene_key, questionnaire_path
from .experiment_runner import DEFINITIONS
from .io import artifact_paths
from .matched_comparison import primary_improvement
from .valence_integration import VALENCE_LABELS

METRIC_LABELS = {
    "mae": "Mean absolute error (score points)",
    "balanced_accuracy": "Balanced accuracy (%)",
    "mean_absolute_rank_error": "Mean absolute rank error (rank categories)",
}
METRIC_SLUGS = {"mae": "regression", "balanced_accuracy": "nominal", "mean_absolute_rank_error": "ordinal"}


def equal_width_audit(frame: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Describe the original rounding at theoretical cut points without changing any targets."""
    columns = [f"stateEmpathy{scene}{suffix}" for scene in SCENE_MAPPING for suffix in "abc"]
    scores = pd.read_csv(questionnaire_path(data_dir), usecols=["ID", *columns]).set_index("ID", verify_integrity=True)
    unrounded = pd.concat({
        scene: scores[[f"stateEmpathy{scene}{suffix}" for suffix in "abc"]].mean(axis=1, skipna=False)
        for scene in SCENE_MAPPING
    }, names=[KEYS[1]]).rename("unrounded_score")
    unrounded.index = unrounded.index.set_names(KEYS[0], level=1)
    prepared = by_scene_key(frame)[TARGET]
    raw = unrounded.reorder_levels(KEYS).reindex(prepared.index)
    pd.testing.assert_series_equal(raw.round(1), prepared, check_names=False, check_exact=True)
    definition = DEFINITIONS["T03-A"]
    rows = pd.DataFrame({"rounded_score": prepared, "unrounded_score": raw,
                         "matched_target_label": definition.encode(prepared), "unrounded_label": definition.encode(raw)})
    rows["label_changed"] = rows["matched_target_label"].ne(rows["unrounded_label"])
    return rows.value_counts(sort=False).rename("observations").reset_index()


def valence_figures(coverage: pd.DataFrame, frame: pd.DataFrame):
    """Use the globally held-out column only to describe the cohort."""
    counts = frame["predicted_valence"].value_counts().reindex([0, 1]).rename("observations")
    names = ["0 · Lower score", "1 · Higher score"]
    labels = dict(zip(counts.index, names))
    yield (
        "figure_01_predicted_valence_distribution",
        counts.rename(index=VALENCE_LABELS).rename_axis("valence_class").reset_index(),
        count_bars(counts.rename(index=labels), "Predicted Valence classes", "Exported Valence class",
                   [VALENCE_CLASS_COLORS[i] for i in counts.index], percentages=True),
    )
    scene = pd.crosstab(frame[KEYS[1]].map(SCENE_MAPPING), frame["predicted_valence"]).reindex(
        index=SCENE_ORDER, columns=[0, 1], fill_value=0,
    ).rename(columns=labels)
    yield (
        "figure_02_predicted_valence_by_scene", scene.rename_axis("scene").reset_index(),
        grouped_count_bars(scene, "Predicted Valence by scene", "Scene", "Observations",
                           {labels[i]: color for i, color in VALENCE_CLASS_COLORS.items()}),
    )
    variation = coverage.assign(
        partition=coverage["level"] + " " + coverage["role"].map({"train": "training", "held_out": "held-out"}),
        high_share_pct=coverage["high"] / coverage["prediction_rows"] * 100,
    )
    order = ["outer training", "outer held-out", "inner training", "inner held-out"]
    figure, axis = new_figure("Predicted higher-score Valence across folds", kind="horizontal")
    axis.boxplot([variation.loc[variation["partition"].eq(part), "high_share_pct"] for part in order],
                 orientation="horizontal", tick_labels=[part.capitalize() for part in order],
                 medianprops={"color": VALENCE_CLASS_COLORS[1]})
    axis.invert_yaxis()
    axis.set(xlim=(-2, 102), xlabel="Observations predicted as higher-score Valence (%)")
    axis.grid(axis="x")
    yield "figure_03_valence_variation_across_folds", variation, figure


def _paired_figure(group, title, metric, x_limits):
    table = group.copy()
    factor = 100 if metric == "balanced_accuracy" else 1
    for name in ("e01", "e02", "dummy"):
        table[f"{name}_display"] = table[f"{name}_primary"] * factor
    table = table.sort_values(["model_label", "sensor_features"])
    index = np.arange(len(table))
    figure, axis = new_figure(title, kind="horizontal")
    figure.set_figheight(max(4.5, 2.3 + 0.29 * len(table)))
    axis.hlines(index, table["e01_display"], table["e02_display"], color=INDIVIDUAL)
    axis.scatter(table["e01_display"], index, marker="o", label="E01", facecolors="none",
                 edgecolors=MODEL_COMPARISON_COLORS["E01"], zorder=4, s=60, linewidths=1.2)
    axis.scatter(table["e02_display"], index, marker="D", label="E02", color=MODEL_COMPARISON_COLORS["E02"],
                 edgecolors="white", zorder=3, s=32, linewidths=0.65)
    axis.axvline(table["dummy_display"].iat[0], **REFERENCE_LINE, label="Dummy")
    axis.set_yticks(index, table["model_label"] + " · " + table["sensor_features"])
    axis.set(xlabel=METRIC_LABELS[metric], xlim=x_limits, ylim=(len(index) - 0.2, -0.8))
    figure.legend(loc="outside lower center", ncols=3)
    axis.grid(axis="x")
    return table, figure


def _difference_figure(table, groups, column, title, xlabel, limits=None):
    """Show all paired differences with a median bar within each group."""
    figure, axis = new_figure(title, kind="horizontal")
    axis.axvline(0, **REFERENCE_LINE)
    for index, (_, values) in enumerate(table.groupby(groups, sort=False)):
        changes = values[column].to_numpy()
        # Deterministic offsets reveal coincident observations without changing the metric axis.
        offsets = np.linspace(-0.21, 0.21, len(changes)) if len(changes) > 1 else np.zeros(1)
        phase = values["phase"].iat[0] if "phase" in values else "E02"
        axis.scatter(changes, index + offsets, color=MODEL_COMPARISON_COLORS[phase], alpha=0.70, s=25)
        axis.vlines(np.median(changes), index - 0.31, index + 0.31, color=REFERENCE_LINE["color"], linewidth=2)
    labels = table[groups].drop_duplicates().tolist()
    span = max(table[column].abs().max() * 1.14, 0.01)
    axis.set_yticks(np.arange(len(labels)), labels)
    axis.set(xlabel=xlabel, xlim=limits or (-span, span), ylim=(len(labels) - 0.45, -0.55))
    axis.grid(axis="x")
    return figure


def representation_differences(performance: pd.DataFrame) -> pd.DataFrame:
    """Calculate the FS02 versus FS01 difference within each matched model and phase."""
    indices = ["target", "model", "model_label", "task", "primary_metric", "improvement_unit"]
    scores = performance.pivot(index=indices, columns="sensor_features", values=["e01_primary", "e02_primary"])
    rows = []
    for keys, metrics in scores.iterrows():
        for phase in ("E01", "E02"):
            original, extended = metrics[f"{phase.lower()}_primary"].loc[["FS01", "FS02"]]
            rows.append({
                **dict(zip(indices, keys)), "phase": phase, "original": original, "extended": extended,
                "improvement": primary_improvement(keys[3], original, extended),
                "group": f"{keys[0]} · {phase}",
            })
    return pd.DataFrame(rows)


def performance_figures(performance: pd.DataFrame, classes: pd.DataFrame, representations: pd.DataFrame):
    """Plot within-task performance and paired changes with common scales."""
    limits = {}
    for task, group in performance.groupby("task"):
        metric = group["primary_metric"].iat[0]
        values = group[["e01_primary", "e02_primary", "dummy_primary"]].to_numpy()
        factor = 100 if metric == "balanced_accuracy" else 1
        margin = max((values.max() - values.min()) * 0.06, 0.003)
        limits[task] = max(0, values.min() - margin) * factor, (values.max() + margin) * factor
    for index, (target, group) in enumerate(performance.groupby("target", sort=False), 4):
        metric = group["primary_metric"].iat[0]
        heading = f"{target} · {DEFINITIONS[target].label}"
        table, figure = _paired_figure(group, heading, metric, limits[group["task"].iat[0]])
        yield f"figure_{index:02d}_{target.lower()}_matched_performance", table, figure

    for index, metric in enumerate(METRIC_SLUGS, 11):
        group = performance.loc[performance["primary_metric"].eq(metric)]
        unit = group["improvement_unit"].iat[0]
        title = f"Change after adding predicted Valence · {METRIC_SLUGS[metric]}"
        figure = _difference_figure(group, "target", "e02_improvement", title,
                                    f"Improvement over E01 ({unit})")
        yield f"figure_{index:02d}_{METRIC_SLUGS[metric]}_increment", group, figure

    for index, metric in enumerate(METRIC_SLUGS, 14):
        group = representations.loc[representations["primary_metric"].eq(metric)]
        unit = group["improvement_unit"].iat[0]
        title = f"Effect of extending the sensor features · {METRIC_SLUGS[metric]}"
        figure = _difference_figure(group, "group", "improvement", title,
                                    f"Improvement with extended sensors ({unit})")
        yield f"figure_{index:02d}_{METRIC_SLUGS[metric]}_feature_representation", group, figure

    recall_limit = max(classes.loc[classes["class"].isin(["Low", "High"]), "recall_change_pp"].abs().max() * 1.14, 1)
    for index, label in enumerate(("Low", "High"), 17):
        group = classes.loc[classes["class"].eq(label)]
        figure = _difference_figure(group, "target", "recall_change_pp", f"{label} empathy recall",
                                    "E02 minus E01 recall (percentage points)", (-recall_limit, recall_limit))
        yield f"figure_{index:02d}_{label.lower()}_empathy_recall", group, figure


def diagnostic_figures(run, results):
    """Use fixed linear anchors from FS01, chosen by task and without ranking results."""
    references = {row["configuration_id"]: row for row in results}
    index = 19
    for target, model in (("T02-A", "logistic"), ("T03-A", "logistic"), ("T04-A", "ordinal_logistic")):
        metrics = [
            run.baseline_results[f"{target}_FS01_{model}"]["metrics"],
            references[f"{target}_FS01-V_{model}"]["metrics"],
        ]
        maximum = max(np.asarray(metric["confusion_matrix"]).max() for metric in metrics)
        for phase, values in zip(("E01", "E02"), metrics):
            labels = values["class_order"]
            counts = pd.DataFrame(values["confusion_matrix"], index=labels, columns=labels)
            figure = baseline_confusion_plot(counts, f"{target} · {phase} confusion matrix", maximum=maximum)
            yield f"figure_{index:02d}_{target.lower()}_{phase.lower()}_confusion", (
                counts.rename_axis("observed_class").reset_index()
            ), figure
            index += 1

    for phase, directory, representation in (
        ("E01", run.baseline_output, "FS01"), ("E02", run.output, "FS01-V"),
    ):
        file = artifact_paths(directory, f"T01_{representation}_ridge")["predictions"]
        predictions = pd.read_csv(file, usecols=[TARGET, "prediction"])
        figure = observed_empathy_plot(
            predictions[TARGET], predictions["prediction"], f"T01 · {phase} ridge regression",
            (-0.1, 4.1), color=MODEL_COMPARISON_COLORS[phase],
        )
        yield f"figure_{index:02d}_t01_{phase.lower()}_observed_vs_predicted", predictions, figure
        index += 1
