"""Report the verified matched joint optimisation results from Notebooks 07–09."""

from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
import yaml

from ..plotting import MODEL_COMPARISON_COLORS, REFERENCE_LINE, new_figure, save_figure, use_plot_style
from .balancing_reporting import _confusion_figure
from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .feature_selection_stability import (
    _interval_rows, _valid_draws, _verified_record, bootstrap_metrics, participant_weights,
)
from .io import artifact_paths, write_csv, write_json
from .joint_optimisation import DEFINITION, NOTEBOOKS, PHASE, STEM
from .matched_comparison import verify_target_match
from .splits import load_split_manifest
from .training import verify_predictions


@dataclass
class JointReport:
    performance: pd.DataFrame
    intervals: pd.DataFrame
    frequencies: pd.DataFrame
    figures: list[Path]


def _fold_tables(directory: Path, config: dict, folds: list[dict]) -> pd.DataFrame:
    candidates = {candidate["candidate_id"]: candidate for candidate in config["candidates"]}
    selected = []
    trial_records = []
    for fold in folds:
        pipeline = fold["selected_pipeline"]
        preparation = pipeline["feature_preparation"]
        selected.append({
            "outer_fold": fold["outer_fold"], "model": pipeline["model"], "representation": pipeline["representation"],
            "balancing": pipeline["balancing"], "feature_preparation": preparation["method"],
            "requested_sensor_count": preparation.get("sensor_count"), "selected_sensor_count": fold["selected_sensor_count"],
            "selected_features": json.dumps(fold["selected_features"]), "parameters": json.dumps(pipeline["parameters"]),
            "candidate_id": pipeline["candidate_id"], "inner_balanced_accuracy": fold["selected_inner_balanced_accuracy"],
            "threshold_kind": fold["threshold_kind"], "threshold_candidate": fold["threshold_candidate"],
            "outer_applied_threshold": fold["outer_applied_threshold"], "native_threshold": fold["native_threshold"],
            "duration_seconds": fold["duration_seconds"],
        })
        trials = fold["trials"]
        if [row["candidate_id"] for row in trials] != list(candidates):
            raise ValueError("The fold did not evaluate the complete frozen search budget.")
        best = max(trials, key=lambda row: (row["inner_balanced_accuracy"], row["native_threshold"]))
        if candidates[best["candidate_id"]] != pipeline or best["threshold_candidate"] != fold["threshold_candidate"]:
            raise ValueError("The selected pipeline does not match the grouped inner validation results.")
        for trial in trials:
            trial_records.extend({
                "outer_fold": fold["outer_fold"], "candidate_id": trial["candidate_id"],
                "threshold_candidate": row["candidate"], "inner_balanced_accuracy": row["pooled_inner_balanced_accuracy"],
                "selected_threshold_within_trial": row["candidate"] == trial["threshold_candidate"],
                "selected_pipeline": trial["candidate_id"] == pipeline["candidate_id"],
            } for row in trial["threshold_scores"])
    selected = pd.DataFrame(selected)
    write_csv(directory / "tables/selected_pipelines.csv", selected)
    write_csv(directory / "tables/inner_trial_scores.csv", pd.DataFrame(trial_records))
    frequencies = []
    for dimension, options in {
        "model": config["plan"]["models"], "representation": config["plan"]["sensor_representations"],
        "feature_preparation": dict.fromkeys(item["method"] for item in config["plan"]["feature_preparation"]),
        "balancing": config["plan"]["balancing"], "native_threshold": [True, False],
    }.items():
        counts = selected[dimension].value_counts().reindex(list(options), fill_value=0)
        frequencies.extend({"experiment": config["experiment"], "component": dimension, "option": str(option),
                            "folds": int(count), "share": count / len(folds)} for option, count in counts.items())
    frequencies = pd.DataFrame(frequencies)
    write_csv(directory / "tables/selection_frequencies.csv", frequencies)
    return frequencies


def _performance_row(label: str, arm: str, phase: str, result: dict, config_id: str) -> dict:
    metrics = result["metrics"]
    return {
        "pipeline": label, "experiment": arm, "phase": phase, "configuration_id": config_id,
        **{metric: metrics[metric] for metric in ("balanced_accuracy", "macro_f1", "accuracy", "roc_auc")},
        **{f"{name.lower()}_{metric}": metrics["per_class"][name][metric]
           for name in DEFINITION.classes for metric in ("precision", "recall", "support")},
    }


def _plot_results(directory: Path, performance: pd.DataFrame, predictions: dict, goal: float) -> list[Path]:
    use_plot_style()
    figures = []

    def export(name, figure):
        save_figure(figure, directory / "figures", name)
        plt.close(figure)
        figures.append(directory / "figures" / f"{name}.png")

    figure, axis = new_figure("Balanced accuracy by pipeline", kind="horizontal")
    axis.axvline(50, **REFERENCE_LINE, label="50% baseline")
    axis.axvline(100 * goal, **{**REFERENCE_LINE, "linestyle": ":"}, label=f"{goal:.0%} research goal")
    values = performance["balanced_accuracy"] * 100
    for y, row in enumerate(performance.itertuples(index=False)):
        value = 100 * row.balanced_accuracy
        color = MODEL_COMPARISON_COLORS[row.experiment]
        initial = row.phase == "historical"
        axis.scatter(value, y, marker="o" if initial else "D", s=65,
                     facecolor="white" if initial else color, edgecolor=color, zorder=3)
        offset = -8 if value < 50 else 8
        axis.annotate(f"{value:.2f}%", (value, y), xytext=(offset, 0), textcoords="offset points",
                      ha="right" if value < 50 else "left", va="center")
    axis.set(yticks=np.arange(len(performance)), yticklabels=performance["pipeline"], xlabel="Balanced accuracy (%)",
             xlim=(min(47, values.min() - 2.5), max(100 * goal + 4, values.max() + 5)),
             ylim=(len(performance) - .4, -.6))
    axis.legend(loc="lower right")
    export("figure_01_balanced_accuracy", figure)

    roc = []
    for index, (arm, frame) in enumerate(predictions.items(), 2):
        counts = pd.crosstab(frame["target_label"], frame["prediction_label"]).reindex(
            index=DEFINITION.classes, columns=DEFINITION.classes, fill_value=0,
        ).rename_axis(index="actual_class", columns="predicted_class").stack().rename("count").reset_index()
        counts["percent"] = 100 * counts["count"] / counts.groupby("actual_class")["count"].transform("sum")
        write_csv(directory / "tables" / f"confusion_{arm.lower()}.csv", counts)
        export(f"figure_{index:02d}_confusion_{arm.lower()}", _confusion_figure(counts, f"Optimised {arm} confusion matrix"))
        fpr, tpr, thresholds = roc_curve(frame["encoded_target"], frame["roc_score"], drop_intermediate=False)
        auc = performance.loc[performance["pipeline"].eq(f"Optimised {arm}"), "roc_auc"].iat[0]
        roc.append(pd.DataFrame({"experiment": arm, "false_positive_rate": fpr, "true_positive_rate": tpr,
                                 "threshold": thresholds, "roc_auc": auc}))
    curves = pd.concat(roc, ignore_index=True)
    write_csv(directory / "tables/roc_curves.csv", curves)
    figure, axis = new_figure("ROC curves for the optimised pipelines", kind="scatter")
    axis.plot([0, 1], [0, 1], **REFERENCE_LINE)
    for arm, curve in curves.groupby("experiment", sort=False):
        axis.plot(curve["false_positive_rate"], curve["true_positive_rate"], color=MODEL_COMPARISON_COLORS[arm],
                  linestyle="-" if arm == "E01" else "--", linewidth=1.9,
                  label=f"{arm} (AUC {curve['roc_auc'].iat[0]:.3f})")
    axis.set(xlabel="False-positive rate", ylabel="High-empathy true-positive rate",
             xlim=(-.02, 1.02), ylim=(-.02, 1.02), aspect="equal")
    axis.legend(loc="lower right")
    export("figure_04_roc_curves", figure)
    return figures


def save_joint_report(root: Path) -> JointReport:
    """Verify the same 384 scenes in both arms, then save the paired comparison."""
    dataset = root / "data/state_empathy_dataset.csv"
    frame = pd.read_csv(dataset, usecols=[*KEYS, TARGET])
    dataset_hash = file_sha256(dataset)
    baseline_plan = yaml.safe_load((root / "configs/baseline_experiments.yaml").read_text(encoding="utf-8"))
    split_path = root / baseline_plan["validation"]["split_manifest"]
    split_hash = file_sha256(split_path)
    folds = load_split_manifest(split_path, frame, dataset_hash)
    observed = DEFINITION.encode(by_scene_key(frame)[TARGET]).cat.codes.to_numpy()
    codes, people = pd.factorize(by_scene_key(frame).index.get_level_values(KEYS[0]), sort=True)
    if len(frame) != 384 or len(people) != 96 or np.bincount(observed).tolist() != [100, 284]:
        raise ValueError("Joint comparison requires the complete midpoint cohort.")

    prediction_tables, lineage, plans, frequency_tables, performance_rows = {}, {}, {}, [], []
    for arm, notebook in NOTEBOOKS.items():
        notebook_dir = root / "outputs" / notebook
        directory = notebook_dir / PHASE
        paths, config, result = _verified_record(directory, STEM)
        plans[arm] = config["plan"]
        if (
            config["experiment"] != arm or config["data_provenance"]["dataset_sha256"] != dataset_hash
            or config["data_provenance"]["split_sha256"] != split_hash or config["target_boundary"] != 2.0
        ):
            raise ValueError(f"Cohort, folds or target differ in {arm}.")
        pred = pd.read_csv(paths["predictions"], float_precision="round_trip")
        verify_predictions(frame, pred, folds)
        ordered = by_scene_key(pred)
        np.testing.assert_array_equal(ordered["encoded_target"], observed)
        training = json.loads(paths["training_metadata"].read_text(encoding="utf-8"))["folds"]
        if [row["outer_fold"] for row in training] != [fold.outer.name for fold in folds]:
            raise ValueError(f"Incomplete outer-fold metadata in {arm}.")
        metrics = evaluate("binary", observed, ordered["prediction"].to_numpy(), DEFINITION.classes,
                           ordered["roc_score"].to_numpy())
        if metrics != result["metrics"]:
            raise ValueError(f"Saved metrics disagree with predictions in {arm}.")
        historical = config["plan"]["historical_reference"]
        representation = historical["representation"] + ("-V" if arm == "E02" else "")
        initial_id = f"T02-A_{representation}_{historical['model']}"
        archive = notebook_dir / "experiments/initial_experiments" / arm
        _, historical_config, initial = _verified_record(archive, initial_id)
        if (historical_config["dataset_sha256"], historical_config["split_sha256"]) != (dataset_hash, split_hash):
            raise ValueError(f"Historical reference for {arm} uses different data or folds.")
        verify_target_match(archive, initial_id, pred, training)
        prediction_tables[arm] = ordered
        performance_rows += [_performance_row(f"Initial {arm}", arm, "historical", initial, initial_id),
                             _performance_row(f"Optimised {arm}", arm, "joint", result, STEM)]
        lineage[arm] = {
            "joint_fingerprint": result["configuration_fingerprint"], "candidate_space_sha256": config["candidate_space_sha256"],
            "initial_fingerprint": initial["configuration_fingerprint"], "initial_configuration": initial_id,
            "joint_predictions_sha256": file_sha256(artifact_paths(directory, STEM)["predictions"]),
            "joint_model_fits": result["inner_model_fits"] + result["outer_refits"],
            "summed_fold_seconds": result["summed_fold_seconds"],
        }
        frequency_tables.append(_fold_tables(directory, config, training))
    if plans["E01"] != plans["E02"] or len({item["candidate_space_sha256"] for item in lineage.values()}) != 1:
        raise ValueError("Joint search plans or trial budgets differ across arms.")
    plan = plans["E01"]
    performance = pd.DataFrame(performance_rows)
    frequencies = pd.concat(frequency_tables, ignore_index=True)
    weights = participant_weights(len(people), plan["bootstrap_draws"], plan["random_seed"])
    valid = _valid_draws(observed, codes, weights)
    boot = {arm: bootstrap_metrics(observed, pred["prediction"].to_numpy(), pred["roc_score"].to_numpy(),
                                  codes, weights, valid) for arm, pred in prediction_tables.items()}
    intervals = pd.DataFrame(_interval_rows(100 * (boot["E02"] - boot["E01"]), {"contrast": "Optimised E02 − E01"}, valid))
    directory = root / "outputs/09_results_analysis" / PHASE
    write_csv(directory / "tables/final_performance.csv", performance)
    write_csv(directory / "tables/paired_participant_bootstrap.csv", intervals)
    write_csv(directory / "tables/selection_frequencies.csv", frequencies)
    write_json(directory / "summary.json", {
        "target": DEFINITION.identifier, "target_boundary": 2.0, "participants": len(people), "observations": len(frame),
        "class_counts": dict(zip(DEFINITION.classes, np.bincount(observed).tolist())), "dataset_sha256": dataset_hash,
        "split_sha256": split_hash, "lineage": lineage,
        "balanced_accuracy_goal": plan["balanced_accuracy_goal"],
        "balanced_accuracy_gain_over_initial_pp": {
            arm: 100 * (arm_rows["balanced_accuracy"].iat[1] - arm_rows["balanced_accuracy"].iat[0])
            for arm, arm_rows in performance.groupby("experiment", sort=False)
        },
        "bootstrap": {"draws": plan["bootstrap_draws"], "seed": plan["random_seed"],
                      "unit": "participant, retaining all four scenes and pairing both pipelines",
                      "confidence_level": 0.95, "interval": "percentile", "refit": False},
        "performance": performance.to_dict(orient="records"), "paired_intervals": intervals.to_dict(orient="records"),
        "scope": "Exploratory repeated use of one cohort. Intervals condition on the saved predictions.",
    })
    figures = _plot_results(directory, performance, prediction_tables, plan["balanced_accuracy_goal"])
    return JointReport(performance, intervals, frequencies, figures)
