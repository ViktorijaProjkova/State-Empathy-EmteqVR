"""Verify Iteration 2 and report the paired comparison with the Iteration 1 archive."""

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
from .feature_selection_stability import _verified_record, participant_weights
from .io import read_json, write_csv, write_json
from .joint_reporting import _performance_row
from .matched_comparison import verify_target_match
from .splits import load_split_manifest
from .training import verify_predictions
from .valence_aware import APPROACHES
from .valence_aware_optimisation import DEFINITION, NOTEBOOKS, PHASE, PREVIOUS_PHASE, PREVIOUS_STEM, STEM, select_pipeline


@dataclass
class AwareReport:
    performance: pd.DataFrame
    comparison: dict
    frequencies: pd.DataFrame
    figures: list[Path]


def _audit_fold_tables(directory: Path, config: dict, metadata: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    candidates = {row["candidate_id"]: row for row in config["candidates"]}
    selections, trials = [], []
    for fold in metadata:
        winner = fold["selected_pipeline"]
        trials_by_id = fold["trials"]
        if [row["candidate_id"] for row in trials_by_id] != list(candidates):
            raise ValueError("One outer fold did not use the frozen trial panel.")
        selected = select_pipeline(trials_by_id)
        if winner != candidates[selected["candidate_id"]] or fold["threshold_candidate"] != selected["threshold_candidate"]:
            raise ValueError("Saved outer selection differs from the frozen grouped inner rule.")
        uses_valence = winner["approach"] in ("A01", "A02") or bool(winner["rho"])
        if uses_valence != fold["uses_valence"] or (config["experiment"] == "E01" and uses_valence):
            raise ValueError("Selected pipeline and Valence usage disagree.")
        weights = fold["outer_class_weights"]
        selections.append({
            "outer_fold": fold["outer_fold"], **{key: value for key, value in winner.items() if key != "parameters"},
            "parameters": json.dumps(winner["parameters"]), "uses_valence": uses_valence,
            "selected_sensors": json.dumps(fold["selected_sensors"]), "sensor_count": fold["selected_sensor_count"],
            "interaction_sensor_count": fold["interaction_sensor_count"],
            "low_class_weight": weights["low"], "high_class_weight": weights["high"],
            "realised_low_to_high_ratio": weights["effective_low_to_high_ratio"],
            "inner_balanced_accuracy": fold["selected_inner_balanced_accuracy"],
            "threshold_kind": fold["threshold_kind"], "native_threshold": fold["native_threshold"],
            "threshold_candidate": fold["threshold_candidate"], "outer_applied_threshold": fold["outer_applied_threshold"],
        })
        for trial in trials_by_id:
            family = candidates[trial["candidate_id"]]["model"]
            grid = config["plan"]["threshold_search"]["svm_percentile_offset" if family == "rbf_svm" else "probability"]
            if [row["candidate"] for row in trial["threshold_scores"]] != grid:
                raise ValueError("An inner candidate does not have the complete decision-rule budget.")
            trials.extend({
                "outer_fold": fold["outer_fold"], "candidate_id": trial["candidate_id"],
                "threshold_candidate": rule["candidate"], "inner_balanced_accuracy": rule["pooled_inner_balanced_accuracy"],
                "selected_threshold_within_trial": rule["candidate"] == trial["threshold_candidate"],
                "selected_pipeline": trial["candidate_id"] == selected["candidate_id"],
            } for rule in trial["threshold_scores"])
    selected = pd.DataFrame(selections)
    write_csv(directory / "tables/selected_pipelines.csv", selected)
    write_csv(directory / "tables/inner_trial_scores.csv", pd.DataFrame(trials))
    return selected, metadata


def _frequencies(selected: pd.DataFrame, arm: str) -> pd.DataFrame:
    dimensions = {
        "model": ["rbf_svm", "logistic"], "representation": ["FS01", "FS02"],
        "approach": ["A01", "A02", "A03"] if arm == "E02" else ["sensor_only"],
        "rho": [0.0, 0.25, 0.5, 0.75] if arm == "E02" else [],
        "uses_valence": [True, False], "native_threshold": [True, False],
        "low_to_high_weight_ratio": list(selected["low_to_high_weight_ratio"].unique()),
        "correlation_cutoff": list(selected["correlation_cutoff"].unique()),
    }
    frequencies = []
    for field, options in dimensions.items():
        frequencies.extend({"experiment": arm, "component": field, "option": str(option),
                            "folds": int(selected[field].eq(option).sum())} for option in options)
    return pd.DataFrame(frequencies)


def _kernel_ablation(configs, metadata) -> pd.DataFrame:
    """Audit exact sensor parity and compare conditioning within fixed grouped inner fits."""
    baseline = {row["candidate_id"]: row for row in configs["E01"]["candidates"]}
    candidates = pd.DataFrame(configs["E02"]["candidates"])
    rows = []
    for pair, pair_rows in candidates.query("approach == 'A03'").groupby("kernel_pair"):
        zero, positive = pair_rows.sort_values("rho").to_dict(orient="records")
        matching = ["model", "representation", "correlation_cutoff", "low_to_high_weight_ratio", "parameters"]
        first, second = zero["candidate_id"], positive["candidate_id"]
        if zero["rho"] != 0 or positive["rho"] <= 0 or any(
            zero[key] != positive[key] or zero[key] != baseline[first][key] for key in matching
        ):
            raise ValueError("Kernel ablation must differ only in rho with an exact E01 sensor match at zero.")
        for e01, e02 in zip(metadata["E01"], metadata["E02"], strict=True):
            if e01["outer_fold"] != e02["outer_fold"] or e01["trials"][first - 1] != e02["trials"][first - 1]:
                raise ValueError("The rho-zero grouped inner results differ from the matched sensor-only fits.")
            a, b = e02["trials"][first - 1], e02["trials"][second - 1]
            rows.append({
                "outer_fold": e02["outer_fold"], "kernel_pair": int(pair), "rho": positive["rho"],
                "zero_candidate_id": first, "positive_candidate_id": second,
                "zero_native_inner_balanced_accuracy": a["native_inner_balanced_accuracy"],
                "positive_native_inner_balanced_accuracy": b["native_inner_balanced_accuracy"],
                "zero_selected_threshold_inner_balanced_accuracy": a["inner_balanced_accuracy"],
                "positive_selected_threshold_inner_balanced_accuracy": b["inner_balanced_accuracy"],
                "native_difference_pp": 100 * (b["native_inner_balanced_accuracy"] - a["native_inner_balanced_accuracy"]),
                "selected_threshold_difference_pp": 100 * (b["inner_balanced_accuracy"] - a["inner_balanced_accuracy"]),
            })
    return pd.DataFrame(rows)


def _paired_bootstrap(truth, groups, e01, e02, participants, draws, seed) -> dict:
    """Recompute paired balanced-accuracy differences with whole participants."""
    weights = participant_weights(participants, draws, seed)
    counts = np.zeros((participants, 2), dtype=np.int64)
    changes = np.zeros_like(counts)
    np.add.at(counts, (groups, truth), 1)
    np.add.at(changes, (groups, truth), (e02 == truth).astype(int) - (e01 == truth).astype(int))
    class_support = weights @ counts
    valid = (class_support > 0).all(axis=1)
    differences = 100 * (weights[valid] @ changes / class_support[valid]).mean(axis=1)
    lower, upper = np.quantile(differences[1:], [.025, .975])
    return {"metric": "balanced_accuracy", "contrast": "Iteration 2 E02 minus E01", "difference_pp": float(differences[0]),
            "ci_lower_pp": float(lower), "ci_upper_pp": float(upper), "valid_bootstrap_draws": len(differences) - 1,
            "confidence_level": 0.95, "seed": seed, "unit": "paired participant", "refit": False}


def _plot_report(directory, performance, predictions, goal, *, iteration=2, goal_legend_location="lower right",
                 first_figure_number=1, current_label=None,
                 performance_title="Balanced accuracy across optimisation iterations"):
    use_plot_style()
    figures = []
    current_label = current_label or f"Iteration {iteration}"

    def export(name, figure):
        save_figure(figure, directory / "figures", name)
        plt.close(figure)
        figures.append(directory / "figures" / f"{name}.png")

    figure, axis = new_figure(performance_title, kind="horizontal")
    axis.axvline(100 * goal, **REFERENCE_LINE, label=f"{goal:.0%} research goal")
    values = performance["balanced_accuracy"] * 100
    for y, row in enumerate(performance.itertuples(index=False)):
        value = 100 * row.balanced_accuracy
        color = MODEL_COMPARISON_COLORS[row.experiment]
        earlier = row.iteration < iteration
        axis.scatter(value, y, marker="o" if earlier else "D", s=65,
                     facecolor="white" if earlier else color, edgecolor=color, zorder=3)
        offset = -8 if value < goal * 100 and goal * 100 - value < 1.4 else 8
        axis.annotate(f"{value:.2f}%", (value, y), xytext=(offset, 0), textcoords="offset points",
                      ha="right" if offset < 0 else "left", va="center")
    axis.set(yticks=np.arange(len(performance)), yticklabels=performance["pipeline"], xlabel="Balanced accuracy (%)",
             xlim=(min(values.min(), 100 * goal) - 2.5, max(values.max(), 100 * goal) + 4),
             ylim=(len(performance) - .4, -.6))
    axis.legend(loc=goal_legend_location)
    export(f"figure_{first_figure_number:02d}_balanced_accuracy", figure)

    curves = []
    for i, (arm, pred) in enumerate(predictions.items(), first_figure_number + 1):
        counts = pd.crosstab(pred["target_label"], pred["prediction_label"]).reindex(
            index=DEFINITION.classes, columns=DEFINITION.classes, fill_value=0,
        ).rename_axis(index="actual_class", columns="predicted_class").stack().rename("count").reset_index()
        counts["percent"] = 100 * counts["count"] / counts.groupby("actual_class")["count"].transform("sum")
        write_csv(directory / "tables" / f"confusion_{arm.lower()}.csv", counts)
        export(f"figure_{i:02d}_confusion_{arm.lower()}",
               _confusion_figure(counts, f"{current_label} {arm} confusion matrix"))
        fpr, tpr, thresholds = roc_curve(pred["encoded_target"], pred["roc_score"], drop_intermediate=False)
        auc = performance.loc[performance["pipeline"].eq(f"{current_label} {arm}"), "roc_auc"].iat[0]
        curves.append(pd.DataFrame({"experiment": arm, "false_positive_rate": fpr, "true_positive_rate": tpr,
                                    "threshold": thresholds, "roc_auc": auc}))
    roc = pd.concat(curves, ignore_index=True)
    write_csv(directory / "tables/roc_curves.csv", roc)
    figure, axis = new_figure(f"{current_label} ROC curves", kind="scatter")
    axis.plot([0, 1], [0, 1], **REFERENCE_LINE)
    for arm, curve in roc.groupby("experiment", sort=False):
        axis.plot(curve["false_positive_rate"], curve["true_positive_rate"], color=MODEL_COMPARISON_COLORS[arm],
                  linestyle="-" if arm == "E01" else "--", linewidth=1.9,
                  label=f"{arm} (AUC {curve['roc_auc'].iat[0]:.3f})")
    axis.set(xlabel="False-positive rate", ylabel="High-empathy true-positive rate", aspect="equal",
             xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    axis.legend(loc="lower right")
    export(f"figure_{first_figure_number + 3:02d}_roc_curves", figure)
    return figures


def save_aware_report(root: Path) -> AwareReport:
    """Verify the historical and new folds, then write one matched report."""
    dataset = root / "data/state_empathy_dataset.csv"
    frame = pd.read_csv(dataset, usecols=[*KEYS, TARGET])
    dataset_hash = file_sha256(dataset)
    baseline_plan = yaml.safe_load((root / "configs/baseline_experiments.yaml").read_text(encoding="utf-8"))
    split_file = root / baseline_plan["validation"]["split_manifest"]
    splits = load_split_manifest(split_file, frame, dataset_hash)
    split_hash = file_sha256(split_file)
    cohort = by_scene_key(frame)
    truth = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    groups, people = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)
    if len(cohort) != 384 or len(people) != 96 or np.bincount(truth).tolist() != [100, 284]:
        raise ValueError("Expected the intact T02-A cohort of 96 participants.")

    configs, prediction_tables, metadata, lineage, modes = {}, {}, {}, {}, {}
    frequency_tables, performance_rows = [], []
    for arm, notebook in NOTEBOOKS.items():
        output = root / "outputs" / notebook
        directory = output / PHASE
        paths, config, result = _verified_record(directory, STEM)
        _, previous_config, previous = _verified_record(output / PREVIOUS_PHASE, PREVIOUS_STEM)
        if (config["iteration_1_configuration_fingerprint"] != previous["configuration_fingerprint"] or
                config["iteration_1_predictions_sha256"] != previous["artifact_sha256"]["predictions"]):
            raise ValueError(f"Iteration 1 artifacts differ from the verified input for {arm}.")
        for checked in (config, previous_config):
            provenance = checked["data_provenance"]
            if (checked["experiment"], checked["target_boundary"], provenance["dataset_sha256"],
                    provenance["split_sha256"]) != (arm, 2.0, dataset_hash, split_hash):
                raise ValueError(f"Target or cohort mismatch in the {arm} comparison.")
        if arm == "E02" and any(config["data_provenance"][key] != previous_config["data_provenance"][key]
                                for key in ("valence_artifact_sha256", "valence_prediction_sha256")):
            raise ValueError("The frozen Valence fingerprints differ across iterations.")
        fold_data = read_json(paths["training_metadata"])["folds"]
        if [row["outer_fold"] for row in fold_data] != [fold.outer.name for fold in splits]:
            raise ValueError(f"Missing or unordered outer fit records in {arm}.")
        pred = pd.read_csv(paths["predictions"], float_precision="round_trip")
        verify_predictions(frame, pred, splits)
        verify_target_match(output / PREVIOUS_PHASE, PREVIOUS_STEM, pred, fold_data)
        ordered = by_scene_key(pred)
        np.testing.assert_array_equal(ordered["encoded_target"], truth)
        metrics = evaluate("binary", truth, ordered["prediction"].to_numpy(), DEFINITION.classes,
                           ordered["roc_score"].to_numpy())
        if metrics != result["metrics"]:
            raise ValueError(f"Metrics disagree with the {arm} held-out predictions.")
        for iteration, item, stem in ((1, previous, PREVIOUS_STEM), (2, result, STEM)):
            row = _performance_row(f"Iteration {iteration} {arm}", arm, PHASE if iteration == 2 else PREVIOUS_PHASE, item, stem)
            performance_rows.append({"iteration": iteration, **row})
        configs[arm], prediction_tables[arm] = config, ordered
        selected, metadata[arm] = _audit_fold_tables(directory, config, fold_data)
        frequencies = _frequencies(selected, arm)
        write_csv(directory / "tables/selection_frequencies.csv", frequencies)
        frequency_tables.append(frequencies)
        pipeline_frequency = selected.groupby("candidate_id").size().sort_values(ascending=False)
        modes[arm] = {"folds": int(pipeline_frequency.max()), "pipelines": [
            row for row in config["candidates"] if row["candidate_id"] in pipeline_frequency.index[
                pipeline_frequency.eq(pipeline_frequency.max())]
        ]}
        lineage[arm] = {"iteration_1": previous["configuration_fingerprint"],
                        "iteration_2": result["configuration_fingerprint"], "inner_fits": result["inner_model_fits"],
                        "outer_refits": result["outer_refits"], "fit_warnings_folds": result["folds_with_fit_warnings"],
                        "summed_fold_seconds": result["summed_fold_seconds"]}
    if (configs["E01"]["plan"] != configs["E02"]["plan"] or
            configs["E01"]["matched_budget_sha256"] != configs["E02"]["matched_budget_sha256"]):
        raise ValueError("Iteration 2 search budgets or common protocol differ across arms.")
    plan = configs["E01"]["plan"]
    directory = root / "outputs/09_results_analysis" / PHASE
    ablation = _kernel_ablation(configs, metadata)
    write_csv(directory / "tables/matched_kernel_ablation_inner_scores.csv", ablation)
    frequencies = pd.concat(frequency_tables, ignore_index=True)
    performance = pd.DataFrame(performance_rows).sort_values(["iteration", "experiment"]).reset_index(drop=True)
    write_csv(directory / "tables/final_performance.csv", performance)
    write_csv(directory / "tables/selection_frequencies.csv", frequencies)
    ci = _paired_bootstrap(truth, groups, prediction_tables["E01"]["prediction"].to_numpy(),
                          prediction_tables["E02"]["prediction"].to_numpy(), len(people),
                          plan["bootstrap_draws"], plan["random_seed"])
    write_csv(directory / "tables/paired_participant_bootstrap.csv", pd.DataFrame([ci]))
    bas = performance.pivot(index="experiment", columns="iteration", values="balanced_accuracy")
    np.testing.assert_allclose(ci["difference_pp"], 100 * (bas[2]["E02"] - bas[2]["E01"]), atol=1e-12, rtol=0)
    goal = plan["balanced_accuracy_goal"]
    compare = {
        "target": "T02-A", "target_boundary": 2.0, "participants": len(people), "observations": len(cohort),
        "class_counts": dict(zip(DEFINITION.classes, np.bincount(truth).tolist())),
        "dataset_sha256": dataset_hash, "split_sha256": split_hash, "lineage": lineage,
        "balanced_accuracy_gain_over_iteration_1_pp": (100 * (bas[2] - bas[1])).to_dict(),
        "balanced_accuracy_goal": goal, "goal_reached": bas[2].ge(goal).to_dict(), "comparison": ci,
        "most_frequent_pipeline_by_arm": modes, "matches_for_kernel_ablation": len(ablation),
        "ablation_scope": "Matched inner folds with a pure sensor-only kernel at rho=0 and a positive-rho pair. "
                          "No extra outer fits enter the primary comparison.",
        "valence_artifact_sha256": configs["E02"]["data_provenance"]["valence_artifact_sha256"],
        "valence_prediction_sha256": configs["E02"]["data_provenance"]["valence_prediction_sha256"],
        "approach_names": APPROACHES, "scope": "Exploratory repeated cohort. Bootstrap conditions on saved predictions.",
        "performance": performance.to_dict(orient="records"),
    }
    write_json(directory / "summary.json", compare)
    figures = _plot_report(directory, performance, prediction_tables, goal)
    return AwareReport(performance, compare, frequencies, figures)
