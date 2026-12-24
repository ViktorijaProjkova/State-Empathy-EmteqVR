"""Matched E01/E02/E05 metrics, diagnostics and conditional participant bootstrap."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import subprocess

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from ..plotting import (
    GRID, MODEL_COMPARISON_COLORS, REFERENCE_LINE, VALENCE_CLASS_COLORS, new_figure, save_figure,
)
from .actual_valence_reference import ARMS, matched_reference
from .balancing_reporting import CLASS_ORDER, METRICS, _confusion_figure
from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .experiment_runner import DEFINITIONS
from .feature_selection_stability import (
    BOOTSTRAP_ITERATIONS, BOOTSTRAP_SEED, METRICS as BOOTSTRAP_METRICS,
    _interval_rows, _valid_draws, _verified_record, bootstrap_metrics, participant_weights,
)
from .io import artifact_paths, read_json, software_versions, write_csv, write_json
from .matched_comparison import verify_target_match
from .training import verify_predictions

COMPARISONS = ("E02 − E01", "E05 − E01", "E05 − E02")
REPORT_METRICS = (*METRICS, "low_precision", "high_precision")
COLOURS = {**MODEL_COMPARISON_COLORS, "E05": VALENCE_CLASS_COLORS[1]}
LABELS = {"E01": "Sensors", "E02": "Sensors + predicted Valence", "E05": "Sensors + actual Valence"}


@dataclass
class ReferencePanel:
    truth: np.ndarray
    participant_codes: np.ndarray
    metrics: pd.DataFrame
    per_class: pd.DataFrame
    predictions: dict
    sources: list[dict]


def _archived_rank_scores(root, arm, identifier, reference, native):
    """Retrieve the already calculated F0 SVM ranks without re-running that phase."""
    directory = root / "outputs" / ARMS[arm] / "experiments/threshold_optimisation" / arm
    files, configuration, record = _verified_record(directory, identifier)
    if (
        configuration["source_configuration_fingerprint"] != reference["configuration_fingerprint"]
        or configuration["roc_score_method"] != "svm_original_training_empirical_percentile"
        or record["default_metrics"]["confusion_matrix"] != reference["metrics"]["confusion_matrix"]
    ):
        raise ValueError("The saved SVM percentile reference differs from the native F0 configuration.")
    ranked = by_scene_key(pd.read_csv(files["predictions"], float_precision="round_trip"))
    pd.testing.assert_frame_equal(ranked[native.columns], native)
    return ranked["roc_score"], files["predictions"], record["default_metrics"]["roc_auc"]


def load_reference_panel(root: Path, run) -> ReferencePanel:
    """Compare the newly completed E05 folds with unchanged native E01/E02 predictions."""
    summary = read_json(run.output / "metrics/execution_summary.json")
    if summary != {"planned": 10, "completed": 10, "failures": []}:
        raise ValueError("The complete E05 matrix is required for the matched diagnostic.")
    cohort = by_scene_key(run.frame)
    definition = DEFINITIONS["T02-A"]
    truth = definition.encode(cohort[TARGET]).cat.codes.to_numpy()
    participants, _ = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)
    predictions, performance, classes, sources = {}, [], [], []
    # The original and offline questionnaire copies can occupy different paths.
    # Their SHA-256 and all other audit fields must still agree.
    source_content = {key: value for key, value in run.provenance["actual_valence_source"].items()
                      if key != "questionnaire_file"}
    for item in run.experiments:
        sensor = item.representation
        actual_paths, actual_config, actual = _verified_record(run.output, item.identifier)
        archived_content = {key: value for key, value in actual_config["actual_valence_source"].items()
                            if key != "questionnaire_file"}
        if (
            archived_content != source_content
            or actual_config["dataset_sha256"] != run.provenance["dataset_sha256"]
            or actual_config["split_sha256"] != run.provenance["split_sha256"]
            or actual_config["actual_valence_code_sha256"] != run.provenance["actual_valence_code_sha256"]
            or actual_config["candidate_parameters"] != list(item.candidates)
            or actual_config["matched_e02_fingerprints"] != run.provenance["matched_e02_fingerprints"]
        ):
            raise ValueError("The E05 output does not match the verified data and configuration.")
        native = pd.read_csv(actual_paths["predictions"], float_precision="round_trip")
        details = read_json(actual_paths["training_metadata"])["folds"]
        right_id = item.identifier.replace(f"_{sensor}_", f"_{sensor}-V_", 1)
        e01 = matched_reference(root, "E01", item.identifier)
        e02 = matched_reference(root, "E02", right_id)
        for directory, paths in ((e01[0], e01[1]), (e02[0], e02[1])):
            verify_target_match(directory, paths["predictions"].stem, native, details)
        archived = (
            ("E01", item.identifier, e01[1], e01[3]),
            ("E02", right_id, e02[1], e02[3]),
            ("E05", item.identifier, actual_paths, actual),
        )
        for arm, identifier, paths, reference in archived:
            rows = pd.read_csv(paths["predictions"], float_precision="round_trip")
            verify_predictions(run.frame, rows, run.folds)
            keyed = by_scene_key(rows)
            np.testing.assert_array_equal(keyed["encoded_target"], truth)
            score_path = paths["predictions"]
            score_col = "probability_class_1"
            expected_auc = reference["metrics"]["roc_auc"]
            if item.model == "rbf_svm":
                score_col = "roc_score"
                if arm in {"E01", "E02"}:
                    scores, score_path, expected_auc = _archived_rank_scores(root, arm, identifier, reference, keyed)
                else:
                    scores = keyed[score_col]
            else:
                scores = keyed[score_col]
            if not scores.between(0, 1).all() or not keyed["prediction"].isin([0, 1]).all():
                raise ValueError("The reference contains invalid decisions or ROC scores.")
            key = (arm, item.model, sensor)
            predictions[key] = (keyed["prediction"].to_numpy(), scores.to_numpy())
            metrics = evaluate("binary", truth, predictions[key][0], CLASS_ORDER, predictions[key][1])
            np.testing.assert_allclose(metrics["roc_auc"], expected_auc, atol=1e-12, rtol=0)
            for metric in ("balanced_accuracy", "accuracy", "macro_f1", "per_class", "confusion_matrix"):
                if metrics[metric] != reference["metrics"][metric]:
                    raise ValueError(f"The re-read default predictions changed {metric} in {arm}.")
            identity = {
                "experiment": arm, "configuration_id": identifier, "model": item.model,
                "sensor_features": sensor, "model_label": reference["model_label"], "observations": len(keyed),
                "participants": int(cohort.index.get_level_values(KEYS[0]).nunique()),
            }
            performance.append({
                **identity, **{metric: metrics[metric] for metric in ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc")},
                **{f"{label.lower()}_{metric}": metrics["per_class"][label][metric]
                   for label in CLASS_ORDER for metric in ("precision", "recall")},
                "auc_score_scale": "training_percentile" if item.model == "rbf_svm" else "high_probability",
            })
            classes.extend({**identity, "class": name, **metric} for name, metric in metrics["per_class"].items())
            sources.append({
                **identity, "configuration_fingerprint": reference["configuration_fingerprint"],
                "native_predictions_file": paths["predictions"].relative_to(root).as_posix(),
                "native_predictions_sha256": reference["artifact_sha256"]["predictions"],
                "auc_scores_file": score_path.relative_to(root).as_posix(),
                "auc_scores_sha256": file_sha256(score_path), "auc_score_column": score_col,
            })
    return ReferencePanel(truth, participants, pd.DataFrame(performance), pd.DataFrame(classes), predictions, sources)


def _matched_metrics(panel):
    by_arm = panel.metrics.set_index(["experiment", "model", "sensor_features"]).sort_index()
    rows = []
    for label in COMPARISONS:
        after, before = label.split(" − ")
        first, second = by_arm.xs(before), by_arm.xs(after)
        pd.testing.assert_index_equal(first.index, second.index)
        for key in first.index:
            left, right = first.loc[key], second.loc[key]
            rows.append({
                "comparison": label, "model": key[0], "sensor_features": key[1],
                "before_configuration_id": left["configuration_id"], "after_configuration_id": right["configuration_id"],
                **{f"{metric}_change_pp": 100 * (right[metric] - left[metric]) for metric in REPORT_METRICS},
            })
    return pd.DataFrame(rows)


def _metric_figure(panel):
    figure, axis = new_figure("Balanced accuracy · matched Valence references", kind="horizontal")
    scores = panel.metrics.pivot(index=["model_label", "sensor_features"], columns="experiment", values="balanced_accuracy")
    coordinates = np.arange(len(scores))
    axis.hlines(coordinates, scores.min(axis=1) * 100, scores.max(axis=1) * 100, color=GRID, linewidth=1)
    for offset, (arm, marker) in enumerate(zip(LABELS, ("o", "s", "D"))):
        axis.scatter(100 * scores[arm], coordinates + (offset - 1) * .19,
                     color=COLOURS[arm], marker=marker, s=34, zorder=3, label=f"{arm} · {LABELS[arm]}")
    axis.axvline(50, **REFERENCE_LINE, label="50% reference")
    axis.set_yticks(coordinates, [f"{model} · {sensor}" for model, sensor in scores.index])
    extent = [min(45, 100 * scores.min().min() - 1), max(62, 100 * scores.max().max() + 1)]
    axis.set(xlabel="Balanced accuracy (%)", xlim=extent, ylim=(len(scores) - .5, -.5))
    axis.grid(axis="x")
    figure.set_figheight(5.6)
    figure.legend(loc="outside lower center", ncols=2)
    return figure


def _figures(panel):
    yield "figure_01_matched_balanced_accuracy", None, _metric_figure(panel)
    roc_tables = []
    for index, arm in enumerate(ARMS, start=2):
        predicted, score = panel.predictions[(arm, "logistic", "FS01")]
        counts = pd.crosstab(np.asarray(CLASS_ORDER)[panel.truth.astype(int)], np.asarray(CLASS_ORDER)[predicted.astype(int)])
        counts = counts.reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0).rename_axis(
            index="actual_class", columns="predicted_class",
        ).stack().rename("count").reset_index()
        counts["percent"] = 100 * counts["count"] / counts.groupby("actual_class")["count"].transform("sum")
        yield (f"figure_{index:02d}_fs01_logistic_{arm.lower()}_confusion", counts,
               _confusion_figure(counts, f"{arm} · FS01 logistic"))
        fpr, tpr, _ = roc_curve(panel.truth == 0, 1 - score)
        auc = panel.metrics.loc[panel.metrics["experiment"].eq(arm) & panel.metrics["model"].eq("logistic")
                                & panel.metrics["sensor_features"].eq("FS01"), "roc_auc"].iat[0]
        roc_tables.append(pd.DataFrame({"experiment": arm, "false_positive_rate": fpr,
                                        "true_positive_rate": tpr, "roc_auc": auc}))
    figure, axis = new_figure("FS01 logistic · ROC by Valence input", kind="scatter")
    axis.plot([0, 1], [0, 1], **REFERENCE_LINE)
    for (arm, table), style in zip(zip(ARMS, roc_tables), ("-", "--", ":")):
        value = table["roc_auc"].iat[0]
        axis.plot(table["false_positive_rate"], table["true_positive_rate"], color=COLOURS[arm],
                  linestyle=style, linewidth=2, label=f"{arm} ({value:.3f})")
    axis.set(xlabel="False-positive rate for Low", ylabel="True-positive rate for Low",
             xlim=(-.02, 1.02), ylim=(-.02, 1.02), aspect="equal")
    axis.legend(loc="lower right")
    yield "figure_05_fs01_logistic_roc", pd.concat(roc_tables, ignore_index=True), figure


def save_reference_report(root: Path, panel: ReferencePanel):
    """Save the descriptive comparisons and the five fixed diagnostics in Notebook 08."""
    output = root / "outputs/08_three_stage_model"
    tables = output / "tables/actual_valence_reference"
    write_csv(tables / "reference_performance.csv", panel.metrics)
    write_csv(tables / "reference_per_class.csv", panel.per_class)
    differences = _matched_metrics(panel)
    write_csv(tables / "matched_reference_differences_pp.csv", differences)
    figures = []
    for name, data, figure in _figures(panel):
        if data is not None:
            write_csv(tables / f"{name}.csv", data)
        save_figure(figure, output / "figures/actual_valence_reference", name)
        plt.close(figure)
        figures.append(figure)
    return differences, figures


def run_reference_bootstrap(root: Path, panel: ReferencePanel):
    """Reuse the participant bootstrap estimator with the three fixed E05 contrasts."""
    n = np.unique(panel.participant_codes).size
    weights = participant_weights(n, BOOTSTRAP_ITERATIONS, BOOTSTRAP_SEED)
    valid = _valid_draws(panel.truth, panel.participant_codes, weights)
    if not valid[0] or not valid[1:].any():
        raise ValueError("The original data and at least one bootstrap draw must contain both classes.")
    estimates = {
        key: bootstrap_metrics(panel.truth, pred, score, panel.participant_codes, weights, valid)
        for key, (pred, score) in panel.predictions.items()
    }
    metadata = panel.metrics.set_index(["experiment", "model", "sensor_features"], verify_integrity=True)
    for key, values in estimates.items():
        np.testing.assert_allclose(values[0], metadata.loc[key, list(BOOTSTRAP_METRICS)].astype(float),
                                   rtol=0, atol=1e-12)
    detail, summary = [], []
    samples = {"bootstrap_draw": np.arange(1, BOOTSTRAP_ITERATIONS + 1), "has_both_classes": valid[1:]}
    for label in COMPARISONS:
        after, before = label.split(" − ")
        differences = []
        for model, sensor in metadata.xs(before).index:
            first, second = (before, model, sensor), (after, model, sensor)
            change = 100 * (estimates[second] - estimates[first])
            differences.append(change)
            detail.extend(_interval_rows(change, {
                "comparison": label, "model": model, "sensor_features": sensor,
                "before_configuration_id": metadata.loc[first, "configuration_id"],
                "after_configuration_id": metadata.loc[second, "configuration_id"],
            }, valid))
        median = np.full_like(differences[0], np.nan)
        median[valid] = np.median(np.asarray(differences)[:, valid, :], axis=0)
        summary.extend(_interval_rows(median, {"comparison": label, "matched_configurations": len(differences)}, valid))
        for index, metric in enumerate(BOOTSTRAP_METRICS):
            samples[f"{label} | {metric}"] = median[1:, index]
    table = pd.DataFrame(summary)
    output = root / "outputs/09_results_analysis"
    directory = output / "tables/actual_valence_reference"
    write_csv(directory / "reference_bootstrap_summary.csv", table)
    write_csv(directory / "reference_bootstrap_configuration_intervals.csv", pd.DataFrame(detail))
    write_csv(directory / "reference_bootstrap_median_draws.csv", pd.DataFrame(samples))
    provenance = {
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS, "seed": BOOTSTRAP_SEED,
        "valid_draws": int(valid[1:].sum()), "excluded_draws_missing_class": int((~valid[1:]).sum()),
        "n_participants": n, "original_observations": len(panel.truth), "matched_configuration_pairs": len(detail) // 3,
        "bootstrap_weights_sha256": sha256(weights[1:].astype("<i8").tobytes()).hexdigest(),
        "method": "Paired participant bootstrap, pointwise 95% percentile intervals conditional on fixed predictions",
        "incomplete_class_policy": "Exclude the same incomplete draws from all metrics and contrasts",
        "repository_base_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                                  capture_output=True, text=True, check=False).stdout.strip() or None,
        "software_versions": software_versions(), "analysis_code_sha256": file_sha256(Path(__file__)),
        "sources": panel.sources,
    }
    write_json(output / "metadata/actual_valence_reference/bootstrap_provenance.json", provenance)
    return table, {key: value for key, value in provenance.items() if key != "sources"}
