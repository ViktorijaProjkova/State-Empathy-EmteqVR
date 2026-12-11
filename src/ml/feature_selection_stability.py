"""Paired participant bootstrap for the frozen F0–F2 prediction archive."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import yaml

from ..plotting import MODEL_COMPARISON_COLORS, PRIMARY, REFERENCE_LINE, new_figure, save_figure
from .data import KEYS, TARGET, by_scene_key, file_sha256
from .io import artifact_paths, completed_metrics, fingerprint, read_json, software_versions, write_csv, write_json
from .splits import load_split_manifest
from .targets import TARGET_DEFINITIONS

ARMS = {"E01": "07_baseline_models", "E02": "08_three_stage_model"}
STRATEGIES = ("F0", "F1", "F2")
SENSOR_SETS = ("FS01", "FS02")
METRICS = {"balanced_accuracy": "Balanced accuracy", "roc_auc": "ROC AUC", "macro_f1": "Macro F1"}
SUMMARY_COLOURS = {**MODEL_COMPARISON_COLORS, "E02 − E01": PRIMARY}
BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class MatchedPair:
    """Name both frozen configurations and their matched design."""

    group: str
    comparison: str
    model: str
    sensor_features: str
    before: tuple[str, str, str, str]
    after: tuple[str, str, str, str]


def _verified_record(directory: Path, name: str):
    paths = artifact_paths(directory, name)
    configuration = read_json(paths["configuration"])
    signature = configuration.pop("configuration_fingerprint")
    record = completed_metrics(paths, signature)
    if record is None or fingerprint(configuration) != signature:
        raise ValueError(f"Archive validation failed for {name} in {directory}.")
    return paths, configuration, record


def _input_panel(root: Path):
    """Read and verify the 60 protocol-matched archived prediction sets without fitting."""
    baseline_plan = root / "configs/class_balancing_experiments.yaml"
    algorithms = yaml.safe_load(baseline_plan.read_text(encoding="utf-8"))["algorithms"]
    cohort_path = root / "data/state_empathy_dataset.csv"
    dataset_hash = file_sha256(cohort_path)
    cohort = pd.read_csv(cohort_path, usecols=[*KEYS, TARGET])
    cohort_keys = by_scene_key(cohort)
    participants = cohort_keys.index.get_level_values(KEYS[0])
    if len(cohort) != 384 or participants.nunique() != 96:
        raise ValueError("Expected 96 participants with 384 held-out scene rows.")
    split_path = root / "outputs/07_baseline_models/splits/nested_participant_splits.json"
    folds = load_split_manifest(split_path, cohort, dataset_hash)
    split_hash = file_sha256(split_path)
    participant_folds = {fold.outer.held_out[0]: fold.outer.name for fold in folds}
    expected_folds = cohort_keys.index.get_level_values(KEYS[0]).map(participant_folds).to_numpy()
    definition = next(item for item in TARGET_DEFINITIONS if item.identifier == "T02-A")
    truth = definition.encode(cohort_keys[TARGET]).cat.codes.to_numpy()
    if np.bincount(truth).tolist() != [100, 284]:
        raise ValueError("The archived cohort must contain 100 Low and 284 High observations.")

    panel, sources, expected_metrics = {}, [], {}
    for arm, notebook in ARMS.items():
        output = root / "outputs" / notebook
        records = pd.read_csv(output / "tables/feature_selection/feature_selection_performance.csv",
                              float_precision="round_trip")
        keys = ["feature_strategy", "model", "sensor_features"]
        index = records.set_index(keys, verify_integrity=True)
        expected = pd.MultiIndex.from_product([STRATEGIES, algorithms, SENSOR_SETS], names=keys)
        if set(index.index) != set(expected) or not records["experiment"].eq(arm).all():
            raise ValueError(f"{arm} does not contain the same 30 frozen feature selection configurations.")
        for (strategy, model, sensor), row in index.reindex(expected).iterrows():
            phase = "class_balancing" if strategy == "F0" else "feature_selection"
            source = output / "experiments" / phase / arm
            name = row["configuration_id"]
            files, configuration, record = _verified_record(source, name)
            provenance = configuration if strategy == "F0" else configuration["data_provenance"]
            representation = sensor if arm == "E01" else f"{sensor}-V"
            if (
                configuration["experiment"] != arm or configuration["target"] != "T02-A"
                or configuration["balancing"] != "random_oversampling" or configuration["model"] != model
                or configuration["representation"] != representation or provenance["dataset_sha256"] != dataset_hash
                or provenance["split_sha256"] != split_hash
                or (strategy != "F0" and (configuration["feature_strategy"] != strategy
                                         or configuration["decision_threshold"] != "default"))
            ):
                raise ValueError(f"Configuration differs from the matched protocol for {name}.")

            prediction = by_scene_key(pd.read_csv(files["predictions"], float_precision="round_trip"))
            pd.testing.assert_index_equal(prediction.index, cohort_keys.index)
            pd.testing.assert_series_equal(prediction[TARGET], cohort_keys[TARGET])
            np.testing.assert_array_equal(prediction["outer_fold"], expected_folds)
            np.testing.assert_array_equal(prediction["encoded_target"], truth)

            score_path = files["predictions"]
            score_column = "roc_score" if strategy != "F0" else "probability_class_1"
            if strategy == "F0" and model == "rbf_svm":
                # The Phase 2 archive contains the matched, training-relative
                # ranking. Use only its score column, with the native F0 decisions.
                directory = output / "experiments/threshold_optimisation" / arm
                rank_files, rank_config, _ = _verified_record(directory, name)
                if (
                    rank_config["source_configuration_fingerprint"] != record["configuration_fingerprint"]
                    or rank_config["roc_score_method"] != "svm_original_training_empirical_percentile"
                ):
                    raise ValueError(f"Archived SVM score provenance differs for {name}.")
                ranked = by_scene_key(pd.read_csv(rank_files["predictions"], float_precision="round_trip"))
                pd.testing.assert_frame_equal(ranked[prediction.columns], prediction)
                score = ranked["roc_score"]
                score_path = rank_files["predictions"]
                score_column = "roc_score"
            else:
                score = prediction[score_column]
            if not prediction["prediction"].isin([0, 1]).all() or not score.between(0, 1).all():
                raise ValueError(f"Invalid archived class decisions or ranking scores for {name}.")
            key = (arm, strategy, model, sensor)
            panel[key] = (prediction["prediction"].to_numpy(), score.to_numpy())
            expected_metrics[key] = row[list(METRICS)].to_numpy(dtype=float)
            sources.append({
                "experiment": arm, "feature_strategy": strategy, "model": model, "sensor_features": sensor,
                "configuration_id": name, "configuration_fingerprint": record["configuration_fingerprint"],
                "predictions_file": str(files["predictions"].relative_to(root)),
                "predictions_sha256": record["artifact_sha256"]["predictions"],
                "auc_scores_file": str(score_path.relative_to(root)), "auc_scores_sha256": file_sha256(score_path),
                "auc_score_column": score_column, "auc_score_type": (
                    "within_fit_svm_training_percentile" if model == "rbf_svm" else "high_class_probability"
                ),
            })
    group_codes, participant_order = pd.factorize(participants, sort=True)
    info = {
        "dataset_sha256": dataset_hash, "split_manifest_sha256": split_hash,
        "n_configurations": len(panel), "n_participants": len(participant_order), "n_scenes": len(cohort),
        "scenes_per_participant": 4, "class_counts": {"Low": 100, "High": 284},
        "participant_sort_order_sha256": fingerprint({"ordered_participants": participant_order.tolist()}),
    }
    return truth, group_codes, algorithms, panel, expected_metrics, sources, info


def participant_weights(n_participants: int, iterations: int, seed: int) -> np.ndarray:
    """Draw participant multiplicities once, with the observed sample at row zero."""
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, n_participants, size=(iterations, n_participants))
    weights = np.zeros((iterations + 1, n_participants), dtype=np.int64)
    weights[0] = 1
    np.add.at(weights[1:], (np.arange(iterations)[:, None], draws), 1)
    return weights


def _valid_draws(truth, group_codes, weights):
    class_counts = np.zeros((weights.shape[1], 2), dtype=np.int64)
    np.add.at(class_counts, (group_codes, truth), 1)
    return (weights @ class_counts > 0).all(axis=1)


def _weighted_auc(truth, scores, observation_weights):
    """Compute exact weighted pairwise AUC with half credit for score ties."""
    order = np.argsort(scores, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    labels = truth[order]
    sorted_weights = observation_weights[:, order]
    positive = np.add.reduceat(sorted_weights * labels, boundaries, axis=1)
    negative = np.add.reduceat(sorted_weights * (1 - labels), boundaries, axis=1)
    negatives_below = np.cumsum(negative, axis=1) - negative
    concordance_doubled = (positive * (2 * negatives_below + negative)).sum(axis=1)
    return concordance_doubled / (2 * positive.sum(axis=1) * negative.sum(axis=1))


def bootstrap_metrics(truth, predicted, scores, group_codes, weights, valid):
    """Recompute pooled metrics on each valid cluster-resampled prediction set."""
    grouped = np.zeros((weights.shape[1], 4), dtype=np.int64)
    np.add.at(grouped, (group_codes, 2 * truth + predicted), 1)
    tn, fp, fn, tp = (weights[valid] @ grouped).T
    accuracy = (tn / (tn + fp) + tp / (tp + fn)) / 2
    macro_f1 = (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn)) / 2
    auc = _weighted_auc(truth, scores, weights[valid][:, group_codes])
    result = np.full((len(weights), len(METRICS)), np.nan, dtype=float)
    result[valid] = np.column_stack((accuracy, auc, macro_f1))
    return result


def _pairs(algorithms):
    for model in algorithms:
        for sensor in SENSOR_SETS:
            for arm in ARMS:
                for after, before in (("F1", "F0"), ("F2", "F0"), ("F2", "F1")):
                    yield MatchedPair(arm, f"{after} − {before}", model, sensor,
                                      (arm, before, model, sensor), (arm, after, model, sensor))
            for strategy in STRATEGIES:
                yield MatchedPair("E02 − E01", strategy, model, sensor,
                                  ("E01", strategy, model, sensor), ("E02", strategy, model, sensor))


def _interval_rows(values, metadata, valid):
    for index, metric in enumerate(METRICS):
        draws = values[1:, index][valid[1:]]
        limits = np.quantile(draws, [.025, .975])
        yield {**metadata, "metric": metric, "difference_pp": values[0, index],
               "ci_lower_pp": limits[0], "ci_upper_pp": limits[1], "valid_bootstrap_draws": len(draws)}


def run_stability(root: Path):
    """Compute and save all matched intervals and the nine fixed-panel summaries."""
    truth, groups, algorithms, panel, expected, sources, provenance = _input_panel(root)
    iterations = BOOTSTRAP_ITERATIONS
    seed = BOOTSTRAP_SEED
    weights = participant_weights(provenance["n_participants"], iterations, seed)
    valid = _valid_draws(truth, groups, weights)
    if not valid[0] or not valid[1:].any():
        raise ValueError("The original data and at least one bootstrap draw must have both classes.")
    estimates = {}
    for key, (prediction, score) in panel.items():
        estimates[key] = bootstrap_metrics(truth, prediction, score, groups, weights, valid)
        np.testing.assert_allclose(estimates[key][0], expected[key], atol=1e-12, rtol=0)

    detail, grouped = [], defaultdict(list)
    source_ids = {(s["experiment"], s["feature_strategy"], s["model"], s["sensor_features"]):
                  s["configuration_id"] for s in sources}
    for pair in _pairs(algorithms):
        differences = 100 * (estimates[pair.after] - estimates[pair.before])
        metadata = {
            "group": pair.group, "comparison": pair.comparison, "model": pair.model,
            "sensor_features": pair.sensor_features, "before_arm": pair.before[0], "after_arm": pair.after[0],
            "before_configuration_id": source_ids[pair.before], "after_configuration_id": source_ids[pair.after],
        }
        for index, row in enumerate(_interval_rows(differences, metadata, valid)):
            detail.append({**row, "before_metric_pct": 100 * estimates[pair.before][0, index],
                           "after_metric_pct": 100 * estimates[pair.after][0, index]})
        grouped[(pair.group, pair.comparison)].append(differences)

    summary, aggregate_draws = [], {"bootstrap_draw": np.arange(1, iterations + 1), "has_both_classes": valid[1:]}
    for (group, comparison), values in grouped.items():
        median = np.full_like(values[0], np.nan)
        median[valid] = np.median(np.asarray(values)[:, valid, :], axis=0)
        summary.extend(_interval_rows(median, {"group": group, "comparison": comparison,
                                              "matched_configurations": len(values)}, valid))
        for index, metric in enumerate(METRICS):
            aggregate_draws[f"{group} | {comparison} | {metric}"] = median[1:, index]
    summary = pd.DataFrame(summary)
    detail = pd.DataFrame(detail)
    provenance.update({
        "matched_configuration_pairs": len(detail) // len(METRICS), "bootstrap_iterations": iterations,
        "random_seed": seed, "rng": "NumPy default_rng (PCG64)", "confidence_interval": "95% percentile",
        "unit": "participant, with all four scene observations", "valid_draws": int(valid[1:].sum()),
        "excluded_draws_missing_class": int((~valid[1:]).sum()),
        "incomplete_class_policy": "Exclude the same incomplete draws from all metrics and contrasts.",
        "summary_estimator": "Median of ten matched differences recomputed inside every draw.",
        "bootstrap_weights_sha256": sha256(weights[1:].astype("<i8").tobytes()).hexdigest(),
        "software_versions": software_versions(), "analysis_code_sha256": file_sha256(Path(__file__)),
        "repository_base_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False,
        ).stdout.strip() or None,
        "sources": sources,
    })
    output = root / "outputs/09_results_analysis"
    write_csv(output / "tables/matched_configuration_intervals.csv", detail)
    write_csv(output / "tables/paired_performance_summary.csv", summary)
    write_csv(output / "tables/median_bootstrap_draws.csv", pd.DataFrame(aggregate_draws))
    write_json(output / "metadata/participant_bootstrap_provenance.json", provenance)
    return summary, {key: value for key, value in provenance.items() if key != "sources"}


def forest_plot(summary: pd.DataFrame, metric: str, directory: Path):
    """Export the nine matched median differences for one performance metric."""
    values = summary.loc[summary["metric"].eq(metric)]
    figure, axis = new_figure(f"{METRICS[metric]} · paired differences", kind="horizontal")
    figure.set_figheight(5.5)
    axis.axvline(0, **REFERENCE_LINE)
    y = np.arange(len(values)) + .6 * (np.arange(len(values)) // 3)
    for position, row in zip(y, values.itertuples(index=False)):
        colour = SUMMARY_COLOURS[row.group]
        axis.hlines(position, row.ci_lower_pp, row.ci_upper_pp, colour, linewidth=1.8)
        axis.plot(row.difference_pp, position, marker="o", color=colour, markersize=5)
    labels = [f"{row.group} · {row.comparison}" for row in values.itertuples(index=False)]
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Median paired difference (percentage points), 95% bootstrap CI")
    limit = max(abs(values["ci_lower_pp"].min()), abs(values["ci_upper_pp"].max())) * 1.13
    axis.set_xlim(-limit, limit)
    axis.grid(axis="x")
    save_figure(figure, directory, f"forest_{metric}")
    return figure
