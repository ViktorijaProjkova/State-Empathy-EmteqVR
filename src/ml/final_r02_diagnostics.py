"""Numerical evaluation and retrospective error tables for the frozen R02 release."""

import numpy as np
import pandas as pd

from ..scene_mapping import SCENE_MAPPING
from .data import KEYS, TARGET, by_scene_key
from .evaluation import evaluate
from .feature_selection_stability import _valid_draws, _weighted_auc, participant_weights
from .final_r02_evaluation import ARMS, FINAL_OUTPUT
from .io import fingerprint, read_json
from .joint_optimisation import DEFINITION
from .training import verify_predictions

MODALITIES = {"facial_activation": "Facial activation", "emg_activation": "Facial EMG",
              "expression": "Facial expression", "breathing": "Breathing", "hrv": "HRV"}
SIGNALS = {
    "breathingrate_breathingrate": "Breathing rate",
    "breathingrate_imu_motionintensity": "Breathing-stream motion intensity",
    "emgactivation_emg_amplitude_zygo_weighted": "Zygomaticus EMG",
    "emgactivation_emg_amplitude_orbi_weighted": "Orbicularis EMG",
    "emgactivation_emg_amplitude_front_weighted": "Frontalis EMG",
    "emgactivation_emg_amplitude_corr_weighted": "Corrugator EMG",
    "expression_expression_intensity": "Expression intensity",
    "expression_neutral_intensity": "Neutral intensity",
    "facialactivation_facialactivation": "Facial activation",
    "hrv_hrv_mean_hr": "Window-level mean heart rate",
    "hrv_hrv_rr": "RR interval",
    "hrv_hrv_sdnn": "SDNN",
    "hrv_hrv_sdsd": "SDSD",
    "hrv_hrv_rmssd": "RMSSD",
    "hrv_imu_motionintensity": "HRV-stream motion intensity",
    "expression_smile_intensity": "Smile intensity",
    "expression_eyebrow_raise_intensity": "Eyebrow raise intensity",
    "expression_frown_intensity": "Frown intensity",
}
CLASS_METRICS = ("precision", "recall", "f1")
METRICS = (
    "balanced_accuracy", "accuracy", "macro_precision", "macro_recall", "macro_f1", "roc_auc",
    *(f"{label}_{metric}" for label in ("low", "high") for metric in CLASS_METRICS),
)
BOOTSTRAP_DRAWS = 5000
SEED = 42


def display_feature(name):
    stem, statistic = name.rsplit("_", 1)
    return f"{SIGNALS[stem]} ({statistic})"


def performance_row(truth, labels, scores=None):
    result = evaluate("binary", truth, labels, DEFINITION.classes, scores)
    per = result["per_class"]
    return {
        **{key: result[key] for key in ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc")},
        "macro_precision": float(np.mean([p["precision"] for p in per.values()])),
        "macro_recall": result["balanced_accuracy"],
        **{f"{label.lower()}_{key}": value for label, row in per.items() for key, value in row.items()},
    }, np.asarray(result["confusion_matrix"])


def _divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


def bootstrap_performance(truth, predictions, groups, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Return arm-level and matched intervals using common whole-participant draws."""
    n_people = len(np.unique(groups))
    weights = participant_weights(n_people, draws, seed)
    kept = weights[_valid_draws(truth, groups, weights)]
    estimated = {}
    for arm, pred in predictions.items():
        grouped = np.zeros((n_people, 4), dtype=np.int64)
        np.add.at(grouped, (groups, 2 * truth + pred["prediction"].to_numpy()), 1)
        tn, fp, fn, tp = (kept @ grouped).T
        low_recall, high_recall = tn / (tn + fp), tp / (tp + fn)
        low_precision, high_precision = _divide(tn, tn + fn), _divide(tp, tp + fp)
        low_f1, high_f1 = (2 * tn / (2 * tn + fp + fn)), (2 * tp / (2 * tp + fp + fn))
        ba = (low_recall + high_recall) / 2
        estimated[arm] = np.column_stack((
            ba, (tn + tp) / (tn + fp + fn + tp), (low_precision + high_precision) / 2,
            ba, (low_f1 + high_f1) / 2,
            _weighted_auc(truth, pred["roc_score"].to_numpy(), kept[:, groups]),
            low_precision, low_recall, low_f1, high_precision, high_recall, high_f1,
        ))
    estimated["E02 − E01"] = estimated["E02"] - estimated["E01"]
    rows = []
    for comparison, values in estimated.items():
        limits = np.quantile(values[1:], [.025, .975], axis=0)
        for i, metric in enumerate(METRICS):
            rows.append({"comparison": comparison, "metric": metric, "estimate": values[0, i],
                         "ci_lower": limits[0, i], "ci_upper": limits[1, i],
                         "draws": len(values) - 1, "seed": seed})
    return pd.DataFrame(rows)


def _final_feature_tables(root, spec):
    source = root / FINAL_OUTPUT / "tables"
    raw = pd.read_csv(source / "candidate_sensor_manifest.csv")
    retained = []
    for arm in ARMS:
        selected = spec["refits"][arm]["features"]
        cols = pd.DataFrame(selected["retained_sensor_features"])
        cols["display_name"] = cols["feature"].map(display_feature)
        cols["classifier_position"] = cols["feature"].map({c: i for i, c in enumerate(selected["final_classifier_inputs"], 1)})
        cols["arm"] = arm
        retained.append(cols[["arm", "classifier_position", "feature", "display_name", "modality", "statistic",
                              "units", "aggregation", "source_stream", "source_channel"]])
    inventory = pd.concat(retained, ignore_index=True)
    counts = inventory.groupby(["arm", "modality"], as_index=False).size()
    if len(raw) != 72 or int(raw.fs01.sum()) != 36 or any(
        counts.loc[counts.arm.eq(arm)].set_index("modality")["size"].to_dict()
        != spec["refits"][arm]["features"]["retained_sensor_counts_by_modality"] for arm in ARMS
    ):
        raise ValueError("Retained features differ from the frozen representation.")
    features = pd.DataFrame([
        ("Stage 3 shared API", "Original sensor summaries", 36, "All five modalities"),
        ("Stage 3 evaluation", "FS01", 36, "Original minima and maxima"),
        ("Stage 3 evaluation", "FS02", 72, "Original extrema with dependent midranges and ranges"),
        ("Stage 3 deployment (each arm)", "Retained FS01 sensor columns", 23, "Correlation-filtered early fusion"),
        ("Stage 3 deployment E02", "Additional binary Valence", 1, "Last classifier position; 24 total inputs"),
        ("Stages 1–2 frozen Valence", "Original raw inputs", 36, "Separate upstream schema"),
        ("Stages 1–2 frozen Valence", "Engineered modality features", 72, "Includes extrema midranges and ranges before fitted filters"),
    ], columns=["stage", "feature_representation", "column_count", "role"])
    return inventory, counts, features


def diagnostic_tables(root, spec, frame, predictions, folds):
    cohort = by_scene_key(frame)
    truth = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    groups = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)[0]
    scenes = cohort.index.get_level_values(KEYS[1]).to_numpy()
    metrics, confusion, scene_rows = [], [], []
    for arm in ARMS:
        pred = predictions[arm]
        verify_predictions(frame, pred.reset_index(), folds)
        np.testing.assert_array_equal(pred["encoded_target"], truth)
        row, counts = performance_row(truth, pred["prediction"].to_numpy(), pred["roc_score"].to_numpy())
        saved = next(item for item in spec["performance"] if item["arm"] == arm)
        np.testing.assert_allclose([row[key] for key in saved if key != "arm"],
                                   [value for key, value in saved.items() if key != "arm"], rtol=0, atol=1e-15)
        metrics.append({"arm": arm, **row})
        for i, actual in enumerate(DEFINITION.classes):
            for j, decision in enumerate(DEFINITION.classes):
                confusion.append({"arm": arm, "actual": actual, "prediction": decision,
                                  "count": counts[i, j], "row_fraction": counts[i, j] / counts[i].sum()})
        for scene, title in SCENE_MAPPING.items():
            mask = scenes == scene
            result, _ = performance_row(truth[mask], pred["prediction"].to_numpy()[mask])
            scene_rows.append({"scene_index": scene, "scene": title, "arm": arm,
                               **{name: result[name] for name in ("low_support", "high_support", "balanced_accuracy",
                                                                 "accuracy", "low_recall", "high_recall")}})
    comparisons = bootstrap_performance(truth, predictions, groups)
    frozen_comparison = next(row for row in spec["paired_balanced_accuracy"] if row["comparison"] == "E02 − E01")
    observed = comparisons.query("comparison == 'E02 − E01' and metric == 'balanced_accuracy'").iloc[0]
    np.testing.assert_allclose(100 * observed[["estimate", "ci_lower", "ci_upper"]].to_numpy(dtype=float),
                               [frozen_comparison[key] for key in ("difference_pp", "ci_lower_pp", "ci_upper_pp")],
                               rtol=0, atol=1e-12)
    correct = pd.DataFrame({arm: predictions[arm]["prediction"].eq(truth) for arm in ARMS})
    outcome = correct.assign(both_correct=correct["E01"] & correct["E02"],
                             both_incorrect=~correct["E01"] & ~correct["E02"],
                             corrected=~correct["E01"] & correct["E02"],
                             introduced=correct["E01"] & ~correct["E02"])
    changes = outcome[["corrected", "introduced", "both_correct", "both_incorrect"]].sum().rename_axis("outcome").rename("scenes").reset_index()
    participant = correct.groupby(level=KEYS[0]).sum()
    delta = participant["E02"] - participant["E01"]
    participant_distribution = delta.value_counts().reindex(range(-4, 5), fill_value=0).rename_axis("change_correct_scenes").rename("participants").reset_index()
    participants = pd.DataFrame({"outcome": ["Improved", "Unchanged", "Worsened"],
                                 "participants": [delta.gt(0).sum(), delta.eq(0).sum(), delta.lt(0).sum()]})
    errors = (~correct).rename(columns={arm: f"{arm}_error" for arm in ARMS}).assign(
        score=cohort[TARGET], encoded_target=truth)
    by_score = errors.groupby(["score", "encoded_target"], as_index=False).agg(
        scenes=("score", "size"), E01_errors=("E01_error", "sum"), E02_errors=("E02_error", "sum"),
        E01_error_rate=("E01_error", "mean"), E02_error_rate=("E02_error", "mean"))
    by_boundary = errors.assign(near_midpoint=errors["score"].between(1.7, 2.3)).groupby(
        ["encoded_target", "near_midpoint"], as_index=False).agg(
            scenes=("score", "size"), E01_error_rate=("E01_error", "mean"), E02_error_rate=("E02_error", "mean"))
    scene_perf = pd.DataFrame(scene_rows)
    scene_change = scene_perf.pivot(index=["scene_index", "scene"], columns="arm", values=["balanced_accuracy", "accuracy", "low_recall", "high_recall"])
    scene_change = (100 * (scene_change.xs("E02", level=1, axis=1) - scene_change.xs("E01", level=1, axis=1))).add_suffix("_difference_pp").reset_index()
    observations = by_scene_key(pd.read_csv(root / "data/video_level_valence_arousal_minmax.csv", usecols=[*KEYS, "target_valence"]))["target_valence"]
    upstream = by_scene_key(pd.concat([
        pd.read_csv(root / "valence_model/folds" / fold.outer.name / "test_predictions.csv", usecols=[*KEYS, "predicted_label"])
        for fold in folds
    ], ignore_index=True))["predicted_label"]
    if not upstream.index.equals(cohort.index) or not observations.index.equals(cohort.index):
        raise ValueError("Retrospective Valence diagnosis requires identical participant–scene coverage.")
    valid = observations.isin([0, 1, 3, 4])
    val_category = np.where(observations.eq(2), "Medium", "Out of scale or missing").astype(object)
    val_category[valid] = np.where(upstream[valid].eq(observations[valid].ge(3)), "Correct binary Valence", "Incorrect binary Valence")
    valence = errors.assign(status=val_category).groupby("status", as_index=False, sort=False).agg(
        scenes=("score", "size"), E01_error_rate=("E01_error", "mean"), E02_error_rate=("E02_error", "mean"))
    selected, modality_counts, feature_space = _final_feature_tables(root, spec)
    retention = pd.read_csv(root / FINAL_OUTPUT / "tables/feature_retention.csv")
    frequencies = pd.read_csv(root / FINAL_OUTPUT / "tables/selection_frequencies.csv")
    return {"performance": pd.DataFrame(metrics), "participant_bootstrap": comparisons,
            "confusion": pd.DataFrame(confusion), "retained_deployment_sensors": selected,
            "retained_counts_by_modality": modality_counts, "feature_space": feature_space,
            "outer_selection_frequencies": frequencies, "outer_feature_retention": retention,
            "valence_paired_outcomes": changes, "valence_participant_outcomes": participants,
            "valence_participant_change_distribution": participant_distribution,
            "scene_performance": scene_perf, "scene_differences": scene_change,
            "score_level_errors": by_score, "midpoint_errors": by_boundary, "upstream_valence_correctness": valence}
