"""Prepare the observed-Valence diagnostic arm from verified questionnaire data."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..scene_mapping import SCENE_MAPPING
from .data import KEYS, TARGET, by_scene_key, file_sha256, questionnaire_path
from .experiment_runner import DEFINITIONS, _configuration, prepare_run, run_experiments
from .feature_selection_stability import _verified_record
from .features import load_feature_manifest
from .io import read_json, write_csv, write_json
from .training import _fit_predict, _partition, verify_predictions

ACTUAL_VALENCE = "actual_self_reported_valence"
SCALE_REFERENCE = "https://doi.org/10.70314/is.2026.skui.74"
ARMS = {"E01": "07_baseline_models", "E02": "08_three_stage_model", "E05": "08_three_stage_model"}


def align_actual_valence(
    cohort: pd.DataFrame, questionnaire: pd.DataFrame, original: pd.DataFrame,
) -> tuple[np.ndarray, dict]:
    """Align recorded values by participant and scene, preserving all original scores."""
    if questionnaire["ID"].isna().any() or questionnaire["ID"].duplicated().any():
        raise ValueError("Questionnaire participant IDs must be complete and unique.")
    source = by_scene_key(original)
    prepared = by_scene_key(cohort)
    columns = ["video_set", "scene_name"]
    pd.testing.assert_frame_equal(source[columns], prepared[columns], check_exact=True)
    participants = prepared.index.get_level_values(KEYS[0]).unique()
    eligible = questionnaire.set_index("ID").loc[participants]
    ratings = pd.concat([
        pd.DataFrame({
            KEYS[0]: eligible.index, KEYS[1]: scene,
            "video_set": eligible["video"], ACTUAL_VALENCE: eligible[f"valence{scene}"],
        }) for scene in SCENE_MAPPING
    ], ignore_index=True)
    observed = by_scene_key(ratings)
    if observed[ACTUAL_VALENCE].isna().any():
        raise ValueError("A study participant-scene is missing its original Valence response.")
    pd.testing.assert_index_equal(observed.index, prepared.index)
    pd.testing.assert_series_equal(observed["video_set"], source["video_set"], check_exact=True, check_dtype=False)
    numeric = pd.to_numeric(observed[ACTUAL_VALENCE], errors="raise")
    pd.testing.assert_series_equal(numeric, source["target_valence"], check_names=False, check_dtype=False,
                                   check_exact=True)
    outside = numeric.loc[~numeric.isin(range(5))]
    if not outside.empty and outside.tolist() != [9]:
        raise ValueError("An undocumented out-of-scale Valence value differs from the verified source.")
    aligned = numeric.reindex(pd.MultiIndex.from_frame(cohort[KEYS])).to_numpy(dtype=float)
    evidence = {
        "observations": len(numeric), "participants": len(participants), "questionnaire_participant_rows": len(questionnaire),
        "missing_study_values": 0, "duplicate_questionnaire_ids": 0, "duplicate_participant_scene_keys": 0,
        "source_value_disagreements": 0, "documented_scale": list(range(5)), "scale_reference": SCALE_REFERENCE,
        "scale_reference_section": "3.2", "direction": "lower scores indicate greater pleasantness",
        "medium_value": 2, "medium_observations_retained": int(numeric.eq(2).sum()),
        "out_of_scale_count": len(outside), "out_of_scale_values": [int(value) for value in outside],
        "out_of_scale_policy": "retain_as_recorded", "validity_of_value_9": "unresolved",
        "value_counts": {str(int(value)): int(count) for value, count in numeric.value_counts().sort_index().items()},
    }
    return aligned, evidence


def _load_actual(root: Path, frame: pd.DataFrame):
    data = root / "data"
    questionnaire_file = questionnaire_path(data)
    original_file = data / "video_level_valence_arousal_minmax.csv"
    original_hash = file_sha256(original_file)
    export = read_json(root / "valence_model/metadata.json")
    if original_hash != export["input_dataset_sha256"]:
        raise ValueError("The original Valence dataset differs from the exported study version.")
    responses = pd.read_csv(questionnaire_file, usecols=["ID", "video", *(f"valence{i}" for i in SCENE_MAPPING)])
    original = pd.read_csv(original_file, usecols=[*KEYS, "video_set", "scene_name", "target_valence"])
    aligned, evidence = align_actual_valence(frame, responses, original)
    evidence.update({
        "questionnaire_file": questionnaire_file.relative_to(root).as_posix(),
        "questionnaire_sha256": file_sha256(questionnaire_file),
        "original_data_file": original_file.relative_to(root).as_posix(),
        "original_data_sha256": original_hash,
    })
    if (evidence["observations"], evidence["participants"], evidence["medium_observations_retained"],
        evidence["out_of_scale_values"]) != (384, 96, 82, [9]):
        raise ValueError("Actual Valence coverage differs from the frozen study cohort.")
    return aligned, evidence


def matched_reference(root: Path, arm: str, identifier: str):
    """Load a verified completed oversampling result without executing any earlier phase."""
    directory = root / "outputs" / ARMS[arm] / "experiments/class_balancing" / arm
    paths, config, record = _verified_record(directory, identifier)
    return directory, paths, config, record


def _reference_pair(root, baseline, item):
    _, left_paths, left_config, left = matched_reference(root, "E01", item.identifier)
    right_id = replace(item, representation=f"{item.representation}-V").identifier
    _, right_paths, right_config, right = matched_reference(root, "E02", right_id)
    expected = _configuration(baseline, item)
    keys = (
        "task", "target", "boundaries", "training_quantiles", "class_order", "architecture",
        "candidate_parameters", "model", "balancing", "preprocessing", "feature_selection",
        "validation", "evaluation", "random_seed", "software_versions", "dataset_sha256",
        "split_sha256", "feature_manifest_sha256",
    )
    if any(left_config[key] != expected[key] or right_config[key] != expected[key] for key in keys):
        raise ValueError(f"The archived protocol differs for {item.identifier}.")
    if (right_config["matched_balanced_e01_fingerprint"] != left["configuration_fingerprint"]
        or left_config["inputs"] != ["sensors"] or right_config["inputs"] != ["sensors", "fold_predicted_valence"]
        or left_config["feature_count"] != expected["feature_count"]
        or right_config["feature_count"] != expected["feature_count"] + 1):
        raise ValueError("The saved E01/E02 comparison is not a matched F0 sensor comparison.")
    audit = read_json(root / "outputs/08_three_stage_model/metadata/valence_integration/valence_audit.json")
    if (not audit["ready"] or audit["prediction_sha256"] != right_config["valence_prediction_sha256"]
        or audit["artifact_sha256"] != right_config["valence_artifact_sha256"]):
        raise ValueError("The archived E02 configuration does not match the completed nested Valence audit.")
    verify_predictions(baseline.frame, pd.read_csv(left_paths["predictions"], float_precision="round_trip"),
                       baseline.folds)
    verify_predictions(baseline.frame, pd.read_csv(right_paths["predictions"], float_precision="round_trip"),
                       baseline.folds)
    return left, right["configuration_fingerprint"]


def prepare_actual_valence_run(root: Path, path: Path, *, save_audit: bool = True):
    """Build E05 alone using the sensor baseline and matched archived references."""
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (plan["phase"], plan["experiment"], plan["target"], plan["balancing"], plan["feature_selection"],
        plan["decision_threshold"], plan["out_of_scale_policy"]) != (
        "actual_valence_reference", "E05", "T02-A", "random_oversampling", "F0", "default", "retain_as_recorded"
    ) or plan["checkpoint_every_outer_folds"] < 1:
        raise ValueError("E05 must use the approved actual-Valence F0 comparison.")
    balancing = yaml.safe_load((root / plan["class_balancing_plan"]).read_text(encoding="utf-8"))
    baseline = prepare_run(root, root / balancing["initial_plans"]["E01"])
    items = tuple(replace(item, balancing=plan["balancing"]) for item in baseline.experiments
                  if item.target == plan["target"] and item.model in balancing["algorithms"]
                  and item.representation in balancing["sensor_representations"])
    if len(items) != plan["expected_new_configurations"] or len(items) != 10:
        raise ValueError("Expected exactly ten E05 configurations.")
    matches = {item.identifier: _reference_pair(root, baseline, item) for item in items}
    actual, evidence = _load_actual(root, baseline.frame)
    manifest = load_feature_manifest(root / "valence_model/feature_manifest.json")
    features = {sensor: np.column_stack((matrix, actual)) for sensor, matrix in baseline.features.items()}
    output = root / "outputs/08_three_stage_model"
    if save_audit:
        write_json(output / "metadata/actual_valence_reference/actual_valence_audit.json", evidence)
        write_csv(output / "tables/actual_valence_reference/actual_valence_score_counts.csv", pd.DataFrame([
            {"recorded_score": int(value), "observations": count, "within_documented_scale": int(value) in range(5)}
            for value, count in evidence["value_counts"].items()
        ]))
    config = {
        **baseline.config, "experiment": "E05", "phase": plan["phase"],
        "inputs": ["sensors", ACTUAL_VALENCE], "balancing": plan["balancing"],
        "attach_svm_percentile_scores": True,
        "output": {**baseline.config["output"], "checkpoint_every_outer_folds": plan["checkpoint_every_outer_folds"]},
    }
    return replace(
        baseline, config=config, experiments=items, features=features,
        provenance={
            **baseline.provenance,
            "sampling_code_sha256": file_sha256(Path(__file__).with_name("sampling.py")),
            "actual_valence_source": evidence, "actual_valence_code_sha256": file_sha256(Path(__file__)),
            "actual_valence_reference_plan": plan,
            "score_protocol": "native decisions, probabilities or within-fit SVM training empirical percentiles for AUC",
            "input_columns": {sensor: [*manifest.columns(sensor), ACTUAL_VALENCE] for sensor in features},
            "matched_e02_fingerprints": {name: pair[1] for name, pair in matches.items()},
        },
        output=output / "experiments/actual_valence_reference/E05",
        matched_output=root / "outputs/07_baseline_models/experiments/class_balancing/E01",
        matched_results={name: pair[0] for name, pair in matches.items()},
    )


def attach_svm_percentile_scores(data, experiment, fold, rows, metadata) -> None:
    """Recover training-margin ranks from the selected native fit, without selecting thresholds."""
    definition = DEFINITIONS[experiment.target]
    outer = _partition(fold.outer, data.frame[KEYS[0]].to_numpy(), data.features[experiment.representation],
                       data.frame[TARGET], definition)
    scored = replace(outer, held_x=np.concatenate((outer.held_x, outer.train_x)),
                     held_y=np.concatenate((outer.held_y, outer.train_y)))
    predictions, scores, warnings = _fit_predict(
        scored, definition, experiment.model, metadata["selected_parameters"],
        data.config["random_seed"], collect_scores=True, balancing=experiment.balancing,
    )
    raw = scores["decision_score_class_1"]
    held = len(rows)
    np.testing.assert_allclose(raw[:held], rows["decision_score_class_1"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(predictions[:held], rows["prediction"])
    ranks = np.sort(raw[held:])
    rows["roc_score"] = np.searchsorted(ranks, raw[:held], side="right") / len(ranks)
    metadata["svm_auc_training_margin_count"] = len(ranks)
    metadata["warnings"] = sorted(set(metadata["warnings"]).union(warnings))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/actual_valence_reference_experiments.yaml"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run = prepare_actual_valence_run(Path.cwd(), args.config)
    results, failures = run_experiments(run, workers=args.workers, verbose=True)
    print(f"Completed {len(results)} E05 configurations. Failures: {failures}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
