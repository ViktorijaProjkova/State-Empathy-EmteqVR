"""Verify and join the saved nested Valence predictions for state empathy."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ALIGNMENT_COLUMNS, KEYS, by_scene_key, file_sha256
from .features import load_feature_manifest
from .io import fingerprint, read_json, write_csv, write_json
from .splits import OuterSplit, verify_valence_artifacts

PREDICTED_VALENCE = "fold_predicted_valence"
VALENCE_CLASSES = {"low": 0, "high": 1}
VALENCE_LABELS = {0: "Lower score (more pleasant)", 1: "Higher score (more unpleasant)"}
ROLES = ("train", "held_out")


@dataclass
class ValenceAudit:
    """Store only verified binary labels, keyed by fold, role and observation."""

    labels: dict
    coverage: pd.DataFrame
    compatibility: pd.DataFrame
    summary: dict
    files: pd.DataFrame

    def save(self, output: Path) -> None:
        write_csv(output / "tables" / "valence_partition_compatibility.csv", self.compatibility)
        write_csv(output / "tables" / "valence_prediction_coverage.csv", self.coverage)
        write_csv(output / "metadata" / "valence_artifact_fingerprints.csv", self.files)
        write_json(output / "metadata" / "valence_audit.json", self.summary)

    def require_ready(self) -> None:
        if not self.summary["ready"]:
            failures = self.compatibility.loc[~self.compatibility["compatible"], ["outer_fold", "split"]]
            raise ValueError(f"Valence audit failed for {len(failures)} partitions. See valence_partition_compatibility.csv.")


def _check_fit(metadata, source, train, held):
    """Confirm that exported fit/score metadata counts only eligible labels for fitting."""
    ratings = source["target_valence"]
    participant = source.index.get_level_values(KEYS[0])
    train_ratings = ratings[participant.isin(train)]
    held_ratings = ratings[participant.isin(held)]
    low, high = int(train_ratings.le(1).sum()), int(train_ratings.ge(3).sum())
    if metadata["fit"] != {
        "participants": list(train), "labelled_rows": low + high, "low_rows": low, "high_rows": high,
    } or metadata["score"] != {
        "participants": list(held), "rows": len(held_ratings), "medium_rows": int(held_ratings.eq(2).sum()),
    }:
        raise ValueError("Saved fit or score participant counts disagree with the source.")
    for block in metadata["meta_training_splits"]:
        hold = set(block["held_out_participants"])
        fit = set(block["base_fit_participants"])
        if fit != set(train) - hold or not hold <= set(train):
            raise ValueError("A modality fit used an excluded participant.")
        for key, people in (("base_fit", fit), ("held_out", hold)):
            eligible = ratings[participant.isin(people) & ratings.ne(2)]
            if block[f"{key}_labelled_rows"] != len(eligible):
                raise ValueError("A saved meta-training block has an inconsistent binary fit count.")


def _coverage(predictions, source, participants):
    """Audit coverage and semantic encoding without using observed labels as features."""
    expected = source.loc[source.index.get_level_values(KEYS[0]).isin(participants)]
    keys = pd.MultiIndex.from_frame(predictions[KEYS])
    label = predictions["predicted_label"]
    observed = predictions["target_valence"]
    expected_codes = observed.map(lambda score: 0 if score <= 1 else 1 if score >= 3 else np.nan)
    invalid_observed = ~(
        predictions["observed_binary_label"].eq(expected_codes)
        | (predictions["observed_binary_label"].isna() & expected_codes.isna())
    )
    invalid_predicted = ~label.isin([0, 1]) | ~label.eq(predictions["predicted_valence"].map(VALENCE_CLASSES))
    expected_medium = int(expected["target_valence"].eq(2).sum())
    return {
        "participants": len(participants),
        "expected_rows": len(expected),
        "prediction_rows": len(predictions),
        "unique_keys": keys.nunique(),
        "missing_keys": len(expected.index.difference(keys)),
        "extra_keys": len(keys.difference(expected.index)),
        "duplicate_keys": int(keys.duplicated().sum()),
        "missing_labels": int(label.isna().sum()),
        "invalid_class_encoding": int((invalid_observed | invalid_predicted).sum()),
        "medium_expected": expected_medium,
        "medium_predicted": int((observed.eq(2) & label.isin([0, 1])).sum()),
        "low": int(label.eq(0).sum()),
        "high": int(label.eq(1).sum()),
    }


def _verify_pipeline(path, config, source_features, predictions):
    """Check inference and estimator settings on one saved stack at each level."""
    from valence_model import load_pipeline

    model = load_pipeline(path)
    if tuple(model.raw_features) != tuple(source_features.columns) or list(model.classes_) != [0, 1]:
        raise ValueError("Valence model input schema or class order differs from the export.")
    for pipeline, settings in (
        *((p, config["base_pipeline"]) for p in model.modality_models.values()),
        (model.meta_model, config["meta_pipeline"]),
    ):
        if len(pipeline.steps) != len(settings):
            raise ValueError("Unexpected preprocessing pipeline in the Valence model.")
        for (_, estimator), spec in zip(pipeline.steps, settings.values()):
            parameters = estimator.get_params(deep=False)
            comparable = {key: "NaN" if isinstance(value, float) and np.isnan(value) else value
                          for key, value in parameters.items()}
            if type(estimator).__name__ != spec["estimator"] or comparable != spec["parameters"]:
                raise ValueError("A saved Valence estimator differs from its fixed export settings.")
    keyed = by_scene_key(predictions)
    actual = model.predict(source_features.loc[keyed.index])
    np.testing.assert_array_equal(actual, keyed["predicted_label"])


def audit_valence(
    frame: pd.DataFrame, folds: tuple[OuterSplit, ...], directory: Path, source_path: Path,
) -> ValenceAudit:
    """Check all saved partitions and collect each role's independent feature vector."""
    config_path = directory / "config.json"
    manifest_path = directory / "feature_manifest.json"
    metadata_path = directory / "metadata.json"
    config, metadata = read_json(config_path), read_json(metadata_path)
    manifest = load_feature_manifest(manifest_path)
    source_hash = file_sha256(source_path)
    if (
        config["classes"] != VALENCE_CLASSES
        or config["label_rule"] != {"low": "x <= 1", "medium": "x == 2", "high": "x >= 3"}
        or config["sampling"] is not None
        or config["experiment"] != "modality_extra_trees_no_sampling"
        or source_hash != metadata["input_dataset_sha256"]
    ):
        raise ValueError("Valence export settings or source fingerprint differ from the verified release.")
    source = by_scene_key(pd.read_csv(source_path).assign(source_row_index=lambda rows: range(len(rows))))
    features = source.loc[:, list(manifest.original)]
    aligned_columns = [*ALIGNMENT_COLUMNS, *manifest.original]
    pd.testing.assert_frame_equal(source[aligned_columns], by_scene_key(frame)[aligned_columns], check_exact=True)

    # Notebook 07's verifier traces each assigned producer, its nested modality fits,
    # and both levels of held-out predictions. E02 also verifies all outer meta blocks.
    prior = verify_valence_artifacts(frame, folds, directory, source_path, VALENCE_CLASSES)
    prior = prior.set_index(["outer_fold", "split"])
    labels, coverage, compatibility, files = {}, [], [], []
    for path in (config_path, manifest_path, metadata_path, directory / "pipeline.py",
                 directory / "evaluation" / "verification.json"):
        files.append({"file": path.relative_to(directory).as_posix(), "sha256": file_sha256(path)})
    for fold in folds:
        outer = fold.outer
        outer_directory = directory / "folds" / outer.name
        for split in (outer, *fold.inner):
            path = outer_directory if split is outer else outer_directory / "inner_folds" / split.name
            issue = prior.at[(outer.name, split.name), "issue"]
            overlap = len(set(split.train) & set(split.held_out))
            used = set(split.train) if split is outer else set(split.train) | set(split.held_out)
            outer_overlap = len(set(outer.held_out) & used)
            details = {"outer_fold": outer.name, "split": split.name, "level": "outer" if split is outer else "inner"}
            for role, participants, name in zip(
                ROLES, (split.train, split.held_out), ("train_oof_predictions.csv", "test_predictions.csv"),
            ):
                record = {**details, "role": role}
                try:
                    predictions = pd.read_csv(path / name)
                    counts = _coverage(predictions, source, participants)
                    record.update(counts)
                    errors = ("missing_keys", "extra_keys", "duplicate_keys", "missing_labels", "invalid_class_encoding")
                    if any(counts[key] for key in errors) or counts["medium_expected"] != counts["medium_predicted"]:
                        raise ValueError(f"Invalid coverage or class encoding in {name}.")
                    if not issue:
                        labels.setdefault((outer.name, split.name), {})[role] = by_scene_key(predictions)["predicted_label"]
                except (OSError, KeyError, ValueError) as exc:
                    issue = issue or str(exc)
                coverage.append(record)
            try:
                saved = read_json(path / "metadata.json")
                _check_fit(saved, source, split.train, split.held_out)
                if split is outer:
                    expected = {(inner.name, inner.train, inner.held_out) for inner in fold.inner}
                    actual = {(block["inner_fold"], tuple(block["base_fit_participants"]),
                               tuple(block["held_out_participants"])) for block in saved["meta_training_splits"]}
                    if len(saved["meta_training_splits"]) != len(expected) or actual != expected:
                        raise ValueError("Outer Valence modality blocks disagree with the staged validation splits.")
                if overlap or outer_overlap:
                    raise ValueError("Participant overlap in the declared training or evaluation partitions.")
                if fold == folds[0] and split in (outer, fold.inner[0]) and not issue:
                    _verify_pipeline(path / "valence_pipeline.joblib", config, features, predictions)
                for name in ("metadata.json", "valence_pipeline.joblib", "train_oof_predictions.csv", "test_predictions.csv"):
                    file = path / name
                    files.append({"file": file.relative_to(directory).as_posix(), "sha256": file_sha256(file)})
            except (OSError, KeyError, TypeError, ValueError, AssertionError) as exc:
                issue = issue or str(exc)
            compatibility.append({
                **details, "compatible": not issue, "fit_held_participant_overlap": overlap,
                "outer_held_participant_overlap": outer_overlap, "issue": issue,
            })
    failed = [row for row in compatibility if not row["compatible"]]
    file_hashes = {entry["file"]: entry["sha256"] for entry in files}
    prediction_hashes = {key: value for key, value in file_hashes.items() if key.endswith("_predictions.csv")}
    summary = {
        "ready": not failed, "outer_folds": len(folds), "inner_folds": sum(len(fold.inner) for fold in folds),
        "valid_prediction_tables": 2 * (len(compatibility) - len(failed)),
        "incompatible_partitions": failed, "observations": len(source),
        "participants": int(source.index.get_level_values(KEYS[0]).nunique()),
        "original_medium_valence_rows": int(source["target_valence"].eq(2).sum()),
        "original_rating_9_rows": int(source["target_valence"].eq(9).sum()),
        "class_codes": VALENCE_CLASSES, "class_meaning": VALENCE_LABELS,
        "class_meaning_source": "Participant-Independent Prediction of Self-Reported Valence and Arousal in "
                                "Virtual Reality Empathy Scenes Using EmteqPRO Sensor Data, corrected paper, §3.2",
        "sensor_source_sha256": source_hash, "artifact_sha256": fingerprint(file_hashes),
        "prediction_sha256": fingerprint(prediction_hashes),
        "verified_from": "Saved fit and preprocessing provenance, prediction files and representative model reloads. "
                         "Deeper training scorers are documented in their inner metadata.",
        "upstream_retraining": False,
    }
    return ValenceAudit(labels, pd.DataFrame(coverage), pd.DataFrame(compatibility), summary, pd.DataFrame(files))


def append_valence(features: np.ndarray, keys: pd.MultiIndex, labels: pd.Series) -> np.ndarray:
    """Append one verified binary feature in the current sensor row order."""
    if labels.index.has_duplicates or not keys.is_unique or set(keys) != set(labels.index):
        raise ValueError("The fold's Valence predictions do not match its participant-scene keys.")
    joined = labels.reindex(keys)
    if not joined.isin([0, 1]).all():
        raise ValueError("Fold-specific Valence inputs must be complete binary codes.")
    return np.column_stack((features, joined.to_numpy(dtype=float)))


def align_valence(
    audit: ValenceAudit, frame: pd.DataFrame, folds: tuple[OuterSplit, ...],
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Align binary codes to the original training runner's partition row order."""
    audit.require_ready()
    keys = pd.MultiIndex.from_frame(frame[KEYS])
    participant = keys.get_level_values(KEYS[0])
    aligned = {}
    for fold in folds:
        aligned[fold.outer.name] = {}
        for split in (fold.outer, *fold.inner):
            tables = audit.labels[(fold.outer.name, split.name)]
            codes = []
            for role, participants in zip(ROLES, (split.train, split.held_out)):
                role_keys = keys[participant.isin(participants)]
                column = append_valence(np.empty((len(role_keys), 0)), role_keys, tables[role])
                codes.append(column)
            aligned[fold.outer.name][split.name] = tuple(codes)
    return aligned
