"""Verify nested Valence inputs, frozen target parity and E02 persistence."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml import experiment_runner
from src.ml.data import KEYS, TARGET, by_scene_key
from src.ml.experiment_runner import DEFINITIONS, Experiment, _configuration, prepare_run, run_configuration
from src.ml.io import artifact_paths, read_json, write_json
from src.ml.matched_comparison import primary_improvement, verify_target_match
from src.ml.training import _partition, train_outer_fold, verify_predictions
from src.ml.valence_integration import align_valence, append_valence, audit_valence

ROOT = Path(__file__).resolve().parents[1]
VALENCE = ROOT / "valence_model"
SOURCE = ROOT / "data/video_level_valence_arousal_minmax.csv"


@pytest.fixture(scope="module")
def baseline():
    if not all(path.exists() for path in (VALENCE / "feature_manifest.json", SOURCE,
                                          ROOT / "outputs/07_baseline_models/splits/nested_participant_splits.json")):
        pytest.skip("The local study data, export and frozen validation manifest are required.")
    return prepare_run(ROOT, ROOT / "configs/baseline_experiments.yaml")


@pytest.fixture(scope="module")
def first_fold(baseline):
    return baseline.folds[:1]


@pytest.fixture(scope="module")
def verified_audit(baseline, first_fold):
    return audit_valence(baseline.frame, first_fold, VALENCE, SOURCE)


def test_valence_artifacts_and_nested_training_provenance(verified_audit):
    assert verified_audit.summary["ready"]
    assert verified_audit.summary["class_codes"] == {"low": 0, "high": 1}
    assert verified_audit.summary["class_meaning"][0] == "Lower score (more pleasant)"
    assert verified_audit.summary["class_meaning"][1] == "Higher score (more unpleasant)"
    coverage = verified_audit.coverage
    assert len(coverage) == 12
    assert coverage["medium_expected"].eq(coverage["medium_predicted"]).all()
    assert coverage["expected_rows"].eq(coverage["unique_keys"]).all()
    assert coverage["prediction_rows"].eq(coverage["expected_rows"]).all()
    assert not coverage[["missing_keys", "duplicate_keys", "missing_labels", "invalid_class_encoding"]].any().any()
    assert not verified_audit.compatibility[["fit_held_participant_overlap", "outer_held_participant_overlap"]].any().any()
    outer_name = verified_audit.compatibility["outer_fold"].iat[0]
    outer_train = verified_audit.labels[(outer_name, outer_name)]["train"]
    assert any(
        not parts["train"].eq(outer_train.reindex(parts["train"].index)).all()
        for (outer, split), parts in verified_audit.labels.items() if outer != split
    )


@pytest.mark.parametrize("damage", ["overlap", "missing", "duplicate", "encoding", "split"])
def test_incompatible_artifact_blocks_training(baseline, first_fold, tmp_path, damage):
    outer = first_fold[0].outer.name
    inner = first_fold[0].inner[0].name
    fold_path = Path("folds") / outer
    for source in (
        VALENCE / "config.json", VALENCE / "feature_manifest.json", VALENCE / "metadata.json",
        VALENCE / "pipeline.py", VALENCE / "evaluation/verification.json",
        *(path for path in (VALENCE / fold_path).rglob("*") if path.is_file()),
    ):
        target = tmp_path / source.relative_to(VALENCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source)
    selected = tmp_path / fold_path / "inner_folds" / inner
    if damage == "overlap":
        path = selected / "metadata.json"
        meta = read_json(path)
        meta["fit"]["participants"].append(meta["score"]["participants"][0])
        path.unlink()
        write_json(path, meta)
    elif damage in {"missing", "duplicate", "encoding"}:
        path = selected / "train_oof_predictions.csv"
        predictions = pd.read_csv(path)
        if damage == "missing":
            predictions = predictions.iloc[1:]
        elif damage == "duplicate":
            predictions = pd.concat([predictions, predictions.iloc[:1]])
        else:
            predictions.loc[0, "predicted_label"] = 9
        path.unlink()
        predictions.to_csv(path, index=False)
    else:
        fold = first_fold[0]
        split = fold.inner[0]
        first_fold = (replace(fold, inner=(replace(split, name="inner_999"), *fold.inner[1:])),)
        inner = "inner_999"
    audit = audit_valence(baseline.frame, first_fold, tmp_path, SOURCE)
    assert not audit.summary["ready"]
    assert inner in set(audit.compatibility.loc[~audit.compatibility["compatible"], "split"])
    if damage != "overlap" and damage != "split":
        column = {"missing": "missing_keys", "duplicate": "duplicate_keys", "encoding": "invalid_class_encoding"}[damage]
        assert audit.coverage.loc[audit.coverage["split"].eq(inner), column].sum() == 1
    with pytest.raises(ValueError, match="Valence audit failed"):
        align_valence(audit, baseline.frame, first_fold)


def test_alignment_rejects_missing_duplicates_and_bad_codes(baseline):
    keys = pd.MultiIndex.from_frame(baseline.frame[KEYS].iloc[:4])
    matrix = baseline.features["FS01"][:4]
    labels = pd.Series([0, 1, 0, 1], index=keys)
    np.testing.assert_array_equal(append_valence(matrix, keys, labels.iloc[::-1])[:, -1], labels)
    for broken in (labels.iloc[1:], pd.concat([labels, labels.iloc[:1]])):
        with pytest.raises(ValueError, match="participant-scene"):
            append_valence(matrix, keys, broken)
    with pytest.raises(ValueError, match="binary codes"):
        append_valence(matrix, keys, labels.replace(0, 9))


@pytest.mark.parametrize("representation, count", [("FS01", 37), ("FS02", 73)])
def test_partition_feature_columns(baseline, first_fold, verified_audit, representation, count):
    fold = first_fold[0]
    shuffled = baseline.frame.sample(frac=1, random_state=42)
    aligned = align_valence(verified_audit, shuffled, first_fold)
    partition = fold.inner[0]
    frame = shuffled.assign(target_arousal=-999, predicted_valence=99, questionnaire_item=456)
    base = baseline.features[representation][shuffled.index]
    prepared = _partition(partition, frame[KEYS[0]].to_numpy(), base, frame[TARGET],
                          DEFINITIONS["T02-A"], aligned[fold.outer.name][partition.name])
    for role, array, participants in (("train", prepared.train_x, partition.train),
                                      ("held_out", prepared.held_x, partition.held_out)):
        mask = frame[KEYS[0]].isin(participants)
        keys = pd.MultiIndex.from_frame(frame.loc[mask, KEYS])
        correct = verified_audit.labels[(fold.outer.name, partition.name)][role].reindex(keys)
        assert array.shape == (len(keys), count)
        np.testing.assert_array_equal(array[:, :-1], base[mask])
        np.testing.assert_array_equal(array[:, -1], correct)


def test_target_match_and_improvement(baseline):
    experiment = Experiment("T02-B", "FS01-V", "logistic", ({"C": 1.0},))
    assert experiment.baseline_id == "T02-B_FS01_logistic"
    files = artifact_paths(baseline.output, experiment.baseline_id)
    if not files["metrics"].exists():
        pytest.skip("The completed E01 experiment is required.")
    rows = pd.read_csv(files["predictions"], float_precision="round_trip")
    training = read_json(files["training_metadata"])["folds"]
    verify_target_match(baseline.output, experiment.baseline_id, rows.iloc[::-1], training)
    with pytest.raises(AssertionError):
        verify_target_match(baseline.output, experiment.baseline_id, rows.assign(encoded_target=9), training)
    with pytest.raises(ValueError, match="boundaries"):
        verify_target_match(baseline.output, experiment.baseline_id, rows, training[:-1])
    assert primary_improvement("regression", 0.8, 0.7) == pytest.approx(0.1)
    assert primary_improvement("ordinal", 0.5, 0.6) == pytest.approx(-0.1)
    assert primary_improvement("binary", 0.50, 0.52) == pytest.approx(2)
    assert primary_improvement("multiclass", 0.52, 0.50) == pytest.approx(-2)


def test_e02_reproducible_and_uses_completed_checkpoint(baseline, first_fold, verified_audit, tmp_path, monkeypatch):
    # Repeat real fold fitting, then exercise checkpoint persistence on this
    # fold's cohort holdout so a unit test does not train a second full matrix.
    fold = first_fold[0]
    aligned = align_valence(verified_audit, baseline.frame, first_fold)
    experiment = Experiment("T01", "FS01-V", "ridge", ({"alpha": 1.0},))
    base = baseline.features["FS01"]
    args = (baseline.frame, base, fold, DEFINITIONS["T01"], "ridge", experiment.candidates, 42)
    labels = aligned[fold.outer.name]
    before, _ = train_outer_fold(*args, valence_by_split=labels)
    repeated, _ = train_outer_fold(*args, valence_by_split=labels)
    pd.testing.assert_frame_equal(before, repeated, check_exact=True)
    run = replace(baseline, output=tmp_path, experiments=(experiment,), folds=first_fold,
                  features={"FS01-V": base}, valence=aligned,
                  config={**baseline.config, "experiment": "E02", "inputs": ["sensors", "fold_predicted_valence"]})
    monkeypatch.setattr(experiment_runner, "verify_predictions",
                        lambda frame, rows, folds: verify_predictions(
                            frame.loc[frame[KEYS[0]].isin(fold.outer.held_out)], rows, folds))
    assert _configuration(run, experiment)["feature_count"] == 37
    saved = run_configuration(run, experiment)
    monkeypatch.setattr(experiment_runner, "_train_fold", lambda *args: pytest.fail("Retrained a completed fold"))
    assert run_configuration(run, experiment) == saved
    files = artifact_paths(run.output, experiment.identifier)
    assert not files["checkpoint"].exists()
    assert saved["observations"] == 4
    assert by_scene_key(pd.read_csv(files["predictions"])).index.equals(by_scene_key(before).index)
