"""Regression checks for Notebook 07's shared audit utilities."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml.data import KEYS, TARGET, file_sha256, load_dataset, questionnaire_path, verify_alignment
from src.ml.features import (
    extrema_audit, feature_audit, load_feature_manifest, redundancy_audit, sensor_features,
)
from src.ml.splits import (
    build_nested_splits, fold_class_coverage, save_split_manifest, verify_valence_artifacts,
)
from src.ml.targets import TARGET_DEFINITIONS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VALENCE = ROOT / "valence_model"
DATASET = DATA / "state_empathy_dataset.csv"
SENSOR_SOURCE = DATA / "video_level_valence_arousal_minmax.csv"


@pytest.fixture(scope="module")
def manifest():
    path = VALENCE / "feature_manifest.json"
    if not path.is_file():
        pytest.skip("Local Valence feature manifest is required.")
    return load_feature_manifest(path)


@pytest.fixture(scope="module")
def dataset(manifest):
    if not DATASET.is_file():
        pytest.skip("Local prepared study dataset is required.")
    return load_dataset(DATASET, manifest.original)


@pytest.fixture(scope="module")
def nested(dataset):
    folds, notes = build_nested_splits(dataset, VALENCE)
    assert not notes
    return folds


def test_alignment_to_all_source_tables(dataset, manifest):
    local = questionnaire_path(DATA)
    pooled = VALENCE / "evaluation" / "oof_predictions.csv"
    if not all(path.is_file() for path in (SENSOR_SOURCE, local, pooled)):
        pytest.skip("The three local preparation inputs are required.")
    counts = verify_alignment(
        dataset.sample(frac=1, random_state=42),
        SENSOR_SOURCE, local, pooled, {"low": 0, "high": 1}, manifest.original,
    )
    assert counts == {
        "sensor_rows_verified": 384, "questionnaire_rows_verified": 384,
        "valence_rows_verified": 384, "original_medium_valence_rows_retained": 82,
    }
    corrupted = dataset.copy()
    corrupted.loc[0, TARGET] = 4 - corrupted.loc[0, TARGET]
    with pytest.raises(AssertionError):
        verify_alignment(corrupted, SENSOR_SOURCE, local, pooled, {"low": 0, "high": 1}, manifest.original)


@pytest.mark.parametrize("definition", TARGET_DEFINITIONS, ids=lambda d: d.identifier)
def test_targets_keep_all_scenes_with_exclusive_exhaustive_categories(dataset, definition):
    original = dataset[TARGET]
    boundaries = definition.fit_boundaries(original)
    result = definition.encode(original, boundaries=boundaries)
    assert len(result) == result.notna().sum() == 384
    assert result.index.equals(original.index)
    if not definition.classes:
        pd.testing.assert_series_equal(result, original)
        return
    assert list(result.cat.categories) == list(definition.classes)
    assert result.cat.ordered == (definition.task == "ordinal")
    intervals = tuple(zip((0, *boundaries), (*boundaries, 4)))
    memberships = pd.DataFrame({
        label: original.ge(lower) & (original.le(upper) if i == len(intervals) - 1 else original.lt(upper))
        for i, (label, (lower, upper)) in enumerate(zip(definition.classes, intervals))
    })
    assert memberships.sum(axis=1).eq(1).all()
    assert result.eq(memberships.idxmax(axis=1)).all()


def test_ties_and_missing_scores_are_explicit():
    median = next(definition for definition in TARGET_DEFINITIONS if definition.identifier == "T02-B")
    with pytest.raises(ValueError, match="training partition"):
        median.encode(pd.Series([2.0]))
    threshold = median.fit_boundaries(pd.Series([1.0, 2.0, 2.0, 4.0]))
    assert threshold == (2.0,)
    assert median.encode(pd.Series([0, 2, 4]), boundaries=threshold).tolist() == ["Low", "High", "High"]
    with pytest.raises(ValueError, match="complete"):
        median.encode(pd.Series([2.0, np.nan]), boundaries=threshold)
    with pytest.raises(ValueError, match="complete"):
        median.encode(pd.Series([2.0, pd.NA], dtype="Float64"), boundaries=threshold)
    tertiles = next(definition for definition in TARGET_DEFINITIONS if definition.identifier == "T03-C")
    thresholds = tertiles.fit_boundaries(pd.Series([2.0] * 5))
    labels = tertiles.encode(pd.Series([0, 2, 4]), boundaries=thresholds)
    assert labels.tolist() == ["Low", "High", "High"]
    assert labels.value_counts()["Medium"] == 0


def test_modality_features_match_export_values_and_exclude_metadata(dataset, manifest):
    source = dataset.assign(unrelated_numeric=42, stateEmpathy1a=4, target_valence=3)
    first = sensor_features(source, manifest, "FS01")
    second = sensor_features(source, manifest, "FS02")
    assert first.shape == (384, 36)
    assert second.shape == (384, 72)
    assert list(first) == list(manifest.original)
    assert second.index.equals(source.index)
    assert set(second).isdisjoint({
        *KEYS, TARGET, "target_arousal", "target_valence", "predicted_valence", "video_set",
        "unrelated_numeric", "stateEmpathy1a", "n_core_available_features",
    })
    assert not any(name.startswith("qc_") for name in second)
    pd.testing.assert_frame_equal(second.loc[:, list(first)], first)
    for stem in manifest.pairs:
        minimum, maximum = first[f"{stem}_min"], first[f"{stem}_max"]
        pd.testing.assert_series_equal(second[f"{stem}_midrange"], (minimum + maximum) / 2, check_names=False)
        pd.testing.assert_series_equal(second[f"{stem}_range"], maximum - minimum, check_names=False)
    assert [len(group) for group in manifest.groups("FS01").values()] == [2, 8, 10, 4, 12]
    assert [len(group) for group in manifest.groups("FS02").values()] == [4, 16, 20, 8, 24]


def test_feature_audit_flags_real_and_derived_redundancy(dataset, manifest):
    extended = sensor_features(dataset, manifest, "FS02")
    audit = feature_audit(extended)
    extrema = extrema_audit(extended, manifest)
    correlation, pairs = redundancy_audit(extended)
    assert audit["missing"].sum() == 4
    assert audit["infinite"].sum() == 0
    assert audit["constant"].sum() == 7
    assert extrema["reversed_extrema_rows"].sum() == 0
    assert extrema["non_comparable_rows"].sum() == 1
    assert correlation.loc["expression_neutral_intensity_max"].isna().all()
    assert pairs["exact_duplicate"].sum() == 24
    assert (pairs["exact_duplicate"] & pairs["shared_derived_dependency"]).sum() == 8


def test_saved_partitions_are_disjoint_complete_and_reproducible(dataset, nested, tmp_path):
    assert len(nested) == 96
    key_counts = Counter()
    for fold in nested:
        assert len(fold.outer.train) == 95 and len(fold.outer.held_out) == 1
        assert set(fold.outer.train).isdisjoint(fold.outer.held_out)
        test = dataset.loc[dataset[KEYS[0]].isin(fold.outer.held_out), KEYS]
        assert len(test) == 4
        key_counts.update(test.itertuples(index=False, name=None))
        assert len(fold.inner) == 5
        assert Counter(person for split in fold.inner for person in split.held_out) == Counter(fold.outer.train)
        for split in fold.inner:
            assert len(split.train) == 76 and len(split.held_out) == 19
            assert set(split.train).isdisjoint(split.held_out)
            assert set(split.train) | set(split.held_out) == set(fold.outer.train)
    assert key_counts == Counter(dataset[KEYS].itertuples(index=False, name=None))
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    shuffled, notes = build_nested_splits(dataset.sample(frac=1, random_state=42), VALENCE)
    assert not notes
    digest = file_sha256(DATASET)
    save_split_manifest(first, nested, digest)
    save_split_manifest(second, shuffled, digest)
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_text())["dataset_sha256"] == digest


def test_empirical_boundaries_use_each_training_partition_only(dataset, nested):
    definitions = tuple(definition for definition in TARGET_DEFINITIONS if definition.quantiles)
    first = nested[0]
    baseline = fold_class_coverage(dataset, (first,), definitions)
    modified = dataset.copy()
    modified.loc[modified[KEYS[0]].isin(first.outer.held_out), TARGET] = 4.0
    modified_coverage = fold_class_coverage(modified, (first,), definitions)
    pd.testing.assert_frame_equal(
        baseline[["boundary_1", "boundary_2"]], modified_coverage[["boundary_1", "boundary_2"]],
    )
    for split in (first.outer, *first.inner):
        training = dataset.loc[dataset[KEYS[0]].isin(split.train), TARGET]
        for definition in definitions:
            threshold_columns = ["boundary_1", "boundary_2"][:len(definition.quantiles)]
            matching = baseline.loc[
                baseline["split"].eq(split.name) & baseline["target"].eq(definition.identifier),
                threshold_columns,
            ]
            np.testing.assert_array_equal(matching.iloc[0], training.quantile(list(definition.quantiles)))
            np.testing.assert_array_equal(matching.iloc[0], matching.iloc[1])

    inner = first.inner[0]
    changed_inner = dataset.copy()
    changed_inner.loc[changed_inner[KEYS[0]].isin(inner.held_out), TARGET] = 0.0
    pd.testing.assert_frame_equal(
        baseline.loc[baseline["split"].eq(inner.name), ["boundary_1", "boundary_2"]],
        fold_class_coverage(changed_inner, (first,), definitions).loc[
            lambda rows: rows["split"].eq(inner.name), ["boundary_1", "boundary_2"],
        ],
    )


def test_valence_nested_artifact_coverage(dataset, nested):
    if not SENSOR_SOURCE.is_file():
        pytest.skip("The local sensor source is required.")
    result = verify_valence_artifacts(dataset, nested, VALENCE, SENSOR_SOURCE, {"low": 0, "high": 1})
    assert len(result) == 96 + 480
    assert result["compatible"].all(), result.loc[~result["compatible"], "issue"].unique()


def test_missing_valence_metadata_uses_reported_group_only_fallback(dataset, tmp_path):
    folds, notes = build_nested_splits(dataset, tmp_path)
    assert len(folds) == len(notes) == 96
    assert all(fold.inner_source == "GroupKFold fallback" for fold in folds)
    compatibility = verify_valence_artifacts(
        dataset, folds[:1], tmp_path, SENSOR_SOURCE, {"low": 0, "high": 1},
    )
    assert len(compatibility) == 6
    assert not compatibility["compatible"].any()
