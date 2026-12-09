"""Tests for target reconstruction and training-only binary class balancing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.ml import training
from src.ml.data import TARGET
from src.ml.experiment_runner import DEFINITIONS, prepare_run
from src.ml.models import ModelFamily
from src.ml.sampling import training_sample
from src.ml.target_integrity import EXACT_TARGET, ROUNDED_TARGET, reconstruct_scores
from src.ml.training import FoldData

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def initial_e01():
    if not (ROOT / "data/state_empathy_dataset.csv").is_file():
        pytest.skip("The local study dataset is required.")
    return prepare_run(ROOT, ROOT / "configs/baseline_experiments.yaml")


def test_exact_questionnaire_targets_align_after_shuffling(initial_e01):
    frame = initial_e01.frame.sample(frac=1, random_state=42)
    scores = reconstruct_scores(frame, ROOT / "data")
    assert len(scores) == 384 and scores.index.is_unique
    assert scores.index.get_level_values(0).nunique() == 96
    assert scores[EXACT_TARGET].round(1).eq(scores[ROUNDED_TARGET]).all()
    assert (scores["integer_item_sum"] >= 6).sum() == 284
    midpoint = DEFINITIONS["T02-A"]
    assert midpoint.encode(scores[EXACT_TARGET]).eq(midpoint.encode(scores[ROUNDED_TARGET])).all()
    width = DEFINITIONS["T03-A"]
    assert width.encode(scores[EXACT_TARGET]).ne(width.encode(scores[ROUNDED_TARGET])).sum() == 29
    with pytest.raises(AssertionError):
        reconstruct_scores(frame.assign(**{TARGET: 0}), ROOT / "data")


def test_inverse_frequency_depends_on_each_training_partition():
    for labels in (np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1])):
        rows, weights, metadata = training_sample(labels, "class_weight", 42)
        np.testing.assert_array_equal(rows, np.arange(len(labels)))
        np.testing.assert_allclose([weights[labels == code].sum() for code in (0, 1)], len(labels) / 2)
        assert metadata["observed_counts"] == metadata["fitted_counts"]
        np.testing.assert_allclose(weights, len(labels) / (2 * np.bincount(labels)[labels]))
    with pytest.raises(ValueError, match="both binary"):
        training_sample(np.ones(4, dtype=int), "class_weight", 42)


def test_oversampling_only_duplicates_minority_and_repeats_with_seed():
    labels = np.array([0, 0, 1, 1, 1, 1, 1])
    rows, weights, metadata = training_sample(labels, "random_oversampling", 42)
    repeated, _, _ = training_sample(labels, "random_oversampling", 42)
    assert weights is None
    np.testing.assert_array_equal(rows[:len(labels)], np.arange(len(labels)))
    np.testing.assert_array_equal(rows, repeated)
    assert np.isin(rows[len(labels):], [0, 1]).all()
    assert metadata["fitted_counts"] == [5, 5]


@pytest.mark.parametrize("strategy, expected_fit_rows", [("class_weight", 5), ("random_oversampling", 8)])
def test_holdouts_stay_unresampled_and_preprocessing_uses_original_training(monkeypatch, strategy, expected_fit_rows):
    labels = np.array([0, 1, 1, 1, 1])
    features = np.array([[0.0], [2.0], [4.0], [6.0], [np.nan]])
    held = np.array([[100.0], [200.0]])
    observed = {}

    class SpyLogistic(LogisticRegression):
        def fit(self, X, y, sample_weight=None):
            observed["fit_x"] = X
            observed["weights"] = sample_weight
            return super().fit(X, y, sample_weight=sample_weight)

        def predict(self, X):
            observed["predict_x"] = X
            return super().predict(X)

    monkeypatch.setattr(training, "model_family", lambda *args: ModelFamily(
        "Spy logistic", lambda seed, **p: SpyLogistic(**p), scale=True,
    ))
    part = FoldData(features, held, labels, np.array([0, 1]), np.arange(2), (2.0,))
    pred, probabilities, _ = training._fit_predict(part, DEFINITIONS["T02-A"], "logistic", {}, 42,
                                                     collect_scores=True, balancing=strategy)
    assert len(observed["fit_x"]) == expected_fit_rows
    assert len(pred) == len(probabilities["probability_class_1"]) == len(held)
    assert len(observed["predict_x"]) == len(held)
    assert (observed["weights"] is not None) == (strategy == "class_weight")
    imputed_training = np.array([0, 2, 4, 6, 3])
    scaled_holdout = (held - imputed_training.mean()) / imputed_training.std()
    np.testing.assert_allclose(observed["predict_x"], scaled_holdout)


def test_archived_reference_outputs_reuse_all_verified_configurations(initial_e01, monkeypatch):
    from src.ml import experiment_runner

    if not (initial_e01.output / "configurations").is_dir():
        pytest.skip("The completed local E01 archive is required.")
    monkeypatch.setattr(experiment_runner, "run_configuration", lambda *args: pytest.fail("Retrained initial run"))
    results, failures = experiment_runner.run_experiments(initial_e01)
    assert len(results) == 94 and not failures
    assert all(row["observations"] == 384 for row in results)
