"""Verify E01 training, scoring and resumable experiment persistence."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.ml import experiment_runner
from src.ml.data import KEYS, TARGET
from src.ml.evaluation import evaluate, primary_score
from src.ml.experiment_runner import DEFINITIONS, load_plan, prepare_run, run_configuration
from src.ml.io import artifact_paths, read_json
from src.ml.models import MODELS, model_family
from src.ml.preprocessing import training_pipeline, validate_sensor_matrix
from src.ml.training import train_outer_fold, verify_predictions

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "baseline_experiments.yaml"


@pytest.fixture(scope="module")
def prepared():
    required = (
        ROOT / "data/state_empathy_dataset.csv",
        ROOT / "valence_model/feature_manifest.json",
        ROOT / "outputs/07_baseline_models/splits/nested_participant_splits.json",
    )
    if not all(path.exists() for path in required):
        pytest.skip("The local study data and audited split manifest are required.")
    return prepare_run(ROOT, CONFIG)


def test_config_uses_all_seven_targets_and_supported_sensor_models():
    config = load_plan(CONFIG)
    assert list(config["targets"]) == ["T01", "T02-A", "T02-B", "T03-A", "T03-C", "T04-A", "T04-C"]
    assert config["feature_representations"] == ["FS01", "FS02"]
    for task, names in config["models"].items():
        assert set(names) == MODELS[task].keys()
        for name, candidates in names.items():
            family = model_family(task, name)
            for parameters in candidates:
                constructor = family.factory
                try:
                    first = constructor(42, **parameters)
                    second = constructor(42, **parameters)
                except ImportError:
                    if name not in {"catboost", "xgboost"}:
                        raise
                    continue
                pd.testing.assert_series_equal(pd.Series(first.get_params(), dtype=object),
                                               pd.Series(second.get_params(), dtype=object))
    with pytest.raises(ValueError, match="unsupported"):
        model_family("regression", "ordinal_logistic")
    with pytest.raises(ValueError, match="unsupported"):
        model_family("ordinal", "logistic")


def test_preprocessing_learns_training_medians_and_keeps_empty_or_constant_columns():
    train = np.array([[1.0, 4.0, np.nan], [3.0, 4.0, np.nan], [np.nan, 4.0, np.nan]])
    held = np.array([[100.0, 4.0, 50.0], [np.nan, 4.0, np.nan]])
    scaled = training_pipeline(DummyRegressor(), scale=True).fit(train, [1.0, 2.0, 3.0])
    unscaled = training_pipeline(DummyRegressor(), scale=False).fit(train, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(scaled.named_steps["impute"].statistics_, [2.0, 4.0, 0.0])
    np.testing.assert_array_equal(scaled.named_steps["scale"].mean_, [2.0, 4.0, 0.0])
    np.testing.assert_array_equal(unscaled[:-1].transform(held), [[100.0, 4.0, 50.0], [2.0, 4.0, 0.0]])
    np.testing.assert_array_equal(scaled[:-1].transform(held)[1], [0.0, 0.0, 0.0])


def test_feature_contract_rejects_unintended_estimator_inputs_and_bad_alignment():
    permitted = pd.DataFrame({"verified_sensor_min": [0.0, 1.0]})
    expected = tuple(permitted.columns)
    validate_sensor_matrix(permitted, expected, permitted.index)
    with pytest.raises(ValueError, match="audited sensor"):
        validate_sensor_matrix(permitted.assign(participant_id=[7, 8]), expected, permitted.index)
    with pytest.raises(ValueError, match="align"):
        validate_sensor_matrix(permitted.iloc[::-1], expected, permitted.index)


@pytest.mark.parametrize("name", tuple(MODELS["ordinal"]))
def test_ordinal_probability_distribution_and_predictions_are_valid(name):
    features = np.linspace(-3, 3, 81)[:, None]
    ranks = np.digitize(features[:, 0], [-1, 1])
    estimator = model_family("ordinal", name).factory(42)
    estimator.fit(features, ranks)
    probabilities = estimator.predict_proba(features)
    prediction = estimator.predict(features)
    assert probabilities.shape == (81, 3)
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(prediction, (probabilities.cumsum(axis=1)[:, :-1] < 0.5).sum(axis=1))
    assert np.isin(prediction, [0, 1, 2]).all()
    if name != "dummy":
        assert np.unique(prediction).size == 3
        assert np.all(np.diff(prediction) >= 0)


def test_evaluation_uses_fixed_order_and_handles_missing_classes():
    observed = np.array([0, 0, 1, 1])
    predicted = np.array([0, 1, 1, 1])
    binary = evaluate("binary", observed, predicted, ("Low", "High"), np.array([0.1, 0.7, 0.8, 0.9]))
    assert binary["specificity"] == 0.5
    assert binary["recall"] == 1
    assert binary["balanced_accuracy"] == 0.75
    assert binary["roc_auc"] == 1
    assert primary_score("binary", np.array([1, 1]), np.array([0, 1]), 2) is None
    ordinal = evaluate("ordinal", np.array([0, 1, 2]), np.array([2, 1, 1]), ("Low", "Medium", "High"))
    assert ordinal["mean_absolute_rank_error"] == 1
    assert ordinal["adjacent_category_error_rate"] == pytest.approx(1 / 3)
    assert ordinal["two_category_error_rate"] == pytest.approx(1 / 3)
    assert ordinal["confusion_matrix"] == [[0, 0, 1], [0, 1, 0], [0, 1, 0]]
    regression = evaluate("regression", np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]))
    assert regression["mae"] == 1
    assert regression["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert regression["spearman"] is None


def test_outer_training_ignores_held_targets_and_logs_independent_inner_boundaries(prepared):
    fold = prepared.folds[0]
    definition = DEFINITIONS["T03-C"]
    modified = prepared.frame.copy()
    held = modified[KEYS[0]].isin(fold.outer.held_out)
    modified.loc[held, TARGET] = 0
    arguments = (prepared.features["FS01"], fold, definition, "logistic", ({"C": 0.1}, {"C": 1.0}), 42)
    actual, details = train_outer_fold(prepared.frame, *arguments)
    replay, replay_details = train_outer_fold(modified, *arguments)
    pd.testing.assert_series_equal(actual["prediction"], replay["prediction"])
    assert details["selected_parameters"] == replay_details["selected_parameters"]
    assert details["outer_boundaries"] == replay_details["outer_boundaries"]
    for split in (fold.outer, *fold.inner):
        train = prepared.frame.loc[prepared.frame[KEYS[0]].isin(split.train), TARGET]
        expected = list(train.quantile([1 / 3, 2 / 3]))
        got = details["outer_boundaries"] if split is fold.outer else details["inner_boundaries"][split.name]
        assert got == expected
        assert set(split.train).isdisjoint(split.held_out)


def test_runner_resumes_partial_and_complete_results(prepared, tmp_path, monkeypatch):
    experiment = next(e for e in prepared.experiments if (e.target, e.representation, e.model) == ("T01", "FS01", "dummy"))
    output_config = {**prepared.config["output"], "checkpoint_every_outer_folds": 1}
    run = replace(prepared, output=tmp_path, config={**prepared.config, "output": output_config})
    original = experiment_runner.train_outer_fold
    attempts = []

    def stop_after_first(frame, features, fold, *args):
        attempts.append(fold.outer.name)
        if len(attempts) > 1:
            raise RuntimeError("Interruption test")
        return original(frame, features, fold, *args)

    monkeypatch.setattr(experiment_runner, "train_outer_fold", stop_after_first)
    with pytest.raises(RuntimeError, match="Interruption test"):
        run_configuration(run, experiment)
    paths = artifact_paths(tmp_path, experiment.identifier)
    assert list(read_json(paths["checkpoint"])["completed_folds"]) == [run.folds[0].outer.name]
    assert not paths["metrics"].exists()

    resumed = []

    def monitor(frame, features, fold, *args):
        resumed.append(fold.outer.name)
        return original(frame, features, fold, *args)

    monkeypatch.setattr(experiment_runner, "train_outer_fold", monitor)
    result = run_configuration(run, experiment)
    assert resumed == [fold.outer.name for fold in run.folds[1:]]
    assert not paths["checkpoint"].exists()
    predictions = pd.read_csv(paths["predictions"])
    verify_predictions(run.frame, predictions, run.folds)
    assert result["observations"] == 384 and result["participants"] == 96
    assert len(read_json(paths["training_metadata"])["folds"]) == 96
    assert run_configuration(run, experiment) == result
    assert len(resumed) == 95
    describe = experiment_runner._configuration
    monkeypatch.setattr(experiment_runner, "_configuration", lambda data, choice: {
        **describe(data, choice), "repository_base_commit": "a-new-documentation-revision",
    })
    assert run_configuration(run, experiment) == result
    assert len(resumed) == 95
