"""Checks for grouped perturbation, dependent features and paired inference."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml.data import file_sha256
from src.ml.features import FeatureManifest, sensor_features
from src.ml.final_r02_diagnostics import bootstrap_performance, performance_row
from src.ml.final_r02_importance import _raw_batch, participant_permutations
from src.ml.final_r02_interpretation import INTERPRETATION, verify_frozen
from src.ml.io import read_json

ROOT = Path(__file__).resolve().parents[1]


def test_permutations_are_participant_bijections_and_regenerate_valid_extrema():
    features = FeatureManifest(("test_min", "test_max"),
                               ("test_min", "test_max", "test_midrange", "test_range"),
                               {"breathing": ("test_min", "test_max", "test_midrange", "test_range")})
    lower = np.arange(8)[:, None] / 2 + 10 * np.arange(4)[None, :]
    upper = lower + 2
    raw = np.stack([lower, upper], axis=2)
    raw[0, 2] = np.nan
    plan = participant_permutations(raw, features, repeats=8)
    repeated = participant_permutations(raw, features, repeats=8)
    for name, permutations in plan.donors.items():
        np.testing.assert_array_equal(permutations, repeated.donors[name])
        np.testing.assert_array_equal(np.sort(permutations, axis=1), np.tile(np.arange(8), (8, 1)))
    rows = np.array([2, 0, 3, 1])
    keys, batch = _raw_batch(raw, 1, plan, rows)
    for i, name in enumerate(keys):
        donor = raw[plan.donors[name][:, 1]][:, rows, :]
        for col in plan.columns[name]:
            np.testing.assert_allclose(batch[i, :, :, col], donor[:, :, col], equal_nan=True)
    finite = np.isfinite(batch).all(axis=-1)
    assert (batch[..., 0][finite] <= batch[..., 1][finite]).all()
    values = pd.DataFrame(batch.reshape(-1, 2), columns=list(features.original))
    engineered = sensor_features(values, features, "FS02")
    np.testing.assert_allclose(engineered["test_midrange"], values.mean(axis=1, skipna=False), equal_nan=True)
    np.testing.assert_allclose(engineered["test_range"], values["test_max"] - values["test_min"], equal_nan=True)


def test_whole_participant_bootstrap_reproduces_metrics_and_zero_identity_difference():
    truth = np.tile([0, 0, 1, 1], 5)
    labels = np.tile([0, 1, 1, 1], 5)
    groups = np.repeat(np.arange(5), 4)
    predictions = pd.DataFrame({"prediction": labels, "roc_score": np.tile([.1, .8, .7, .9], 5)})
    expected, _ = performance_row(truth, labels, predictions["roc_score"].to_numpy())
    table = bootstrap_performance(truth, {"E01": predictions, "E02": predictions.copy()}, groups, draws=200)
    observed = table.query("comparison == 'E01'").set_index("metric")
    for name in ("balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "low_precision", "roc_auc"):
        assert observed.at[name, "estimate"] == pytest.approx(expected[name])
    difference = table.query("comparison == 'E02 − E01'")
    assert difference[["estimate", "ci_lower", "ci_upper"]].eq(0).all().all()


def test_interpretation_receipts_and_publication_sources_match_frozen_release():
    path = ROOT / INTERPRETATION
    if not (path / "figure_inventory.csv").is_file():
        pytest.skip("The completed local interpretation is required.")
    freeze, _ = verify_frozen(ROOT)
    receipt = read_json(path / "metadata/importance_validation.json")
    assert receipt["version"] == freeze["version"]
    assert receipt["held_out_predictions_per_arm"] == 384
    assert receipt["verified_outer_valence_models"] == 96
    assert receipt["exact_unperturbed_labels_and_native_predictions"]
    assert receipt["draws_sha256"] == file_sha256(path / "metadata/importance_draws.csv")
    figures = pd.read_csv(path / "figure_inventory.csv")
    assert (figures["role"] == "Main").sum() == 6
    for row in figures.itertuples():
        assert (ROOT / row.png).is_file()
        assert (ROOT / row.pdf).read_bytes().startswith(b"%PDF-")
        assert len(pd.read_csv(ROOT / row.source)) > 0
    source = pd.read_csv(path / "tables/figure_03_confusion_source.csv")
    assert source.groupby("arm")["count"].sum().eq(384).all()
    np.testing.assert_allclose(source.groupby(["arm", "actual"])["row_fraction"].sum(), 1)
