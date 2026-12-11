"""Checks for the released R02 feature contract and deployment interface."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from valence_model import load_pipeline

from src.ml.data import file_sha256, load_dataset
from src.ml.features import load_feature_manifest
from src.ml.final_r02_deployment import load_final_model
from src.ml.final_r02_evaluation import FINAL_OUTPUT
from src.ml.final_r02_features import sensor_inventory
from src.ml.fusion_deployment import FROZEN_VALENCE
from src.ml.io import read_json
from src.ml.repository_layout import MAIN_OUTPUT
from src.ml.valence_integration import PREDICTED_VALENCE

ROOT = Path(__file__).resolve().parents[1]


def _data():
    manifest = load_feature_manifest(ROOT / "valence_model/feature_manifest.json")
    frame = load_dataset(ROOT / "data/state_empathy_dataset.csv", manifest.original)
    return manifest, frame


def test_final_sensor_inventory_covers_exact_order_modality_and_derived_inputs():
    manifest, frame = _data()
    table = sensor_inventory(ROOT, frame)
    assert tuple(table.feature) == manifest.columns("FS02")
    assert tuple(table.loc[table.fs01, "feature"]) == manifest.columns("FS01")
    assert table.groupby("modality").fs01.sum().to_dict() == {
        "breathing": 4, "emg_activation": 8, "expression": 10, "facial_activation": 2, "hrv": 12,
    }
    assert table.groupby("statistic").size().to_dict() == dict.fromkeys(("min", "max", "midrange", "range"), 18)
    assert table.loc[table.statistic.eq("midrange"), "aggregation"].unique().tolist() == ["(Minimum + maximum) / 2"]
    assert table["source_channel"].str.len().gt(0).all() and table["units"].str.len().gt(0).all()


@pytest.mark.parametrize("arm", ("E01", "E02"))
def test_frozen_refit_validates_schema_and_matches_reloaded_inference(arm):
    freeze_path = ROOT / FINAL_OUTPUT / "freeze_manifest.json"
    if not freeze_path.exists():
        pytest.skip("The exported R02 release is required.")
    freeze = read_json(freeze_path)
    directory = ROOT / MAIN_OUTPUT / "models" / freeze["version"]
    info = read_json(directory / f"{arm}.json")
    feature_manifest, frame = _data()
    model = load_final_model(ROOT, arm)
    raw = frame.loc[:, list(feature_manifest.original)].iloc[[0, 191, -1]]
    predictions = model.predict(raw)
    pd.testing.assert_frame_equal(predictions, load_final_model(ROOT, arm).predict(raw), check_exact=True)
    pd.testing.assert_frame_equal(predictions, model.predict(raw.iloc[:, ::-1].assign(extra=1)), check_exact=True)
    with pytest.raises(ValueError, match=f"Missing raw scene features: {raw.columns[0]}"):
        model.predict(raw.drop(columns=raw.columns[0]))
    schema = info["features"]
    assert schema["raw_feature_schema"] == list(feature_manifest.original)
    assert model.classifier.n_features_in_ == len(schema["final_classifier_inputs"])
    assert list(model.sensor_columns) == schema["direct_sensor_features"]
    assert not info["empathy_score_standardisation_active"]
    if arm == "E02":
        assert schema["final_classifier_inputs"][-1] == PREDICTED_VALENCE
        assert model.frozen_valence_sha256 == file_sha256(ROOT / FROZEN_VALENCE)
        np.testing.assert_array_equal(predictions["predicted_valence"], load_pipeline(ROOT / FROZEN_VALENCE).predict(raw))
    else:
        assert schema["valence"] is None and "predicted_valence" not in predictions.columns
