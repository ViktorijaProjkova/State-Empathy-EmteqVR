"""Preprocessing steps fitted inside each baseline training partition."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def validate_sensor_matrix(
    features: pd.DataFrame, expected_columns: tuple[str, ...], index: pd.Index,
) -> None:
    """Reject estimator inputs outside the verified manifest or out of row order."""
    if tuple(features.columns) != expected_columns or features.columns.has_duplicates:
        raise ValueError("Estimator inputs must match the audited sensor columns in order.")
    if not features.index.equals(index):
        raise ValueError("Sensor inputs must align with the participant-scene table.")
    if np.isinf(features.to_numpy(dtype=float)).any():
        raise ValueError("Infinite sensor values require an explicit data quality decision.")


def training_pipeline(estimator: object, *, scale: bool) -> Pipeline:
    """Impute the training median and optionally scale without dropping columns."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if scale else "passthrough"),
        ("model", estimator),
    ])
