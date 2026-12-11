"""Training-only redundancy filtering and mutual information ranking for sensor inputs."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer


def fit_sensor_selection(train: np.ndarray, labels: np.ndarray, cutoff: float, seed: int) -> dict:
    """Fit selectors to the original training observations in manifest column order."""
    imputed = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(train)
    variable = np.flatnonzero(np.ptp(imputed, axis=0) > 0)
    unique = []
    for column in variable:
        if not any(np.array_equal(imputed[:, column], imputed[:, previous]) for previous in unique):
            unique.append(int(column))
    if not unique:
        raise ValueError("No nonconstant sensor feature remains in the training partition.")

    correlations = pd.DataFrame(imputed[:, unique], columns=unique).corr(method="spearman").abs()
    retained = []
    for column in unique:
        if not correlations.loc[retained, column].ge(cutoff).any():
            retained.append(column)

    information = mutual_info_classif(
        imputed[:, retained], labels, discrete_features=False, n_neighbors=3, random_state=seed,
    )
    ranking = np.argsort(-information, kind="stable")
    return {
        "f1": retained, "mi_rank": [retained[index] for index in ranking],
        "constant_removed": int(train.shape[1] - len(variable)),
        "duplicates_removed": int(len(variable) - len(unique)),
        "correlated_removed": len(unique) - len(retained),
    }


def selected_sensors(selection: dict, count: int | None) -> tuple[int, ...]:
    """Use manifest feature order for estimator input, even after ranking by information."""
    if count is None:
        return tuple(selection["f1"])
    return tuple(sorted(selection["mi_rank"][:count]))
