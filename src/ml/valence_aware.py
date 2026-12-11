"""Downstream Valence-aware candidates, training transformations and kernels."""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .io import fingerprint
from .models import model_family
from .threshold_optimisation import Scores

APPROACHES = {
    "sensor_only": "Sensors only",
    "A01": "Standard concatenation",
    "A02": "Valence–sensor interactions",
    "A03": "Valence-conditioned RBF kernel",
}


def candidate_panels(plan: dict) -> dict[str, list[dict]]:
    """Predefine equal budgets and exact zero/positive-ρ kernel pairs in E02."""
    rng = np.random.default_rng(plan["random_seed"])
    panels = {"E01": [], "E02": []}
    rho_values = plan["kernel_rho"]
    if rho_values != [0.0, 0.25, 0.5, 0.75]:
        raise ValueError("Use the prespecified zero and positive kernel conditioning values.")

    def stratified(values, count):
        series = (values * ((count + len(values) - 1) // len(values)))[:count]
        return [series[index] for index in rng.permutation(count)]

    def add(base, approach, *, rho=None, pair=None, replacement=None):
        identifier = len(panels["E01"]) + 1
        fields = {"candidate_id": identifier, **base}
        panels["E01"].append({**fields, "approach": "sensor_only", "rho": None,
                              "parameters": replacement if replacement is not None else base["parameters"],
                              "kernel_pair": pair if replacement is None else None})
        panels["E02"].append({**fields, "approach": approach, "rho": rho, "kernel_pair": pair})

    for block in plan["blocks"]:
        count, fs02 = block["trials"], block["fs02"]
        model, approach = block["model"], block["approach"]
        if not 0 < fs02 < count or approach not in ("A01", "A02", "A03") or (approach == "A03" and model != "rbf_svm"):
            raise ValueError("Invalid downstream candidate block.")
        spaces = plan["model_parameters"][model]
        values = {key: stratified(options, count) for key, options in spaces.items()}
        weights = stratified(plan["low_to_high_weight_ratios"], count)
        cutoffs = stratified(plan["correlation_cutoffs"], count)
        sensor_sets = stratified(["FS01"] * (count - fs02) + ["FS02"] * fs02, count)
        positive_rhos = stratified(rho_values[1:], count) if approach == "A03" else []
        anchor_index = sensor_sets.index("FS01")
        for i, representation in enumerate(sensor_sets):
            base = {
                "model": model, "representation": representation, "correlation_cutoff": cutoffs[i],
                "low_to_high_weight_ratio": weights[i], "parameters": {key: column[i] for key, column in values.items()},
            }
            if approach != "A03":
                add(base, approach)
                continue
            if i == anchor_index:
                base.update(plan["rbf_anchor"])
            pair = i + 1
            add(base, approach, rho=0.0, pair=pair)
            # Use the corresponding E01 slot for a distinct sensor-only C/gamma pair.
            alternative = {}
            for key, options in spaces.items():
                source = base["parameters"][key]
                shift = len(options) // 2
                alternative[key] = options[(options.index(source) + shift) % len(options)]
            add(base, approach, rho=positive_rhos[i], pair=pair, replacement=alternative)

    order = rng.permutation(len(panels["E01"]))
    for arm, rows in panels.items():
        if len(rows) != plan["candidate_budget_per_arm"] or len(rows) > 42:
            raise ValueError(f"{arm} exceeds or misses the fixed candidate budget.")
        unique = {fingerprint({key: value for key, value in row.items() if key not in {"candidate_id", "kernel_pair"}})
                  for row in rows}
        if len(unique) != len(rows):
            raise ValueError(f"{arm} includes duplicate complete candidates.")
        panels[arm] = [{**rows[j], "candidate_id": i} for i, j in enumerate(order, 1)]
    return panels


def normalised_class_weights(labels: np.ndarray, ratio: float | str) -> tuple[np.ndarray, dict]:
    """Fit Low/High weights on original training labels and keep mean sample weight at one."""
    counts = np.bincount(labels, minlength=2)
    if len(counts) != 2 or (counts == 0).any():
        raise ValueError("Both midpoint classes must be present in each training partition.")
    effective_ratio = float(counts[1] / counts[0] if ratio == "inverse_frequency" else ratio)
    if not 1.0 <= effective_ratio <= 4.0:
        raise ValueError("Low-to-High training weights must fall within the approved ratio range.")
    weights = np.array([effective_ratio, 1.0])
    weights *= len(labels) / (weights @ counts)
    return weights[labels], {"low": float(weights[0]), "high": float(weights[1]),
                             "effective_low_to_high_ratio": effective_ratio, "training_counts": counts.tolist()}


@dataclass(frozen=True)
class PreparedSensors:
    train: np.ndarray
    held: np.ndarray
    indices: tuple[int, ...]


def prepare_sensors(train: np.ndarray, held: np.ndarray, cutoffs: list[float]) -> dict[float, PreparedSensors]:
    """Fit median imputation, redundancy filtering and scaling on the training rows."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train = imputer.fit_transform(train)
    held = imputer.transform(held)
    variable = np.flatnonzero(np.ptp(train, axis=0) > 0)
    _, first = np.unique(train[:, variable], axis=1, return_index=True)
    columns = variable[np.sort(first)]
    if not len(columns):
        raise ValueError("Training requires at least one nonconstant sensor feature.")
    correlation = np.abs(pd.DataFrame(train[:, columns]).corr(method="spearman").to_numpy())
    prepared = {}
    for cutoff in cutoffs:
        keep = []
        for i in range(len(columns)):
            if not np.any(correlation[i, keep] >= cutoff):
                keep.append(i)
        indices = tuple(map(int, columns[keep]))
        scaler = StandardScaler()
        prepared[cutoff] = PreparedSensors(scaler.fit_transform(train[:, indices]),
                                           scaler.transform(held[:, indices]), indices)
    return prepared


def _valence_vector(values: np.ndarray, size: int) -> np.ndarray:
    vector = np.asarray(values).reshape(-1)
    if len(vector) != size or not np.isin(vector, [0, 1]).all():
        raise ValueError("Expected aligned, frozen binary Valence codes.")
    return vector


def downstream_features(sensors: np.ndarray, valence: np.ndarray, approach: str) -> np.ndarray:
    """Append the exported binary code and, for A02, signed sensor interactions."""
    binary = _valence_vector(valence, len(sensors))
    if approach == "A01":
        return np.column_stack((sensors, binary))
    if approach == "A02":
        return np.column_stack((sensors, binary, sensors * (2.0 * binary[:, None] - 1.0)))
    raise ValueError(f"{approach} does not use explicit Valence columns.")


def conditioned_rbf(left: np.ndarray, right: np.ndarray, gamma: float, rho: float = 0.0,
                    left_valence: np.ndarray | None = None, right_valence: np.ndarray | None = None) -> np.ndarray:
    """Return a PSD RBF kernel times a convex combination of valid class kernels.

    The all-ones and same-class kernels are PSD. Their convex combination
    is PSD for rho in [0, 1], and the Schur product preserves PSD.
    """
    if not (0.0 <= rho <= 1.0 and np.isfinite(gamma) and gamma > 0):
        raise ValueError("Expected a finite valid conditioning strength and positive RBF gamma.")
    kernel = rbf_kernel(left, right, gamma=gamma)
    if rho == 0.0:
        return kernel
    left = _valence_vector(left_valence, len(left))
    right = _valence_vector(right_valence, len(right))
    return kernel * ((1.0 - rho) + rho * (left[:, None] == right[None, :]))


def fit_scores(sensors: PreparedSensors, train_y: np.ndarray, held_y: np.ndarray, candidate: dict, seed: int,
               valence: tuple[np.ndarray, np.ndarray] | None, *, outer: bool = False) -> tuple[Scores, dict, list[str]]:
    """Fit one candidate and evaluate only the requested training/held feature rows."""
    approach, parameters = candidate["approach"], candidate["parameters"]
    svm = candidate["model"] == "rbf_svm"
    train, held = sensors.train, sensors.held
    if approach in ("A01", "A02"):
        train = downstream_features(train, valence[0], approach)
        held = downstream_features(held, valence[1], approach)
    weights, details = normalised_class_weights(train_y, candidate["low_to_high_weight_ratio"])
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        if svm:
            rho = candidate["rho"] or 0.0
            train_valence, held_valence = valence if rho else (None, None)
            gamma = parameters["gamma"]
            # Validation/test kernels have one column per training observation in fit order.
            gram = conditioned_rbf(train, train, gamma, rho, train_valence, train_valence)
            cross = conditioned_rbf(held, train, gamma, rho, held_valence, train_valence)
            estimator = SVC(C=parameters["C"], kernel="precomputed", random_state=seed)
            estimator.fit(gram, train_y, sample_weight=weights)
            train_scores = estimator.decision_function(gram)
            held_scores = estimator.decision_function(cross)
            native = estimator.predict(cross)
        else:
            estimator = model_family("binary", "logistic").factory(seed, **parameters)
            estimator.fit(train, train_y, sample_weight=weights)
            train_scores = estimator.predict_proba(train)[:, 1] if outer else None
            held_scores = estimator.predict_proba(held)[:, 1]
            native = estimator.predict(held)
    if not np.isfinite(held_scores).all() or (train_scores is not None and not np.isfinite(train_scores).all()):
        raise ValueError("The Stage 3 classifier produced nonfinite scores.")
    diagnostics = sorted({f"{type(item.message).__name__}: {item.message}" for item in messages})
    return Scores(held_y, native, held_scores, train_scores), details, diagnostics
