"""Baseline estimator factories and ordinal models that respect rank order."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.svm import LinearSVC, LinearSVR, SVC, SVR
import warnings


def _median_prediction(probabilities: np.ndarray) -> np.ndarray:
    return (np.cumsum(probabilities, axis=1)[:, :-1] < 0.5).sum(axis=1)


class OrdinalMedian(ClassifierMixin, BaseEstimator):
    """Predict the training median class, minimizing absolute rank error."""

    def __init__(self, n_classes: int = 3):
        self.n_classes = n_classes

    def fit(self, X, y):
        self.classes_ = np.arange(self.n_classes)
        self.probabilities_ = np.bincount(y, minlength=self.n_classes) / len(y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return np.broadcast_to(self.probabilities_, (len(X), self.n_classes))

    def predict(self, X) -> np.ndarray:
        return _median_prediction(self.predict_proba(X))


class OrdinalLogistic(ClassifierMixin, BaseEstimator):
    """Fit a regularized proportional-odds model with ordered intercepts."""

    def __init__(self, alpha: float = 0.1, n_classes: int = 3):
        self.alpha = alpha
        self.n_classes = n_classes

    def fit(self, X, y):
        self.classes_ = np.arange(self.n_classes)
        n_features = X.shape[1]
        n_thresholds = self.n_classes - 1
        target_edges = np.searchsorted(self.classes_, y)
        has_upper = target_edges < n_thresholds
        has_lower = target_edges > 0

        def objective(parameters):
            coefficients = parameters[:n_features]
            gaps = np.exp(parameters[n_features + 1:])
            thresholds = parameters[n_features] + np.r_[0.0, np.cumsum(gaps)]
            links = expit(np.r_[-np.inf, thresholds, np.inf][None, :] - (X @ coefficients)[:, None])
            i = np.arange(len(y))
            lower = links[i, target_edges]
            upper = links[i, target_edges + 1]
            probability = (upper - lower).clip(min=1e-15)
            lower_gradient = lower * (1 - lower) / probability
            upper_gradient = upper * (1 - upper) / probability
            cut_gradient = (
                np.bincount(target_edges[has_lower] - 1, weights=lower_gradient[has_lower], minlength=n_thresholds)
                - np.bincount(target_edges[has_upper], weights=upper_gradient[has_upper], minlength=n_thresholds)
            ) / len(y)
            slope_gradient = X.T @ (upper_gradient - lower_gradient) / len(y) + self.alpha * coefficients
            loss = -np.log(probability).mean() + self.alpha * (coefficients @ coefficients) / 2
            gradient = np.r_[slope_gradient, cut_gradient.sum(), gaps * np.cumsum(cut_gradient[:0:-1])[::-1]]
            return loss, gradient

        counts = np.bincount(y, minlength=self.n_classes) + 0.5
        cumulative = np.cumsum(counts)[:-1] / counts.sum()
        cut_points = np.log(cumulative / (1 - cumulative))
        initial = np.r_[np.zeros(n_features), cut_points[0], np.log(np.diff(cut_points))]
        limits = [(None, None)] * (n_features + 1) + [(-8, 6)] * (n_thresholds - 1)
        result = minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=limits,
                          options={"maxiter": 400, "ftol": 1e-9})
        if not result.success:
            warnings.warn(str(result.message), ConvergenceWarning, stacklevel=2)
        self.coef_ = result.x[:n_features]
        self.cut_points_ = result.x[n_features] + np.r_[0.0, np.cumsum(np.exp(result.x[n_features + 1:]))]
        return self

    def predict_proba(self, X) -> np.ndarray:
        cumulative = expit(self.cut_points_[None, :] - (X @ self.coef_)[:, None])
        return np.diff(cumulative, axis=1, prepend=0.0, append=1.0)

    def predict(self, X) -> np.ndarray:
        return _median_prediction(self.predict_proba(X))


class CumulativeThreshold(ClassifierMixin, BaseEstimator):
    """Fit a separate binary logit at each threshold and project crossings monotonically."""

    def __init__(self, C: float = 1.0, n_classes: int = 3, random_state: int = 42):
        self.C = C
        self.n_classes = n_classes
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.arange(self.n_classes)
        self.estimators_ = []
        for threshold in self.classes_[:-1]:
            exceeds = (y > threshold).astype(int)
            model = (
                LogisticRegression(C=self.C, max_iter=1000, random_state=self.random_state)
                if len(np.unique(exceeds)) == 2 else DummyClassifier(strategy="prior")
            )
            self.estimators_.append(model.fit(X, exceeds))
        return self

    def predict_proba(self, X) -> np.ndarray:
        columns = []
        for model in self.estimators_:
            classes = list(model.classes_)
            columns.append(model.predict_proba(X)[:, classes.index(1)] if 1 in classes else np.zeros(len(X)))
        exceedance = np.column_stack(columns)
        for row in np.flatnonzero((np.diff(exceedance, axis=1) > 0).any(axis=1)):
            exceedance[row] = isotonic_regression(exceedance[row], increasing=False)
        return -np.diff(exceedance, axis=1, prepend=1.0, append=0.0)

    def predict(self, X) -> np.ndarray:
        return _median_prediction(self.predict_proba(X))


@dataclass(frozen=True)
class ModelFamily:
    """Hold a task-specific constructor, display label and scaling requirement."""

    label: str
    factory: Callable
    scale: bool = False


def _xgboost(is_classifier: bool, seed: int, **parameters):
    from xgboost import XGBClassifier, XGBRegressor

    estimator = XGBClassifier if is_classifier else XGBRegressor
    return estimator(tree_method="hist", max_bin=32, n_jobs=1, random_state=seed, **parameters)


def _catboost(is_classifier: bool, seed: int, **parameters):
    from catboost import CatBoostClassifier, CatBoostRegressor

    estimator = CatBoostClassifier if is_classifier else CatBoostRegressor
    return estimator(thread_count=1, random_seed=seed, verbose=False, allow_writing_files=False,
                     border_count=32, **parameters)


def _seeded(estimator: Callable, **defaults) -> Callable:
    return lambda seed, **parameters: estimator(random_state=seed, **defaults, **parameters)


REGRESSION = {
    "dummy": ModelFamily("Dummy median", lambda seed, **p: DummyRegressor(strategy="median", **p)),
    "ridge": ModelFamily("Ridge", lambda seed, **p: Ridge(**p), True),
    "elastic_net": ModelFamily("Elastic net", _seeded(ElasticNet, max_iter=12000), True),
    "linear_svr": ModelFamily("Linear SVR", _seeded(LinearSVR, dual="auto", max_iter=10000), True),
    "rbf_svr": ModelFamily("RBF SVR", lambda seed, **p: SVR(kernel="rbf", **p), True),
    "random_forest": ModelFamily("Random forest", _seeded(RandomForestRegressor, n_jobs=1)),
    "extra_trees": ModelFamily("Extra trees", _seeded(ExtraTreesRegressor, n_jobs=1)),
    "xgboost": ModelFamily("XGBoost", lambda seed, **p: _xgboost(False, seed, **p)),
    "catboost": ModelFamily("CatBoost", lambda seed, **p: _catboost(False, seed, **p)),
}
NOMINAL = {
    "dummy": ModelFamily("Dummy majority", lambda seed, **p: DummyClassifier(strategy="most_frequent", **p)),
    "logistic": ModelFamily("Logistic regression", _seeded(LogisticRegression, max_iter=1000), True),
    "linear_svm": ModelFamily("Linear SVM", _seeded(LinearSVC, dual="auto", max_iter=10000), True),
    "rbf_svm": ModelFamily("RBF SVM", _seeded(SVC, kernel="rbf", decision_function_shape="ovr"), True),
    "random_forest": ModelFamily("Random forest", _seeded(RandomForestClassifier, n_jobs=1)),
    "extra_trees": ModelFamily("Extra trees", _seeded(ExtraTreesClassifier, n_jobs=1)),
    "xgboost": ModelFamily("XGBoost", lambda seed, **p: _xgboost(True, seed, **p)),
    "catboost": ModelFamily("CatBoost", lambda seed, **p: _catboost(True, seed, **p)),
}
ORDINAL = {
    "dummy": ModelFamily("Dummy median rank", lambda seed, **p: OrdinalMedian(**p)),
    "ordinal_logistic": ModelFamily("Ordinal logistic", lambda seed, **p: OrdinalLogistic(**p), True),
    "cumulative_threshold": ModelFamily("Cumulative thresholds", _seeded(CumulativeThreshold), True),
}
MODELS = {"regression": REGRESSION, "binary": NOMINAL, "multiclass": NOMINAL, "ordinal": ORDINAL}


def model_family(task: str, name: str) -> ModelFamily:
    """Resolve an estimator only within its supported task."""
    try:
        return MODELS[task][name]
    except KeyError as exc:
        raise ValueError(f"Model {name!r} is unsupported for {task!r}.") from exc
