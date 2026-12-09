"""Evaluate pooled held-out predictions with a fixed target class order."""

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

PRIMARY_METRICS = {
    "regression": "mae", "binary": "balanced_accuracy",
    "multiclass": "balanced_accuracy", "ordinal": "mean_absolute_rank_error",
}


def smaller_is_better(task: str) -> bool:
    """Return whether to minimize the task's primary metric."""
    return task in {"regression", "ordinal"}


def _confusion(observed: np.ndarray, predicted: np.ndarray, size: int) -> np.ndarray:
    if not np.isin(observed, np.arange(size)).all() or not np.isin(predicted, np.arange(size)).all():
        raise ValueError("Class ranks must belong to the configured class order.")
    return np.bincount(size * observed.astype(int) + predicted.astype(int), minlength=size**2).reshape(size, size)


def primary_score(task: str, observed: np.ndarray, predicted: np.ndarray, size: int) -> float | None:
    """Score a complete held-out pool. Balanced accuracy requires every true class."""
    if smaller_is_better(task):
        return float(np.abs(observed - predicted).mean())
    matrix = _confusion(observed, predicted, size)
    support = matrix.sum(axis=1)
    if np.any(support == 0):
        return None
    return float((matrix.diagonal() / support).mean())


def evaluate(
    task: str, observed: np.ndarray, predicted: np.ndarray, classes: tuple[str, ...] = (),
    binary_scores: np.ndarray | None = None,
) -> dict:
    """Return aggregate metrics, class support and confusion counts where applicable."""
    if len(observed) != len(predicted) or not len(observed):
        raise ValueError("Evaluation requires nonempty aligned observations and predictions.")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError("Evaluation inputs must be finite.")
    if task == "regression":
        difference = observed - predicted
        spread = ((observed - observed.mean())**2).sum()
        can_correlate = np.ptp(observed) > 0 and np.ptp(predicted) > 0
        return {
            "mae": float(np.abs(difference).mean()),
            "rmse": float(np.sqrt((difference**2).mean())),
            "r2": float(1 - (difference**2).sum() / spread) if spread else None,
            "pearson": float(pearsonr(observed, predicted).statistic) if can_correlate else None,
            "spearman": float(spearmanr(observed, predicted).statistic) if can_correlate else None,
            "median_absolute_error": float(np.median(np.abs(difference))),
        }

    matrix = _confusion(observed, predicted, len(classes))
    tp, support, predicted_support = matrix.diagonal(), matrix.sum(axis=1), matrix.sum(axis=0)
    precision = np.divide(tp, predicted_support, out=np.zeros(len(classes)), where=predicted_support > 0)
    recall = np.divide(tp, support, out=np.zeros(len(classes)), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted_support, out=np.zeros(len(classes)),
                   where=support + predicted_support > 0)
    complete = (support > 0).all()
    metrics = {
        "balanced_accuracy": float(recall.mean()) if complete else None,
        "macro_f1": float(f1.mean()) if complete else None,
        "weighted_f1": float(np.average(f1, weights=support)),
        "accuracy": float(tp.sum() / support.sum()),
        "per_class": {label: {
            "support": int(support[i]), "predicted_support": int(predicted_support[i]),
            "precision": float(precision[i]), "recall": float(recall[i]) if support[i] else None,
            "f1": float(f1[i]) if support[i] else None,
        } for i, label in enumerate(classes)},
        "class_order": list(classes), "confusion_matrix": matrix.tolist(),
    }
    if task == "binary":
        valid_auc = binary_scores is not None and len(binary_scores) == len(observed) and np.isfinite(binary_scores).all()
        metrics.update(
            precision=float(precision[1]),
            recall=float(recall[1]) if support[1] else None,
            specificity=float(recall[0]) if support[0] else None,
            roc_auc=float(roc_auc_score(observed, binary_scores)) if complete and valid_auc else None,
        )
    if task == "ordinal":
        distance = np.abs(observed - predicted)
        metrics.update(
            mean_absolute_rank_error=float(distance.mean()),
            quadratic_weighted_kappa=float(
                cohen_kappa_score(observed, predicted, labels=np.arange(len(classes)), weights="quadratic")
            ) if len(np.unique(np.r_[observed, predicted])) > 1 else None,
            adjacent_category_error_rate=float(np.mean(distance == 1)),
            two_category_error_rate=float(np.mean(distance == 2)),
        )
    return metrics
