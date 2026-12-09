"""Deterministic training-only balancing for binary empathy models."""

import numpy as np

BALANCING_STRATEGIES = ("class_weight", "random_oversampling")


def training_sample(
    labels: np.ndarray, strategy: str, seed: int,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Return training row indices and optional weights from this partition's labels."""
    classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if not np.array_equal(classes, [0, 1]):
        raise ValueError("Class balancing requires both binary target classes in the training partition.")
    rows = np.arange(len(labels))
    weights = None
    class_weights = None
    effective = counts
    if strategy == "class_weight":
        class_weights = len(labels) / (2 * counts)
        weights = class_weights[inverse]
    elif strategy == "random_oversampling":
        minority = int(np.argmin(counts))
        extra = np.random.default_rng(seed).choice(
            rows[inverse == minority], size=int(counts.max() - counts.min()), replace=True,
        )
        rows = np.concatenate([rows, extra])
        effective = np.bincount(labels[rows], minlength=2)
    else:
        raise ValueError(f"Unsupported training strategy {strategy}.")
    return rows, weights, {
        "observed_counts": counts.tolist(), "fitted_counts": effective.tolist(),
        "class_weights": class_weights.tolist() if class_weights is not None else None,
    }
