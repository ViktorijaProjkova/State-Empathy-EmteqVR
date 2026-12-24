"""Local TabPFN with a pinned checkpoint and a checked query policy."""

import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .sampling import training_sample
from .threshold_optimisation import Scores


def fit_tabpfn(part, spec, settings, checkpoint: Path, seed: int, valence: bool, *, check_queries=False):
    """Score only after supplying the labelled context from the current fit partition."""
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not checkpoint.is_file():
        raise FileNotFoundError("The pinned TabPFN checkpoint must be present before fitting.")
    from tabpfn import TabPFNClassifier

    rows = np.arange(len(part.train_y))
    if spec["balancing"] == "random_oversampling":
        rows, _, _ = training_sample(part.train_y, spec["balancing"], seed)
    elif spec["balancing"] != "none":
        raise ValueError("TabPFN uses native context or training-only oversampling.")
    model = TabPFNClassifier(
        model_path=checkpoint, device="cpu", n_estimators=settings["n_estimators"], auto_scale_n_estimators=False,
        random_state=seed,
        categorical_features_indices=[part.train_x.shape[1] - 1] if valence else [],
        fit_mode="fit_with_cache", n_preprocessing_jobs=1,
        inference_config={"FINGERPRINT_FEATURE": False},
    )
    timed = perf_counter()
    model.fit(part.train_x[rows], part.train_y[rows])
    if list(model.classes_) != [0, 1]:
        raise ValueError("TabPFN must score the High empathy class as class 1.")
    score = model.predict_proba(part.held_x)[:, 1]
    details = {"context_rows": len(rows), "fit_and_predict_seconds": perf_counter() - timed}
    if check_queries:
        ids = np.unique(np.linspace(0, len(score) - 1, min(len(score), 4), dtype=int))
        individual = np.array([model.predict_proba(part.held_x[[j]])[0, 1] for j in ids])
        reversed_scores = model.predict_proba(part.held_x[::-1].copy())[::-1, 1]
        difference = float(max(np.max(np.abs(score[ids] - individual)), np.max(np.abs(score - reversed_scores))))
        details["max_query_batch_difference"] = difference
        if difference > settings["batch_invariance_atol"]:
            raise ValueError(f"TabPFN query invariance check failed (maximum change {difference:.6g}).")
    if not np.isfinite(score).all():
        raise ValueError("TabPFN returned nonfinite probabilities.")
    return Scores(part.held_y, (score > 0.5).astype(int), score), details
