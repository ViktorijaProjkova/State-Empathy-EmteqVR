"""Grouped inner-validation scoring, threshold choice and deterministic selection."""

import numpy as np

from .threshold_optimisation import BASE_THRESHOLDS, _rule


def threshold_grid(fits, cuts, svm):
    """Store fold-level BA only when both classes occur, and pool by class totals."""
    totals = np.array([np.bincount(fit.truth, minlength=2) for fit in fits])
    valid = (totals > 0).all(axis=1)
    if (totals.sum(axis=0) == 0).any() or valid.sum() < 2:
        raise ValueError("Grouped inner scoring requires both pooled classes and two valid BA blocks.")
    rows = []
    for cut in cuts:
        correct = np.array([np.bincount(fit.truth[_rule(fit, cut, svm)[0] == fit.truth], minlength=2)
                            for fit in fits])
        block = (correct[valid] / totals[valid]).mean(axis=1)
        block_scores = iter(block.tolist())
        rows.append({"cut": cut, "ba": float((correct.sum(axis=0) / totals.sum(axis=0)).mean()),
                     "block_sd": float(block.std(ddof=1)),
                     "block_ba": [next(block_scores) if eligible else None for eligible in valid]})
    return rows


def choose_cut(grid, svm, rule, plan):
    native = BASE_THRESHOLDS[svm]

    def distance(row):
        return round(abs(row["cut"] - native), 12)

    if rule == "near":
        maximum = max(row["ba"] for row in grid)
        eligible = [row for row in grid if maximum - row["ba"] <= plan["near_threshold_tolerance"] + 1e-12]
        return min(eligible, key=lambda row: (distance(row), -row["ba"], row["cut"]))

    penalty = plan["threshold_penalty"] if rule == "regularised" else 0.0
    scores = [row["ba"] - penalty * distance(row) for row in grid]
    best = max(scores)
    return min((row for row, score in zip(grid, scores, strict=True) if best - score <= 1e-12),
               key=lambda row: (distance(row), row["cut"]))


def choose_candidate(trials, rule, plan):
    """Select solely from inner results. Resolve numerical ties as in Iteration 3."""
    if rule == "simple":
        best = max(row["ba"] for row in trials)
        eligible = [row for row in trials if best - row["ba"] <= plan["simplicity_tolerance"] + 1e-12]
        return min(eligible, key=lambda row: (round(row["block_sd"], 12), *row["complexity"],
                                              not row["native"], row["order"]))
    penalty = float(rule) if isinstance(rule, float) else 0.0
    scores = [row["ba"] - penalty * row["block_sd"] for row in trials]
    best = max(scores)
    return min((row for row, score in zip(trials, scores, strict=True) if best - score <= 1e-12),
               key=lambda row: (not row["native"], row["order"]))
