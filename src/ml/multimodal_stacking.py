"""Participant-disjoint modality-score generation for nested Empathy stacking."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import combinations
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from .io import fingerprint
from .splits import OuterSplit, Split, _verify_inner
from .threshold_optimisation import SCORE_COLUMNS
from .training import FoldData, _fit_predict


@dataclass(frozen=True)
class MetaPartition:
    train_rows: np.ndarray
    held_rows: np.ndarray
    train_scores: np.ndarray
    held_scores: np.ndarray


@dataclass(frozen=True)
class MetaSource:
    # Each training block receives scores from an explicitly named base fit.
    training: tuple[tuple[tuple[int, ...], str], ...]
    held: str


def crossfit_plan(fold: OuterSplit) -> tuple[dict[str, Split], dict[str, MetaSource]]:
    """Derive all base fits by omitting zero, one or two saved inner blocks."""
    outer = fold.outer
    _verify_inner(fold.inner, outer.train)
    if set(outer.train) & set(outer.held_out):
        raise ValueError("The outer holdout overlaps outer training participants.")
    producers = {outer.name: outer, **{split.name: split for split in fold.inner}}
    pairs = {}
    for first, second in combinations(fold.inner, 2):
        held = tuple(sorted(first.held_out + second.held_out))
        name = f"omit_{first.name}_{second.name}"
        producers[name] = Split(name, tuple(person for person in outer.train if person not in held), held)
        pairs[frozenset((first.name, second.name))] = name
    sources = {outer.name: MetaSource(tuple((split.held_out, split.name) for split in fold.inner), outer.name)}
    for inner in fold.inner:
        sources[inner.name] = MetaSource(tuple(
            (other.held_out, pairs[frozenset((inner.name, other.name))]) for other in fold.inner if other != inner
        ), inner.name)
    verify_meta_sources(fold, producers, sources)
    return producers, sources


def verify_meta_sources(fold: OuterSplit, producers: dict[str, Split], sources: dict[str, MetaSource]) -> None:
    """Require exact label-fit membership for every meta-training and held-out producer."""
    outer_held = set(fold.outer.held_out)
    for split in producers.values():
        if set(split.train) & (set(split.held_out) | outer_held):
            raise ValueError(f"A modality fit would use held-out participants in {split.name}.")
    for split in (fold.outer, *fold.inner):
        source = sources[split.name]
        training = set(split.train)
        served = [person for block, _ in source.training for person in block]
        if sorted(served) != sorted(training):
            raise ValueError(f"Incomplete or duplicate meta-training participants in {split.name}.")
        held = producers[source.held]
        if set(held.train) != training or set(held.held_out) != set(split.held_out):
            raise ValueError(f"Meta-held scores must come from the full parent training set in {split.name}.")
        for block, producer in source.training:
            fit = producers[producer]
            if set(fit.train) != training - set(block) or not set(block).issubset(fit.held_out):
                raise ValueError(f"Meta-training scores use an invalid base fit in {split.name}.")


def positional_rows(participants: np.ndarray, subset: tuple[int, ...]) -> np.ndarray:
    return np.flatnonzero(np.isin(participants, subset))


def sensor_indices(train: np.ndarray, preparation: str, cutoff: float) -> tuple[int, ...]:
    """Filter in manifest order. Retain one input for an entirely constant modality."""
    if preparation not in ("redundancy", "correlation"):
        raise ValueError(f"Unsupported sensor preparation {preparation}.")
    x = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(train)
    variable = np.flatnonzero(np.ptp(x, axis=0) > 0)
    if not len(variable):
        return (0,)
    _, first = np.unique(x[:, variable], axis=1, return_index=True)
    columns = variable[np.sort(first)]
    if preparation == "redundancy" or len(columns) == 1:
        return tuple(map(int, columns))
    correlation = pd.DataFrame(x[:, columns]).corr(method="spearman").abs().to_numpy()
    keep = []
    for column in range(len(columns)):
        if not np.any(correlation[column, keep] >= cutoff):
            keep.append(column)
    return tuple(map(int, columns[keep]))


def empirical_score(train: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Interpolate held base scores against original fit-row midrank percentiles."""
    scores, counts = np.unique(train, return_counts=True)
    rank = (np.cumsum(counts) - counts / 2) / len(train)
    return np.interp(held, scores, rank, left=0, right=1)


def fit_modality_scores(part: FoldData, spec: dict, definition, seed: int, cutoff: float) -> tuple[np.ndarray, int, list[str]]:
    columns = sensor_indices(part.train_x, spec["preparation"], cutoff)
    original = part.train_x[:, columns]
    scored = replace(part, train_x=original, held_x=np.concatenate((part.held_x[:, columns], original)))
    _, scores, messages = _fit_predict(scored, definition, spec["model"], spec["parameters"], seed,
                                       collect_scores=True, balancing=spec["balancing"])
    raw = scores[SCORE_COLUMNS[spec["model"] == "rbf_svm"]]
    if not np.isfinite(raw).all():
        raise ValueError("A modality estimator returned nonfinite Empathy scores.")
    n_held = len(part.held_rows)
    return empirical_score(raw[n_held:], raw[:n_held]), len(columns), messages


def crossfit_modalities(participants: np.ndarray, fold: OuterSplit, profile: dict, model_inputs: dict[str, np.ndarray],
                        target: np.ndarray, definition, seed: int, cutoff: float,
                        scorer: Callable = fit_modality_scores,
                        selected_splits: tuple[str, ...] | None = None,
                        cache: dict | None = None) -> tuple[dict[str, MetaPartition], dict]:
    """Fit each unique producer once and assemble cross-fitted columns in dataset order."""
    producers, sources = crossfit_plan(fold)
    row_ids = {name: (positional_rows(participants, split.train), positional_rows(participants, split.held_out))
               for name, split in producers.items()}
    selected = {name: value for name, value in sources.items() if selected_splits is None or name in selected_splits}
    if not selected or (selected_splits is not None and set(selected) != set(selected_splits)):
        raise ValueError("Select existing fusion partitions to score.")
    needed = {producer for source in selected.values() for _, producer in source.training} | {
        source.held for source in selected.values()
    }
    cache = {} if cache is None else cache
    predictions, columns_used = {}, {}
    warnings = set()
    fit_count = 0
    for name, (train, held) in row_ids.items():
        if name not in needed:
            continue
        key = fingerprint({
            "producer": asdict(producers[name]), "train_rows": train.tolist(), "held_rows": held.tolist(),
            "profile": profile, "seed": seed, "cutoff": cutoff, "train_target": target[train].tolist(),
            "sensors": [(group, matrix.shape[1], sha256(matrix[np.r_[train, held]].tobytes()).hexdigest())
                        for group, matrix in model_inputs.items()],
        })
        if key not in cache:
            columns, counts, messages = [], [], set()
            for matrix in model_inputs.values():
                partition = FoldData(matrix[train], matrix[held], target[train], target[held], held, definition.boundaries)
                score, count, diagnostics = scorer(partition, profile, definition, seed, cutoff)
                columns.append(score)
                counts.append(count)
                messages.update(diagnostics)
            cache[key] = (np.column_stack(columns), counts, sorted(messages))
            fit_count += len(model_inputs)
        predictions[name], columns_used[name], messages = cache[key]
        warnings.update(messages)
        if predictions[name].shape != (len(held), len(model_inputs)) or not np.isfinite(predictions[name]).all():
            raise ValueError(f"Incomplete modality scores in {name}.")
    output = {}
    for split_name, source in selected.items():
        train, held = row_ids[source.held]
        crossfit = np.full((len(participants), len(model_inputs)), np.nan)
        for block, producer in source.training:
            score_rows = row_ids[producer][1]
            mask = np.isin(participants[score_rows], block)
            crossfit[score_rows[mask]] = predictions[producer][mask]
        if not np.isfinite(crossfit[train]).all() or np.flatnonzero(np.isfinite(crossfit[:, 0])).tolist() != train.tolist():
            raise ValueError(f"Incomplete or extra meta-training scores for {split_name}.")
        output[split_name] = MetaPartition(train, held, crossfit[train], predictions[source.held])
    details = {
        "fit_count": fit_count, "scored_producers": sorted(needed),
        "profile": profile, "modalities": list(model_inputs), "selected_feature_counts": columns_used,
        "warnings": sorted(warnings),
        "score_sha256": {name: fingerprint({"train_rows": part.train_rows.tolist(), "held_rows": part.held_rows.tolist(),
                                            "train_scores": part.train_scores.tolist(), "held_scores": part.held_scores.tolist()})
                         for name, part in output.items()},
    }
    return output, details


def source_manifest(fold: OuterSplit) -> dict:
    producers, sources = crossfit_plan(fold)
    return {"producers": {name: asdict(split) for name, split in producers.items()},
            "meta_sources": {name: asdict(source) for name, source in sources.items()}}
