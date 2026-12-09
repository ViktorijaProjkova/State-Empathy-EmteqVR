"""Nested participant-independent model selection for one baseline configuration."""

from dataclasses import dataclass
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from .data import KEYS, TARGET, by_scene_key
from .evaluation import primary_score, smaller_is_better
from .models import model_family
from .preprocessing import training_pipeline
from .sampling import training_sample
from .splits import OuterSplit, Split
from .targets import TargetDefinition


@dataclass(frozen=True)
class FoldData:
    """Prepared positional rows and scores for one training/holdout pair."""

    train_x: np.ndarray
    held_x: np.ndarray
    train_y: np.ndarray
    held_y: np.ndarray
    held_rows: np.ndarray
    boundaries: tuple[float, ...]


def _partition(
    split: Split, participants: np.ndarray, features: np.ndarray, scores: pd.Series,
    definition: TargetDefinition, valence: tuple[np.ndarray, np.ndarray] | None = None,
) -> FoldData:
    train_rows = np.flatnonzero(np.isin(participants, split.train))
    held_rows = np.flatnonzero(np.isin(participants, split.held_out))
    training = scores.iloc[train_rows]
    boundaries = definition.fit_boundaries(training)
    train_y = definition.encode(training, boundaries=boundaries)
    held_y = definition.encode(scores.iloc[held_rows], boundaries=boundaries)
    if definition.classes:
        train_y, held_y = train_y.cat.codes, held_y.cat.codes
    train_x, held_x = features[train_rows], features[held_rows]
    if valence is not None:
        train_x = np.column_stack((train_x, valence[0]))
        held_x = np.column_stack((held_x, valence[1]))
    return FoldData(train_x, held_x, train_y.to_numpy(),
                    held_y.to_numpy(), held_rows, boundaries)


def _fit_predict(
    partition: FoldData, definition: TargetDefinition, name: str, parameters: dict, seed: int,
    *, collect_scores: bool, balancing: str = "none",
) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    family = model_family(definition.task, name)
    nominal = definition.task in {"binary", "multiclass"}
    y_train = partition.train_y
    constructor = family.factory
    if nominal:
        # Some estimators require dense codes even if a fixed class is absent.
        ranks, y_train = np.unique(y_train, return_inverse=True)
        if len(ranks) == 1:
            constructor = lambda seed, **parameters: DummyClassifier(strategy="prior")
    if definition.task == "ordinal":
        parameters = {**parameters, "n_classes": len(definition.classes)}
    model = training_pipeline(constructor(seed, **parameters), scale=family.scale)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        held_x = partition.held_x
        if balancing == "none":
            model.fit(partition.train_x, y_train)
        else:
            if definition.task != "binary":
                raise ValueError("This balancing experiment supports only binary classification.")
            # Learn the same imputation and scaling statistics from the original training
            # rows. Apply balancing only at the estimator fit, after preprocessing.
            transform = model[:-1]
            train_x = transform.fit_transform(partition.train_x)
            rows, weights, _ = training_sample(y_train, balancing, seed)
            model = model[-1]
            fit_options = {} if weights is None else {"sample_weight": weights}
            model.fit(train_x[rows], y_train[rows], **fit_options)
            held_x = transform.transform(held_x)
        prediction = np.asarray(model.predict(held_x)).reshape(-1)
    if nominal:
        prediction = ranks[prediction.astype(int)]
    scores = {}
    if collect_scores and definition.classes:
        model_classes = np.asarray(model.classes_, dtype=int)
        if nominal:
            model_classes = ranks[model_classes]
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(held_x)
            scores = {f"probability_class_{rank}": np.zeros(len(prediction)) for rank in range(len(definition.classes))}
            scores.update({f"probability_class_{rank}": probabilities[:, j]
                           for j, rank in enumerate(model_classes)})
        elif hasattr(model, "decision_function"):
            values = model.decision_function(held_x)
            if values.ndim == 1:
                scores["decision_score_class_1"] = values
            else:
                scores.update({f"decision_score_class_{rank}": values[:, j]
                               for j, rank in enumerate(model_classes)})
    diagnostics = sorted({f"{type(warning.message).__name__}: {warning.message}" for warning in recorded})
    return prediction, scores, diagnostics


def train_outer_fold(
    frame: pd.DataFrame, features: np.ndarray, fold: OuterSplit,
    definition: TargetDefinition, model: str, candidates: tuple[dict, ...], seed: int,
    *, valence_by_split: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    balancing: str = "none",
) -> tuple[pd.DataFrame, dict]:
    """Tune on pooled inner holdouts, then refit with the outer-training target boundary."""
    started = perf_counter()
    participants = frame[KEYS[0]].to_numpy()
    scores = frame[TARGET]
    def partition(split):
        valence = valence_by_split[split.name] if valence_by_split is not None else None
        return _partition(split, participants, features, scores, definition, valence)

    inner_parts = [partition(split) for split in fold.inner]
    pooled_inner_truth = np.concatenate([part.held_y for part in inner_parts])
    diagnostics = set()
    inner_scores = []
    for parameters in candidates:
        predictions = []
        for part in inner_parts:
            prediction, _, messages = _fit_predict(
                part, definition, model, parameters, seed, collect_scores=False, balancing=balancing,
            )
            predictions.append(prediction)
            diagnostics.update(messages)
        score = primary_score(definition.task, pooled_inner_truth, np.concatenate(predictions), len(definition.classes))
        inner_scores.append({"parameters": parameters, "pooled_inner_primary": score})
    valid = [i for i, item in enumerate(inner_scores) if item["pooled_inner_primary"] is not None]
    if not valid:
        raise ValueError("The pooled inner holdouts do not support the primary metric.")
    select = min if smaller_is_better(definition.task) else max
    selected = select(valid, key=lambda i: inner_scores[i]["pooled_inner_primary"])

    outer = partition(fold.outer)
    prediction, strengths, messages = _fit_predict(
        outer, definition, model, candidates[selected], seed, collect_scores=True, balancing=balancing,
    )
    diagnostics.update(messages)
    held = frame.iloc[outer.held_rows][KEYS + [TARGET]].copy()
    held["outer_fold"] = fold.outer.name
    held["encoded_target"] = outer.held_y
    held["prediction"] = prediction
    if definition.classes:
        classes = np.array(definition.classes)
        held["target_label"] = classes[outer.held_y.astype(int)]
        held["prediction_label"] = classes[prediction.astype(int)]
    for name, values in strengths.items():
        held[name] = values
    for i, threshold in enumerate(outer.boundaries, 1):
        held[f"target_boundary_{i}"] = threshold
    metadata = {
        "outer_fold": fold.outer.name,
        "outer_boundaries": list(outer.boundaries),
        "inner_boundaries": {split.name: list(part.boundaries) for split, part in zip(fold.inner, inner_parts)},
        "selected_parameters": candidates[selected], "selected_candidate_index": selected,
        "pooled_inner_primary": inner_scores[selected]["pooled_inner_primary"],
        "candidate_scores": inner_scores, "warnings": sorted(diagnostics),
        "duration_seconds": perf_counter() - started,
    }
    if balancing != "none":
        metadata["balancing"] = {
            "strategy": balancing,
            "outer_training": training_sample(outer.train_y, balancing, seed)[2],
            "inner_training": {
                split.name: training_sample(part.train_y, balancing, seed)[2]
                for split, part in zip(fold.inner, inner_parts)
            },
        }
    return held, metadata


def verify_predictions(frame: pd.DataFrame, predictions: pd.DataFrame, folds: tuple[OuterSplit, ...]) -> None:
    """Require one prediction per original scene from its designated held-out fold."""
    observed = by_scene_key(predictions)
    reference = by_scene_key(frame)
    pd.testing.assert_series_equal(observed[TARGET], reference[TARGET], check_exact=True)
    expected_fold = {person: fold.outer.name for fold in folds for person in fold.outer.held_out}
    if not observed["outer_fold"].eq(observed.index.get_level_values(KEYS[0]).map(expected_fold)).all():
        raise ValueError("A held-out prediction belongs to the wrong outer partition.")
    if not np.isfinite(observed["prediction"]).all():
        raise ValueError("Each original scene must have a finite held-out prediction.")
