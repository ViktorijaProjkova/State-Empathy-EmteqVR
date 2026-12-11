"""Participant-disjoint Stage 3 score producers and calibration."""

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from .io import fingerprint
from .joint_optimisation import DEFINITION, _fit_scores
from .multimodal_stacking import MetaPartition, crossfit_plan, empirical_score, positional_rows, sensor_indices
from .training import FoldData


def standardised_score(train, held, *, logistic=False):
    """Use High-oriented margins, logistic logits or tree probabilities."""
    if logistic:
        train, held = (logit(np.clip(values, 1e-8, 1 - 1e-8)) for values in (train, held))
    scale = train.std()
    if scale <= 1e-10:
        return np.zeros_like(held, dtype=float)
    return (held - train.mean()) / scale


def calibration_plan(producer, fold):
    """Each calibration prediction excludes its receiving and enclosing participants."""
    allowed = set(producer.train)
    blocks = [block.held_out for block in fold.inner if set(block.held_out) <= allowed]
    supplied = [person for block in blocks for person in block]
    if sorted(supplied) != sorted(allowed) or len(blocks) < 2 or allowed & set(producer.held_out):
        raise ValueError("Calibration producers require a union of disjoint saved training blocks.")
    return [(tuple(sorted(allowed - set(block))), block) for block in blocks]


@dataclass
class ScoreBank:
    """Share fits across score representations and both experimental arms."""

    participants: np.ndarray
    target: np.ndarray
    fold: object
    seed: int
    cutoff: float
    sigmoid_c: float
    raw: dict = field(default_factory=dict, init=False)
    transformed: dict = field(default_factory=dict, init=False)
    metas: dict = field(default_factory=dict, init=False)
    calibration_audit: dict = field(default_factory=dict, init=False)
    rows: dict = field(default_factory=dict, init=False)
    warnings: set = field(default_factory=set, init=False)

    def __post_init__(self):
        self.producers, self.sources = crossfit_plan(self.fold)

    def row_ids(self, people):
        if people not in self.rows:
            self.rows[people] = positional_rows(self.participants, people)
        return self.rows[people]

    def raw_scores(self, spec, matrices, train_people, held_people):
        train, held = self.row_ids(train_people), self.row_ids(held_people)
        if set(train_people) & (set(held_people) | set(self.fold.outer.held_out)):
            raise ValueError("A Stage 3 sensor producer includes an excluded participant.")
        if set(np.unique(self.target[train])) != {0, 1}:
            raise ValueError("Stage 3 score orientation requires both declared target classes.")
        key = (train_people, held_people, fingerprint(spec), tuple(matrices))
        if key not in self.raw:
            references, predictions = [], []
            for matrix in matrices.values():
                prep = spec["preparation"]
                cols = slice(None) if prep == "all" else sensor_indices(matrix[train], prep, self.cutoff)
                part = FoldData(matrix[train][:, cols], matrix[held][:, cols], self.target[train], self.target[held],
                                held, DEFINITION.boundaries)
                scores, messages = _fit_scores(part, spec, self.seed, training_reference=True)
                references.append(scores.train)
                predictions.append(scores.held)
                self.warnings.update(messages)
            self.raw[key] = tuple(zip(references, predictions, strict=True))
        return self.raw[key]

    def scores(self, spec, matrices, producer, representation, name):
        key = (producer.name, representation, name)
        if key in self.transformed:
            return self.transformed[key]

        def standardized_columns(raw):
            return np.column_stack([standardised_score(train, held, logistic=spec["model"] == "logistic")
                                    for train, held in raw])

        raw = self.raw_scores(spec, matrices, producer.train, producer.held_out)
        if representation == "percentile":
            result = np.column_stack([empirical_score(train, held) for train, held in raw])
        else:
            result = standardized_columns(raw)
        if representation == "sigmoid":
            design = calibration_plan(producer, self.fold)
            fits, rows = [], []
            for fit, receiving in design:
                # Each fit scores all omitted inner blocks so its raw predictions
                # can also supply a sibling producer with the same training set.
                omitted = tuple(sorted(set(self.fold.outer.train) - set(fit)))
                held = self.row_ids(omitted)
                mask = np.isin(self.participants[held], receiving)
                fits.append(standardized_columns(self.raw_scores(spec, matrices, fit, omitted))[mask])
                rows.extend(held[mask])
            y = self.target[rows]
            if set(np.unique(y)) != {0, 1} or sorted(rows) != self.row_ids(producer.train).tolist():
                raise ValueError("Sigmoid labels must cover exactly the producer training scenes of both classes.")
            oof = np.concatenate(fits)
            result = np.column_stack([
                LogisticRegression(C=self.sigmoid_c, random_state=self.seed).fit(oof[:, [i]], y)
                .predict_proba(result[:, [i]])[:, 1] for i in range(result.shape[1])
            ])
            self.calibration_audit[producer.name] = design
        if not np.isfinite(result).all():
            raise ValueError("A Stage 3 producer returned a nonfinite score.")
        self.transformed[key] = result
        return result

    def meta(self, spec, matrices, split, representation, name):
        key = (split.name, representation, name)
        if key not in self.metas:
            source = self.sources[split.name]
            train, held = self.row_ids(split.train), self.row_ids(split.held_out)
            crossfit = np.full((len(self.participants), len(matrices)), np.nan)
            for block, producer_name in source.training:
                producer = self.producers[producer_name]
                scored_rows = self.row_ids(producer.held_out)
                mask = np.isin(self.participants[scored_rows], block)
                crossfit[scored_rows[mask]] = self.scores(spec, matrices, producer, representation, name)[mask]
            if np.flatnonzero(np.isfinite(crossfit[:, 0])).tolist() != train.tolist():
                raise ValueError("Cross-fitted scores do not cover exactly the receiving training partition.")
            self.metas[key] = MetaPartition(train, held, crossfit[train],
                                            self.scores(spec, matrices, self.producers[source.held], representation, name))
        return self.metas[key]
