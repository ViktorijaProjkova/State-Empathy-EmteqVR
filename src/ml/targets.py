"""Candidate state empathy targets and descriptive class coverage."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import SCORE_LIMITS


@dataclass(frozen=True)
class TargetDefinition:
    """Describe a target and the rule for its lower-inclusive class boundaries."""

    identifier: str
    label: str
    task: str
    classes: tuple[str, ...] = ()
    boundaries: tuple[float, ...] = ()
    quantiles: tuple[float, ...] = ()
    rationale: str = ""

    def fit_boundaries(self, training_scores: pd.Series) -> tuple[float, ...]:
        """Calculate any empirical cut points using only the supplied training scores."""
        validate_scores(training_scores)
        if self.quantiles:
            return tuple(training_scores.quantile(list(self.quantiles), interpolation="linear"))
        return self.boundaries

    def encode(
        self, scores: pd.Series, *, boundaries: tuple[float, ...] | None = None,
    ) -> pd.Series:
        """Keep every score and assign ties to the upper interval without rebucketing."""
        validate_scores(scores)
        if self.task == "regression":
            return scores.copy()
        if boundaries is None:
            if self.quantiles:
                raise ValueError("Supply the boundaries estimated on the training partition.")
            boundaries = self.boundaries
        if (
            len(boundaries) != len(self.classes) - 1
            or not all(SCORE_LIMITS[0] <= value <= SCORE_LIMITS[1] for value in boundaries)
            or tuple(sorted(boundaries)) != boundaries
        ):
            raise ValueError("Class boundaries must be nondecreasing and within the score scale.")
        codes = np.searchsorted(boundaries, scores.to_numpy(), side="right")
        categorical = pd.Categorical.from_codes(codes, self.classes, ordered=self.task == "ordinal")
        return pd.Series(categorical, index=scores.index, name=self.identifier)


def validate_scores(scores: pd.Series) -> None:
    """Require at least one observed score and forbid silently dropping invalid scores."""
    if scores.empty or scores.isna().any() or not scores.between(*SCORE_LIMITS).all():
        raise ValueError("Empathy scores must be complete and within the 0–4 scale.")


LOW_HIGH = ("Low", "High")
LOW_MEDIUM_HIGH = ("Low", "Medium", "High")
THREE_CLASS_RULES = (
    ("A", "Equal width", (4 / 3, 8 / 3), (), "Equal thirds of the theoretical 0–4 scale."),
    ("C", "Training tertiles", (), (1 / 3, 2 / 3),
     "Linear training-score quantiles at 1/3 and 2/3. Equal cut points can leave a class empty."),
)
TARGET_DEFINITIONS = (
    TargetDefinition("T01", "Original score", "regression", rationale="Original rounded questionnaire score."),
    TargetDefinition("T02-A", "Theoretical midpoint", "binary", LOW_HIGH, (2.0,),
                     rationale="Midpoint of the theoretical 0–4 scale."),
    TargetDefinition("T02-B", "Training median", "binary", LOW_HIGH, quantiles=(0.5,),
                     rationale="Median of training scores, with ties assigned to High."),
    *(
        TargetDefinition(f"{prefix}-{suffix}", label, task, LOW_MEDIUM_HIGH,
                         boundaries, quantiles, rationale)
        for prefix, task in (("T03", "multiclass"), ("T04", "ordinal"))
        for suffix, label, boundaries, quantiles, rationale in THREE_CLASS_RULES
    ),
)


def class_coverage(
    labels: pd.Series, participants: pd.Series, scenes: pd.Series, scene_order: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Count scenes, distinct participants and within-participant class coverage."""
    if not labels.index.equals(participants.index) or not labels.index.equals(scenes.index):
        raise ValueError("Labels, participant IDs and scenes must share their row index.")
    classes = labels.cat.categories
    rows = pd.DataFrame({"label": labels, "participant_id": participants, "scene": scenes})
    counts = rows.groupby("label", observed=False).agg(
        observations=("label", "size"), participants=("participant_id", "nunique"),
    ).reindex(classes)
    counts["percent"] = counts["observations"] * 100 / len(rows)
    scene_counts = pd.crosstab(rows["scene"], rows["label"], dropna=False).reindex(
        index=scene_order, columns=classes, fill_value=0,
    )
    participant_counts = pd.crosstab(rows["participant_id"], rows["label"], dropna=False)
    participant_counts["distinct_classes"] = participant_counts.gt(0).sum(axis=1)
    return counts, scene_counts, participant_counts
