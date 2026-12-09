"""Reconstruct state empathy scores and audit the effect of questionnaire rounding."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..scene_mapping import SCENE_MAPPING
from .data import AROUSAL, KEYS, TARGET, by_scene_key, file_sha256, questionnaire_path
from .io import write_csv, write_json
from .targets import TARGET_DEFINITIONS

EXACT_TARGET = "exact_item_mean_v2"
ROUNDED_TARGET = "rounded_item_mean_v1"


def reconstruct_scores(frame: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Align verified questionnaire items to the prepared participant-scene keys."""
    columns = ["ID", "video"]
    for scene in SCENE_MAPPING:
        columns.extend([f"Empathy{scene}", f"arousal{scene}", *(f"stateEmpathy{scene}{item}" for item in "abc")])
    responses = pd.read_csv(questionnaire_path(data_dir), usecols=columns).set_index("ID", verify_integrity=True)
    participants = by_scene_key(frame).index.get_level_values(KEYS[0]).unique()
    responses = responses.loc[participants]
    tables = []
    for scene in SCENE_MAPPING:
        names = [f"stateEmpathy{scene}{item}" for item in "abc"]
        items = responses[names]
        if not items.isin(range(5)).all().all():
            raise ValueError(f"Scene {scene} requires three complete questionnaire items on the 0–4 scale.")
        totals = items.sum(axis=1).astype(int)
        tables.append(pd.DataFrame({
            KEYS[0]: responses.index, KEYS[1]: scene, "video_set": responses["video"],
            AROUSAL: responses[f"arousal{scene}"], "stored_questionnaire_score": responses[f"Empathy{scene}"],
            "integer_item_sum": totals, EXACT_TARGET: totals / 3,
        }))
    observed = by_scene_key(pd.concat(tables, ignore_index=True))
    prepared = by_scene_key(frame)
    pd.testing.assert_frame_equal(observed[["video_set", AROUSAL]], prepared[["video_set", AROUSAL]],
                                  check_dtype=False, check_exact=True)
    for reference in (observed["stored_questionnaire_score"], prepared[TARGET]):
        pd.testing.assert_series_equal(observed[EXACT_TARGET].round(1), reference, check_names=False,
                                       check_dtype=False, check_exact=True)
    observed[ROUNDED_TARGET] = prepared[TARGET]
    return observed[["integer_item_sum", ROUNDED_TARGET, EXACT_TARGET]]


def audit_targets(frame: pd.DataFrame, folds, data_dir: Path, output: Path) -> dict:
    """Save exact scores and compare holdout encodings under every frozen target."""
    scores = reconstruct_scores(frame, data_dir)
    old, exact = scores[ROUNDED_TARGET], scores[EXACT_TARGET]
    participants = scores.index.get_level_values(KEYS[0])
    summary, by_split = [], []
    for definition in TARGET_DEFINITIONS:
        name = definition.identifier
        changed_keys = set()
        old_pooled, exact_pooled = [], []
        for fold in folds:
            for split in (fold.outer, *fold.inner):
                fit = participants.isin(split.train)
                held = participants.isin(split.held_out)
                old_bounds = definition.fit_boundaries(old[fit])
                exact_bounds = definition.fit_boundaries(exact[fit])
                previous = definition.encode(old[held], boundaries=old_bounds)
                corrected = definition.encode(exact[held], boundaries=exact_bounds)
                if definition.classes and definition.boundaries:
                    integer_boundaries = [int(round(3 * boundary)) for boundary in definition.boundaries]
                    codes = np.searchsorted(integer_boundaries, scores.loc[held, "integer_item_sum"], side="right")
                    pd.testing.assert_index_equal(pd.Index(codes), pd.Index(corrected.cat.codes, dtype=int))
                changed = previous.ne(corrected)
                changed_keys.update(previous.index[changed])
                is_outer = split is fold.outer
                role = "outer_test" if is_outer else "inner_validation"
                if is_outer:
                    old_pooled.append(previous)
                    exact_pooled.append(corrected)
                by_split.append({
                    "target": name, "outer_fold": fold.outer.name, "split": split.name, "role": role,
                    "observations": len(previous), "changed_heldout_targets": int(changed.sum()),
                    "changed_training_targets": int(definition.encode(old[fit], boundaries=old_bounds).ne(
                        definition.encode(exact[fit], boundaries=exact_bounds)).sum()),
                    "rounded_boundaries": list(old_bounds), "exact_boundaries": list(exact_bounds),
                })
        old_all, exact_all = pd.concat(old_pooled), pd.concat(exact_pooled)
        target_records = [row for row in by_split if row["target"] == name]
        training_changed = any(row["changed_training_targets"] for row in target_records)
        summary.append({
            "target": name, "task": definition.task,
            "rounded_representation": ROUNDED_TARGET, "corrected_representation": EXACT_TARGET,
            "rounded_distribution": old_all.value_counts(sort=False).to_json(),
            "corrected_distribution": exact_all.value_counts(sort=False).to_json(),
            "changed_outer_observations": int(old_all.ne(exact_all).sum()),
            "unique_observations_with_changed_heldout_target": len(changed_keys),
            "partitions_with_changed_training_labels_or_scores": sum(
                bool(row["changed_training_targets"]) for row in target_records),
            "partitions_with_changed_boundaries": sum(
                row["rounded_boundaries"] != row["exact_boundaries"] for row in target_records),
            "retraining_for_exact_target_version": bool(changed_keys or training_changed),
        })
    midpoint = next(row for row in summary if row["target"] == "T02-A")
    expected = {"Low": 100, "High": 284}
    midpoint_counts = pd.Series(np.where(scores["integer_item_sum"] < 6, "Low", "High")).value_counts().to_dict()
    if midpoint["retraining_for_exact_target_version"] or midpoint_counts != expected:
        raise ValueError("The reconstructed midpoint labels differ from the frozen binary target.")
    table_dir = output / "tables" / "target_integrity"
    write_csv(table_dir / "reconstructed_empathy_scores.csv", scores.reset_index())
    write_csv(table_dir / "target_integrity_summary.csv", pd.DataFrame(summary))
    write_csv(table_dir / "target_integrity_by_partition.csv", pd.DataFrame(by_split))
    evidence = {
        "target_version": "T02-A_midpoint_equivalent_v1_v2",
        "target_representation_for_training": ROUNDED_TARGET,
        "reference_version": EXACT_TARGET,
        "midpoint_integer_boundary": 6, "midpoint_counts": expected,
        "rows": len(scores), "participants": int(participants.nunique()),
        "missing_items_among_eligible_scenes": 0, "score_alignment_mismatches": 0,
        "questionnaire_sha256": file_sha256(questionnaire_path(data_dir)),
        "reconstructed_target_sha256": file_sha256(table_dir / "reconstructed_empathy_scores.csv"),
        "affected_for_exact_version": [row["target"] for row in summary if row["retraining_for_exact_target_version"]],
    }
    write_json(output / "metadata" / "target_integrity" / "target_integrity.json", evidence)
    return evidence
