"""Load the prepared study data and verify its participant-scene provenance."""

from hashlib import file_digest, sha256
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..scene_mapping import SCENE_MAPPING

KEYS = ["participant_id", "scene_index"]
ALIGNMENT_COLUMNS = ["scene_name", "video_set"]
TARGET = "state_empathy"
AROUSAL = "target_arousal"
VALENCE = "predicted_valence"
SCORE_LIMITS = (0, 4)


def file_sha256(path: Path) -> str:
    """Return a reproducible fingerprint for an input file."""
    with path.open("rb") as stream:
        return file_digest(stream, sha256).hexdigest()


def by_scene_key(frame: pd.DataFrame) -> pd.DataFrame:
    """Index a scene table by its unique participant and scene identifiers."""
    return frame.set_index(KEYS, verify_integrity=True).sort_index()


def questionnaire_path(data_dir: Path) -> Path:
    """Find the local questionnaire used in preparation, including its offline copy."""
    path = data_dir / "data3" / "final_data_questionnaires.csv"
    if not path.is_file() or getattr(path.stat(), "st_flags", 0) & 0x40000000:
        return path.with_name("final_data_questionnaires.local.csv")
    return path


def load_dataset(path: Path, sensor_columns: Sequence[str]) -> pd.DataFrame:
    """Validate the prepared dataset against the study design without dropping rows."""
    frame = pd.read_csv(path)
    required = [*KEYS, *ALIGNMENT_COLUMNS, TARGET, AROUSAL, VALENCE, *sensor_columns]
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    by_scene_key(frame)
    if len(frame) != 384 or frame["participant_id"].nunique() != 96:
        raise ValueError("Expected 384 scenes from 96 participants.")
    if frame[KEYS].isna().any().any() or any(
        set(scenes) != set(SCENE_MAPPING)
        for _, scenes in frame.groupby("participant_id")["scene_index"]
    ):
        raise ValueError("Every participant must have each of the four expected scenes.")
    expected_names = "empathy_scene_" + frame["scene_index"].astype(str)
    if not frame["scene_name"].eq(expected_names).all():
        raise ValueError("Source scene names do not match their scene indices.")
    if not frame[TARGET].between(*SCORE_LIMITS).all():
        raise ValueError("Empathy scores must be complete and within the 0–4 scale.")
    if not np.isfinite(frame[AROUSAL]).all() or not frame[VALENCE].isin([0, 1]).all():
        raise ValueError("Self-reported arousal and binary predicted valence must be complete.")
    if not all(pd.api.types.is_numeric_dtype(frame[name]) for name in sensor_columns):
        raise ValueError("All manifest-defined sensor columns must be numeric.")
    return frame


def verify_alignment(
    frame: pd.DataFrame,
    sensor_path: Path,
    questionnaire: Path,
    valence_predictions: Path,
    classes: dict[str, int],
    sensor_columns: Sequence[str],
) -> dict[str, int]:
    """Compare prepared values against original sensors, questionnaire and outer OOF scores."""
    if classes != {"low": 0, "high": 1}:
        raise ValueError("The exported Valence classes must be low=0 and high=1.")
    source = pd.read_csv(sensor_path).assign(source_row_index=lambda rows: range(len(rows)))
    prepared = by_scene_key(frame)
    original = by_scene_key(source)
    sensor_fields = [*ALIGNMENT_COLUMNS, AROUSAL, *sensor_columns]
    pd.testing.assert_frame_equal(prepared[sensor_fields], original[sensor_fields], check_exact=True)

    responses = pd.read_csv(questionnaire).set_index("ID", verify_integrity=True)
    questionnaire_rows = []
    for scene in SCENE_MAPPING:
        item_columns = [f"stateEmpathy{scene}{suffix}" for suffix in "abc"]
        items = responses[item_columns]
        scores = responses[f"Empathy{scene}"]
        if not (items.isna() | items.isin(range(5))).all().all():
            raise ValueError(f"Questionnaire items outside the 0–4 scale for scene {scene}.")
        pd.testing.assert_series_equal(
            scores.dropna(), items.loc[scores.notna()].mean(axis=1, skipna=False).round(1),
            check_names=False, check_dtype=False, check_exact=True,
        )
        questionnaire_rows.append(pd.DataFrame({
            "participant_id": responses.index, "scene_index": scene,
            "video_set": responses["video"], AROUSAL: responses[f"arousal{scene}"],
            "target_valence": responses[f"valence{scene}"], TARGET: scores,
        }))
    recorded = by_scene_key(pd.concat(questionnaire_rows)).reindex(prepared.index)
    for column, reference in {
        "video_set": original["video_set"], AROUSAL: original[AROUSAL],
        "target_valence": original["target_valence"], TARGET: prepared[TARGET],
    }.items():
        pd.testing.assert_series_equal(
            recorded[column], reference, check_dtype=False, check_exact=True,
        )
    predictions = by_scene_key(pd.read_csv(valence_predictions))
    source_fields = [*ALIGNMENT_COLUMNS, "source_row_index", "target_valence"]
    pd.testing.assert_frame_equal(predictions[source_fields], original[source_fields], check_exact=True)
    pd.testing.assert_series_equal(
        predictions["predicted_label"], predictions["predicted_valence"].map(classes),
        check_names=False, check_exact=True,
    )
    pd.testing.assert_series_equal(
        predictions["predicted_label"], prepared[VALENCE], check_names=False, check_exact=True,
    )
    return {
        "sensor_rows_verified": len(original),
        "questionnaire_rows_verified": len(recorded),
        "valence_rows_verified": len(predictions),
        "original_medium_valence_rows_retained": int(original["target_valence"].eq(2).sum()),
    }
