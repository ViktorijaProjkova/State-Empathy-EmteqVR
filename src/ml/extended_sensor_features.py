"""Audit and extend the archived Split-6 scene windows from original derived streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .data import KEYS, TARGET, by_scene_key, file_sha256, load_dataset
from .features import feature_audit, load_feature_manifest
from .io import software_versions, write_csv, write_json
from .recording_audit import _kind, _local
from .targets import TARGET_DEFINITIONS
from ..scene_mapping import SCENE_MAPPING

PHASE = "09_additional_sensor_features"
OUTPUT = Path("outputs/experiments") / PHASE
PREPARED = Path("data/state_empathy_dataset.csv")
SOURCE = Path("data/video_level_valence_arousal_minmax.csv")
VALENCE = Path("valence_model")
STATS = {
    "arithmetic_mean": ("Arithmetic mean of finite rows", 1),
    "median": ("Median of finite rows", 1),
    "sd": ("Sample standard deviation (ddof=1)", 2),
    "iqr": ("75th minus 25th percentile (linear interpolation)", 4),
    "mad": ("Unscaled median absolute deviation about the median", 3),
    "p10": ("10th percentile (linear interpolation)", 10),
    "p25": ("25th percentile (linear interpolation)", 4),
    "p75": ("75th percentile (linear interpolation)", 4),
    "p90": ("90th percentile (linear interpolation)", 10),
    "trend_per_second": ("Least-squares slope against elapsed seconds", 3),
    "mean_abs_successive_difference": ("Mean absolute difference between successive finite measurements", 2),
    "rms": ("Root mean square of finite rows", 1),
    "occurrence_fraction": ("Fraction of labelled export rows in this category", 1),
}
FILE_TYPES = {
    "breathing": "breathingRate",
    "emg_activation": "emgActivation",
    "expression": "expression",
    "facial_activation": "facialActivation",
    "hrv": "hrv",
}
EXPRESSION_TYPE = "Expression/Type"
EXPRESSION_INTENSITY = "Expression/Intensity"
METADATA = ["participant_folder", "recording_suffix", "video_set", "scene_name", "window_start",
            "window_end", "window_duration_seconds", "segment_duration_seconds", "trim_seconds_used",
            "timing_source", "feature_extraction_strategy"]
# Parser and CSV binary64 round-trip differences only. Epoch spacing is ~0.24 microseconds.
MAX_ULPS = 2


@dataclass(frozen=True)
class Signal:
    stem: str
    modality: str
    channel: str
    units: str
    statistics: tuple[str, ...]
    category: str | None = None

    @property
    def file_type(self):
        return FILE_TYPES[self.modality]


def signal_spec(root: Path) -> tuple[Signal, ...]:
    """Prespecify compact, modality-specific summaries for the 18 frozen extrema pairs."""
    manifest = load_feature_manifest(root / VALENCE / "feature_manifest.json")
    distribution = ("arithmetic_mean", "median", "sd", "iqr", "mad", "p10", "p90")
    quartiles = ("arithmetic_mean", "median", "p25", "p75")
    dynamic = ("trend_per_second", "mean_abs_successive_difference")
    settings = {
        "breathingrate_breathingrate": ("BreathingRate", "breaths/min", distribution + dynamic),
        "breathingrate_imu_motionintensity": ("Imu/MotionIntensity", "device-defined score", quartiles),
        "facialactivation_facialactivation": ("FacialActivation", "device-defined score", distribution + dynamic),
        "hrv_imu_motionintensity": ("Imu/MotionIntensity", "device-defined score", quartiles),
        "hrv_hrv_mean_hr": ("HRV/mean_hr", "beats/min", distribution + dynamic),
        "hrv_hrv_rr": ("HRV/rr", "ms", distribution + dynamic),
        "hrv_hrv_sdnn": ("HRV/sdnn", "ms", quartiles + ("mad",)),
        "hrv_hrv_sdsd": ("HRV/sdsd", "ms", quartiles + ("mad",)),
        "hrv_hrv_rmssd": ("HRV/rmssd", "ms", quartiles + ("mad",)),
        "expression_expression_intensity": (EXPRESSION_INTENSITY, "device-defined score", distribution + dynamic),
    }
    for muscle in ("zygo", "orbi", "front", "corr"):
        settings[f"emgactivation_emg_amplitude_{muscle}_weighted"] = (
            f"Emg/Amplitude/{muscle}/weighted", "device-defined weighted amplitude", distribution + dynamic + ("rms",)
        )
    for category in ("neutral", "smile", "eyebrow_raise", "frown"):
        settings[f"expression_{category}_intensity"] = (
            EXPRESSION_INTENSITY, "device-defined score", ("arithmetic_mean", "median", "sd", "occurrence_fraction")
        )
    if set(settings) != set(manifest.pairs):
        raise ValueError("Signal specification must exactly cover the frozen sensor pairs.")
    modality_by_feature = {column: modality for modality, columns in manifest.groups("FS01").items()
                           for column in columns}
    return tuple(Signal(stem, modality_by_feature[f"{stem}_min"], *settings[stem],
                        stem.removeprefix("expression_").removesuffix("_intensity")
                        if stem.startswith("expression_") and stem != "expression_expression_intensity" else None)
                 for stem in manifest.pairs)


def fs03_manifest(root: Path, signals: tuple[Signal, ...]) -> dict:
    legacy = load_feature_manifest(root / VALENCE / "feature_manifest.json")
    columns = [f"{s.stem}_{stat}" for s in signals for stat in s.statistics]
    groups = {modality: [*original, *(f"{s.stem}_{stat}" for s in signals if s.modality == modality
                                     for stat in s.statistics)]
              for modality, original in legacy.groups("FS01").items()}
    return {"representation": "FS03", "original_features": list(legacy.original),
            "new_features": columns, "columns": [*legacy.original, *columns], "modalities": groups,
            "scope": "FS01 extrema and new within-window summaries. FS02 midranges and ranges are separate.",
            "frozen_manifest_sha256": file_sha256(root / VALENCE / "feature_manifest.json")}


def _close(a, b):
    return abs(a - b) <= MAX_ULPS * max(abs(np.spacing(a)), abs(np.spacing(b)))


def _normalize_category(label):
    return re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_")


def _read_header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream), [])


def _availability(path: Path) -> str:
    if not path.is_file():
        return "missing"
    if not _local(path):
        return "cloud_placeholder"
    try:
        _read_header(path)
    except (OSError, UnicodeError):
        return "unreadable"
    return "local"


def recording_inventory(cohort: pd.DataFrame, recordings: Path, workspace_recordings: Path, archive: pd.DataFrame):
    """Use the frozen cohort and filenames from the original successful extraction log."""
    archive = archive[archive["file_type"].isin(FILE_TYPES.values()) & archive["status"].eq("ok")]
    archived = archive.groupby(["participant_folder", "file_type"])["file"].unique()
    availability = []
    for participant, folder in cohort[[KEYS[0], "participant_folder"]].drop_duplicates().itertuples(index=False):
        for category in [*FILE_TYPES.values(), "calibration_file"]:
            if category == "calibration_file":
                names = sorted({path.name for base in (recordings, workspace_recordings)
                                for path in (base / folder).glob("*.csv") if _kind(path) == category})
            else:
                names = sorted(archived.get((folder, category), []))
                discovered = sorted(p.name for p in (recordings / folder).glob("*.csv")
                                    if p.name.startswith(category + "_") or p.name.endswith(f"_{category}.csv"))
                if len(names) != 1 or (discovered and discovered != names):
                    raise ValueError(f"Historical stream selection cannot be verified for {folder}/{category}.")
            for name in names or [""]:
                relative = Path(folder) / name
                source_file = recordings / relative
                availability.append({
                    KEYS[0]: participant, "participant_folder": folder, "file_type": category,
                    "relative_path": relative.as_posix() if name else "",
                    "workspace_status": _availability(workspace_recordings / relative),
                    "source_status": _availability(source_file),
                    "source_bytes": source_file.stat().st_size if source_file.is_file() else None,
                })
    return pd.DataFrame(availability)


def reconstruct_window(first: float, details: dict, scene: int) -> dict:
    """Apply the corrected notebook's seconds-based start/end and Split-6 calculations."""
    minutes = [60 * int(details[f"{stage}_time_h"]) + int(details[f"{stage}_time_m"])
               for stage in ("start_cal", "start_vid", "end_vid")]
    calibration, start, end = minutes
    offset = (start - calibration) % (24 * 60)
    video_start = first + 60 * offset
    video_end = video_start + 60 * ((end - start) % (24 * 60))
    segment = (video_end - video_start) / 6
    if not (1e9 < first < 2e9 and segment > 0):
        raise ValueError("Expected positive scene duration and epoch seconds for retained recordings.")
    trim = 40 if segment - 80 >= 30 else max((segment - 30) / 2, 0)
    return {"calibration_to_video_minutes": offset, "video_start": video_start, "video_end": video_end,
            "scene_index_in_session": scene + 1, "reproduced_start": video_start + scene * segment + trim,
            "reproduced_end": video_start + (scene + 1) * segment - trim,
            "reproduced_segment_seconds": segment, "reproduced_trim_seconds": trim}


def _read_stream(path: Path, columns: list[str]) -> pd.DataFrame:
    # The C parser uses the same default precision as the historical notebook.
    frame = pd.read_csv(path, usecols=columns)
    frame["Time"] = pd.to_numeric(frame["Time"], errors="coerce")
    return frame


def _read_groups(window: pd.DataFrame, signals: list[Signal]):
    intensity = {}
    types = None
    if EXPRESSION_TYPE in window:
        types = window[EXPRESSION_TYPE].map(_normalize_category, na_action="ignore")
    for signal in signals:
        if signal.channel not in intensity:
            intensity[signal.channel] = pd.to_numeric(window[signal.channel], errors="coerce")
        values = intensity[signal.channel]
        category = types.eq(signal.category) if signal.category is not None else None
        yield signal, values if category is None else values[category], category, types


def _extrema(window: pd.DataFrame, signals: list[Signal]) -> dict:
    values = {}
    for signal, series, _, _ in _read_groups(window, signals):
        clean = series.dropna()
        # The archived notebook filled all missing category-specific extrema with zero.
        absent = 0.0 if signal.category else np.nan
        values[f"{signal.stem}_min"] = float(clean.min()) if len(clean) else absent
        values[f"{signal.stem}_max"] = float(clean.max()) if len(clean) else absent
    return values


def _statistics(series: pd.Series, time: pd.Series, names: tuple[str, ...]) -> dict:
    finite = series[np.isfinite(series)].astype(float)
    values = finite.to_numpy()
    x = time.loc[finite.index].to_numpy(dtype=float)
    out = {}
    for name in names:
        if name == "occurrence_fraction":
            continue
        result = np.nan
        if name in ("trend_per_second", "mean_abs_successive_difference"):
            positions = np.argsort(x, kind="stable")
            times = x[positions]
            ordered = values[positions]
            unique, starts, counts = np.unique(times, return_index=True, return_counts=True)
            if len(unique) >= STATS[name][1]:
                averaged = np.add.reduceat(ordered, starts) / counts
                if name == "trend_per_second":
                    centered = unique - unique[0]
                    centered -= centered.mean()
                    result = np.dot(centered, averaged - averaged.mean()) / np.dot(centered, centered)
                else:
                    result = np.abs(np.diff(averaged)).mean()
        elif len(values) >= STATS[name][1]:
            if name == "iqr":
                result = np.diff(np.quantile(values, [.25, .75], method="linear"))[0]
            elif name == "mad":
                result = np.median(np.abs(values - np.median(values)))
            elif name.startswith("p"):
                result = np.quantile(values, int(name[1:]) / 100, method="linear")
            elif name == "arithmetic_mean":
                result = values.mean()
            elif name == "median":
                result = np.median(values)
            elif name == "sd":
                result = values.std(ddof=1)
            elif name == "rms":
                result = np.sqrt(np.square(values).mean())
        out[name] = result if np.isfinite(result) else np.nan
    return out


def _extend(window: pd.DataFrame, signals: list[Signal]):
    values, diagnostics = {}, []
    for signal, series, category, types in _read_groups(window, signals):
        finite = int(np.isfinite(series).sum())
        summary = _statistics(series, window["Time"], signal.statistics)
        status = "ok"
        if window.empty:
            status = "empty_window"
        elif signal.category is not None:
            labelled = types.notna() & types.ne("")
            if not labelled.any():
                status = "missing_expression_labels"
            elif not category.any() and np.isfinite(window[EXPRESSION_INTENSITY]).any():
                status = "category_absent"
                summary = {name: 0.0 for name in signal.statistics}
            else:
                summary["occurrence_fraction"] = float(category.sum() / labelled.sum())
        if status == "ok" and not finite:
            status = "no_finite_intensity_or_signal"
        if "occurrence_fraction" in signal.statistics:
            summary.setdefault("occurrence_fraction", np.nan)
        invalid = [name for name, value in summary.items() if not np.isfinite(value)]
        if status == "ok" and invalid:
            status = "insufficient_samples"
        values.update({f"{signal.stem}_{name}": value for name, value in summary.items()})
        diagnostics.append({"signal": signal.stem, "finite_samples": finite, "status": status,
                            "invalid_statistics": ";".join(invalid)})
    return values, diagnostics


def _scan_participant(job):
    recordings, rows, details, signals, availability, extend = job
    participant = rows[0][KEYS[0]]
    folder = rows[0]["participant_folder"]
    original = {row["scene_index"]: row for row in rows}
    frames = {i: {**{key: row[key] for key in KEYS}} for i, row in original.items()}
    time_sources, provenance, diagnostic = [], [], []
    declared = {record["file_type"]: record for record in availability
                if record["file_type"] in FILE_TYPES.values()}
    extracted = set()
    for path in sorted((recordings / folder).glob("*.csv")):
        record = next((item for item in declared.values() if item["relative_path"] == f"{folder}/{path.name}"), None)
        selected = [s for s in signals if record is not None and s.file_type == record["file_type"]]
        if not selected and extend:
            continue
        if not _local(path):
            continue
        header = _read_header(path)
        if "Time" not in header and not selected:
            continue
        try:
            columns = ["Time", *sorted({s.channel for s in selected})]
            if any(s.category for s in selected):
                columns.append(EXPRESSION_TYPE)
            data = _read_stream(path, columns)
        except (OSError, ValueError, UnicodeError) as error:
            if selected:
                provenance.append({KEYS[0]: participant, "file_type": record["file_type"],
                                   "relative_path": record["relative_path"], "status": "read_failed",
                                   "error": str(error)})
            else:
                time_sources.append({"file": path.name, "status": "read_failed", "error": str(error)})
            continue
        first = data["Time"].min()
        if not extend:
            time_sources.append({"file": path.name, "status": "ok" if np.isfinite(first) else "no_numeric_time",
                                 "first": float(first) if np.isfinite(first) else None})
        if not selected:
            continue
        extracted.add(record["file_type"])
        for scene, row in original.items():
            window = data.loc[data["Time"].ge(row["window_start"]) & data["Time"].lt(row["window_end"])]
            key = {key: row[key] for key in KEYS}
            provenance.append({**key, "file_type": record["file_type"], "relative_path": record["relative_path"],
                               "window_start": row["window_start"], "window_end": row["window_end"],
                               "rows_in_window": len(window), "time_min": window["Time"].min(),
                               "time_max": window["Time"].max(), "status": "ok" if len(window) else "empty_window"})
            if extend:
                values, statuses = _extend(window, selected)
                diagnostic.extend({**key, **status} for status in statuses)
            else:
                values = _extrema(window, selected)
            frames[scene].update(values)
    for file_type, record in declared.items():
        if file_type not in extracted:
            provenance.extend({**{key: row[key] for key in KEYS}, "file_type": file_type,
                               "relative_path": record["relative_path"], "status": "stream_unavailable"}
                              for row in rows)
    alignment = []
    if not extend:
        first = min((s["first"] for s in time_sources if s.get("first") is not None), default=None)
        for scene, row in original.items():
            entry = {key: row[key] for key in [*KEYS, "participant_folder", *METADATA[3:]]}
            entry["scene_emotion"] = SCENE_MAPPING[scene]
            entry["first_sensor_timestamp"] = first
            entry["origin_files"] = ";".join(s["file"] for s in time_sources if s.get("first") == first)
            entry["origin_read_issues"] = ";".join(s["file"] for s in time_sources if s["status"] == "read_failed")
            entry["match"] = False
            if first is not None:
                try:
                    entry.update(reconstruct_window(first, details, scene))
                    entry["start_difference_seconds"] = entry["reproduced_start"] - row["window_start"]
                    entry["end_difference_seconds"] = entry["reproduced_end"] - row["window_end"]
                    entry["match"] = (
                        _close(entry["reproduced_start"], row["window_start"])
                        and _close(entry["reproduced_end"], row["window_end"])
                        and entry["reproduced_segment_seconds"] == row["segment_duration_seconds"]
                        and entry["reproduced_trim_seconds"] == row["trim_seconds_used"]
                        and _close(row["window_duration_seconds"], row["window_end"] - row["window_start"])
                        and row["timing_source"] == "details_start_end" and not entry["origin_read_issues"]
                    )
                except (ValueError, KeyError, OverflowError) as error:
                    entry["alignment_error"] = str(error)
            alignment.append(entry)
    return list(frames.values()), alignment, provenance, diagnostic


def _run_scans(cohort, details, signals, availability, recordings, workers, *, extend=False):
    jobs = [(recordings, group.to_dict("records"), details[participant], signals,
             availability[availability[KEYS[0]].eq(participant)].to_dict("records"), extend)
            for participant, group in cohort.groupby(KEYS[0])]
    frames, alignment, provenance, diagnostics = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(_scan_participant, jobs), 1):
            for collection, records in zip((frames, alignment, provenance, diagnostics), result, strict=True):
                collection.extend(records)
            if i % 12 == 0 or i == len(jobs):
                print(f"{'Extension' if extend else 'Reproduction'}: {i}/{len(jobs)} participants", flush=True)
    return tuple(pd.DataFrame(records) for records in (frames, alignment, provenance, diagnostics))


def compare_extrema(original, reproduced, features):
    source = by_scene_key(original)[features]
    observed = by_scene_key(reproduced).reindex(index=source.index, columns=features)
    available = np.isfinite(observed.to_numpy())
    expected = np.isfinite(source.to_numpy())
    a, b = source.to_numpy(), observed.to_numpy()
    diff = abs(a - b)
    tolerance = MAX_ULPS * np.maximum(abs(np.spacing(a)), abs(np.spacing(b)))
    close = expected & available & (diff <= tolerance)
    statuses = np.select([close, np.isnan(a) & np.isnan(b), expected & ~available, ~expected & available],
                         ["match", "both_missing", "missing_reproduction", "unexpected_value"], "mismatch")
    relative = np.divide(diff, abs(a), out=np.full(diff.shape, np.nan), where=expected & available & (a != 0))
    index = pd.MultiIndex.from_tuples([(*key, feature) for key in source.index for feature in features],
                                     names=[*KEYS, "feature"])
    return pd.DataFrame({"original_value": a.ravel(), "reproduced_value": b.ravel(),
                         "absolute_difference": diff.ravel(), "relative_difference": relative.ravel(),
                         "match_status": statuses.ravel()}, index=index).reset_index()


def _load_inputs(root: Path, historical: Path):
    source_path = root / SOURCE
    archive_meta = root / VALENCE / "metadata.json"
    import json

    if file_sha256(source_path) != json.loads(archive_meta.read_text())["input_dataset_sha256"]:
        raise ValueError("Source CSV differs from the frozen Valence extraction dataset.")
    if file_sha256(historical / "outputs" / source_path.name) != file_sha256(source_path):
        raise ValueError("Historical checkout CSV differs from the frozen Valence extraction dataset.")
    recordings = historical / "data/data3"
    if file_sha256(recordings / "final_data_details.csv") != file_sha256(root / "data/data3/final_data_details.csv"):
        raise ValueError("Historical and prepared timing tables differ.")
    signals = signal_spec(root)
    manifest = fs03_manifest(root, signals)
    path = root / PREPARED
    load_dataset(path, manifest["original_features"])
    read = {"float_precision": "round_trip"}
    cohort = pd.read_csv(path, **read)
    source = pd.read_csv(source_path, **read)
    columns = [*METADATA, *manifest["original_features"], "target_arousal", "target_discomfort"]
    pd.testing.assert_frame_equal(by_scene_key(cohort)[columns], by_scene_key(source)[columns], check_exact=True)
    detail = pd.read_csv(recordings / "final_data_details.csv").set_index("ID", verify_integrity=True)
    archive = pd.read_csv(historical / "outputs/feature_extraction_logs.csv", **read)
    availability = recording_inventory(cohort, recordings, root / "data/data3", archive)
    return cohort, source, detail.to_dict("index"), signals, manifest, archive, availability


def _reproduce(cohort, details, signals, manifest, availability, archive, recordings, workers, output, stage):
    data, alignment, provenance, _ = _run_scans(cohort, details, signals, availability, recordings, workers)
    features = compare_extrema(cohort, data, manifest["original_features"])
    keys = ["participant_id", "scene_name", "file_type"]
    check = provenance[provenance["status"].eq("ok")].assign(
        scene_name=lambda rows: "empathy_scene_" + rows["scene_index"].astype(int).astype(str),
        file=lambda rows: rows["relative_path"].map(lambda path: Path(path).name),
    )
    archive_rows = archive["status"].eq("ok") & archive["participant_id"].isin(cohort[KEYS[0]])
    archive_rows &= archive["file_type"].isin(FILE_TYPES.values())
    checked = check.merge(archive.loc[archive_rows, [*keys, "file", "rows_in_window", "time_min", "time_max"]],
                          on=keys, how="left", validate="one_to_one", suffixes=("", "_archive"))
    consistent = (checked["file"].eq(checked["file_archive"])
                  & checked["rows_in_window"].eq(checked["rows_in_window_archive"]))
    for field in ("time_min", "time_max"):
        consistent &= np.array([_close(a, b) for a, b in zip(checked[field], checked[field + "_archive"], strict=True)])
    checked["archive_match"] = consistent
    report = {"stage": stage, "participants": int(cohort[KEYS[0]].nunique()), "scenes": len(cohort),
              "reconstructed_window_matches": int(alignment["match"].sum()), "stream_windows": len(provenance),
              "archived_stream_window_matches": int(consistent.sum()),
              "extrema_status": features["match_status"].value_counts().to_dict(),
              "max_absolute_extrema_difference": float(features["absolute_difference"].max()),
              "tolerance_binary64_ulps": MAX_ULPS}
    report["passed"] = bool(alignment["match"].all() and consistent.sum() == len(cohort) * len(FILE_TYPES)
                            and features["match_status"].isin(["match", "both_missing"]).all())
    for name, table in (("comparison", features), ("alignment", alignment), ("stream_windows", checked),
                        ("stream_attempts", provenance)):
        write_csv(output / f"{stage}_{name}.csv", table)
    write_json(output / f"{stage}_report.json", report)
    return report


def _dictionary(cohort, signals, manifest):
    rows = []
    for signal in signals:
        for statistic in ["min", "max", *signal.statistics]:
            name = f"{signal.stem}_{statistic}"
            original = name in manifest["original_features"]
            definition, minimum = ((f"{'Minimum' if statistic == 'min' else 'Maximum'} finite exported value", 1)
                                   if original else STATS[statistic])
            units = ("fraction of labelled rows" if statistic == "occurrence_fraction" else
                     signal.units + ("/s" if statistic == "trend_per_second" else ""))
            rows.append({"column_name": name, "role": "original_sensor" if original else "new_sensor",
                         "sensor_modality": signal.modality, "source_file_category": signal.file_type,
                         "source_channel": EXPRESSION_TYPE if statistic == "occurrence_fraction" else signal.channel,
                         "expression_category": signal.category, "definition": definition, "units": units,
                         "extraction": "Archived half-open Split-6 scene window; source rows in native units",
                         "minimum_samples": minimum, "missing_count": int(cohort[name].isna().sum())})
    other = {
        "participant_id": ("identifier", "Base study participant ID", "ID"),
        "participant_folder": ("identifier", "Frozen recording folder", "name"),
        "recording_suffix": ("identifier", "Recording folder variant", "index"),
        "video_set": ("context", "Questionnaire video set", "category"),
        "scene_name": ("context", "Source Empathy scene name", "label"),
        "scene_index": ("context", "Empathy scene index (1–4)", "index"),
        "target_arousal": ("questionnaire", "Self-reported scene arousal", "questionnaire points"),
        "target_discomfort": ("questionnaire", "Self-reported scene discomfort", "questionnaire points"),
        "window_start": ("timing", "Inclusive source-window start", "Unix epoch seconds"),
        "window_end": ("timing", "Exclusive source-window end", "Unix epoch seconds"),
        "window_duration_seconds": ("timing", "Trimmed scene-window duration", "s"),
        "segment_duration_seconds": ("timing", "Untrimmed Split-6 segment duration", "s"),
        "trim_seconds_used": ("timing", "Trim at each segment edge", "s"),
        "timing_source": ("timing", "Historical source of video start and end", "category"),
        "feature_extraction_strategy": ("timing", "Historical segmentation strategy", "category"),
        "n_core_available_features": ("quality_control", "Count of available historical core features", "count"),
        "predicted_valence": ("model_generated", "Frozen held-out binary Valence for descriptive use", "binary class"),
        TARGET: ("questionnaire", "Original self-reported State Empathy score", "questionnaire points"),
        "target_T02_A": ("target", "Frozen T02-A encoding of the Empathy score (0 Low, 1 High)", "binary class"),
    }
    for column in cohort.columns:
        if column in manifest["columns"]:
            continue
        category, channel = "", ""
        if column.startswith("qc_"):
            _, category, _, _, statistic = column.split("_")
            category = next(value for value in FILE_TYPES.values() if value.lower() == category)
            channel = "Ppg/QualityIndex"
            role, definition, units = "quality_control", f"Historical PPG quality {statistic}", "device-defined index"
        else:
            role, definition, units = other[column]
        rows.append({"column_name": column, "role": role, "source_file_category": category, "source_channel": channel,
                     "definition": definition, "units": units, "minimum_samples": 1 if channel else None,
                     "extraction": "Frozen target encoding" if column == "target_T02_A" else "Copied from prepared CSV",
                     "missing_count": int(cohort[column].isna().sum())})
    return pd.DataFrame(rows).set_index("column_name").loc[cohort.columns].rename_axis("column_name").reset_index()


def _write_datasets(root, cohort, values, signals, manifest, output):
    columns = manifest["new_features"]
    extension = values.reindex(columns=[*KEYS, *columns])
    original = pd.read_csv(root / PREPARED, dtype=str, keep_default_na=False)
    key_strings = extension.assign(**{key: extension[key].astype(str) for key in KEYS})
    complete = original.merge(key_strings, on=KEYS, validate="one_to_one", indicator=True, how="left")
    if not complete["_merge"].eq("both").all() or len(extension) != len(original):
        raise ValueError("The extension does not have complete, unique participant-scene coverage.")
    complete = complete.drop(columns="_merge")
    definition = next(d for d in TARGET_DEFINITIONS if d.identifier == "T02-A")
    complete["target_T02_A"] = definition.encode(pd.to_numeric(complete[TARGET])).cat.codes
    pd.testing.assert_frame_equal(complete.loc[:, original.columns], original, check_exact=True)
    typed = cohort.merge(extension, on=KEYS, validate="one_to_one", sort=False)
    typed["target_T02_A"] = complete["target_T02_A"]
    audit = feature_audit(typed[manifest["columns"]])
    # Transposed equality includes the missingness pattern as part of exact duplication.
    groups = {}
    for name in manifest["columns"]:
        vector = tuple(None if pd.isna(value) else value for value in typed[name])
        groups.setdefault(vector, []).append(name)
    duplicate_groups = [names for names in groups.values() if len(names) > 1]
    write_csv(output / "feature_dictionary.csv", _dictionary(typed, signals, manifest))
    write_csv(output / "feature_quality.csv", audit.reset_index())
    write_csv(root / "data/sensor_features_extended.csv", extension)
    write_csv(root / "data/state_empathy_extended_dataset.csv", complete)
    reread = pd.read_csv(root / "data/state_empathy_extended_dataset.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(reread[original.columns], original, check_exact=True)
    return {"participants": int(cohort[KEYS[0]].nunique()), "scenes": len(cohort),
            "scene_counts": {str(k): v for k, v in cohort["scene_index"].value_counts().to_dict().items()},
            "target_counts": {str(k): v for k, v in complete["target_T02_A"].value_counts().to_dict().items()},
            "original_columns_preserved": len(original.columns), "original_features": len(manifest["original_features"]),
            "new_features": len(columns), "missing_cells": int(audit["missing"].sum()),
            "infinite_cells": int(audit["infinite"].sum()), "constants": audit[audit["constant"]].index.tolist(),
            "exact_duplicate_groups": duplicate_groups,
            "extended_data_sha256": file_sha256(root / "data/state_empathy_extended_dataset.csv"),
            "new_sensor_data_sha256": file_sha256(root / "data/sensor_features_extended.csv")}


def run_extraction(root: Path, historical: Path, workers: int = 4) -> dict:
    output = root / OUTPUT
    tables = output / "tables"
    cohort, _, details, signals, manifest, archive, availability = _load_inputs(root, historical)
    write_csv(tables / "recording_availability.csv", availability)
    write_json(output / "fs03_feature_manifest.json", manifest)
    recordings = historical / "data/data3"
    derived = availability[availability["file_type"].isin(FILE_TYPES.values())]
    summary = derived["source_status"].value_counts().to_dict()
    coverage = {"required_streams": len(derived), "source_status": summary,
                "workspace_status": derived["workspace_status"].value_counts().to_dict(),
                "participants_with_all_five_in_source": int(derived["source_status"].eq("local").groupby(derived[KEYS[0]]).all().sum()),
                "participants_with_all_five_in_workspace": int(derived["workspace_status"].eq("local").groupby(derived[KEYS[0]]).all().sum()),
                "calibration_counts": {side: availability.loc[availability["file_type"].eq("calibration_file"),
                                                              side].value_counts().to_dict()
                                       for side in ("source_status", "workspace_status")}}
    validation = {"complete": False, "recording_coverage": coverage, "software": software_versions(),
                  "prepared_data_sha256": file_sha256(root / PREPARED), "frozen_source_data_sha256": file_sha256(root / SOURCE),
                  "historical_extraction_notebook_sha256": file_sha256(historical / "feature_extraction.ipynb"),
                  "historical_extraction_log_sha256": file_sha256(historical / "outputs/feature_extraction_logs.csv")}
    # Pick the first three fully local participant IDs, without reference to outcomes.
    local = derived["source_status"].eq("local").groupby(derived[KEYS[0]]).all()
    smoke = cohort[cohort[KEYS[0]].isin(local[local].index[:3])]
    if len(smoke):
        validation["smoke_test"] = _reproduce(smoke, details, signals, manifest, availability, archive,
                                              recordings, min(workers, 3), tables, "smoke")
    if validation.get("smoke_test", {}).get("passed"):
        validation["reproduction"] = _reproduce(cohort, details, signals, manifest, availability, archive,
                                                 recordings, workers, tables, "cohort")
    write_json(output / "dataset_validation.json", validation)
    if not validation.get("reproduction", {}).get("passed"):
        return validation
    values, _, provenance, diagnostics = _run_scans(cohort, details, signals, availability, recordings,
                                                    workers, extend=True)
    write_csv(tables / "extraction_manifest.csv", provenance)
    write_csv(tables / "extraction_diagnostics.csv", diagnostics)
    if len(provenance) != len(cohort) * len(FILE_TYPES) or not provenance["status"].eq("ok").all():
        return validation
    validation.update(_write_datasets(root, cohort, values, signals, manifest, tables))
    validation["extraction_status_counts"] = diagnostics["status"].value_counts().to_dict()
    validation["complete"] = True
    write_json(output / "dataset_validation.json", validation)
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-project", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = run_extraction(Path.cwd(), args.historical_project, args.workers)
    print(f"Complete extended dataset: {result['complete']}", flush=True)


if __name__ == "__main__":
    main()
