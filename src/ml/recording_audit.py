"""Inventory local study recordings and inspect boundaries without extracting model features."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from pathlib import Path
import re

from .io import write_json

SENSORS = ("emgactivation", "facialvalence", "facialactivation", "breathingrate", "hrv", "expression",
           "headmotion", "arousal", "valence")
FEATURE_MODALITIES = ("emgactivation", "facialactivation", "breathingrate", "hrv", "expression")
EVENT_TAG = re.compile(rb"user.event|marker|annotation|stimulus|forest|relax|session/calibrat|fit/begin|fit/end", re.I)


def _kind(path):
    stem = path.stem.casefold()
    for suffix in ("calibration_file", "experience_file"):
        if stem.endswith(suffix):
            return suffix
    for sensor in SENSORS:
        if re.search(rf"(?:^|_){sensor}(?:_|$)", stem):
            return sensor
    return "other_session_stream"


def _local(path):
    stat = path.stat()
    return bool(stat.st_blocks) and not (getattr(stat, "st_flags", 0) & 0x40000000)


def _raw_bounds(path, *, scan_events=False):
    """Read epoch endpoints and recording metadata rather than physiological values."""
    columns, first, events = [], None, 0
    with path.open("rb") as stream:
        for line in stream:
            fields = line.split(b",", 2)
            if line.startswith(b"#"):
                events += bool(scan_events and EVENT_TAG.search(line))
            elif fields[0] == b"Frame#":
                columns = next(csv.reader([line.decode()]))
            elif len(fields) > 2 and fields[0].isdigit():
                first = float(fields[1])
                break
        if not columns or first is None:
            raise ValueError("Expected a timestamped raw recording with its frame header.")
        if scan_events:
            events += sum(bool(line.startswith(b"#") and EVENT_TAG.search(line)) for line in stream)
        stream.seek(max(0, path.stat().st_size - 100_000))
        stream.readline()
        tail = stream.read().splitlines()
    last = next(float(fields[1]) for line in reversed(tail)
                if len(fields := line.split(b",", 2)) > 2 and fields[0].isdigit())
    return first, last, columns, events


def _minute(row, key):
    return 60 * int(row[f"{key}_h"]) + int(row[f"{key}_m"])


def audit_recordings(root: Path) -> dict:
    prepared = root / "data/state_empathy_dataset.csv"
    with prepared.open(newline="") as stream:
        by_folder = {row["participant_folder"]: int(row["participant_id"]) for row in csv.DictReader(stream)}
    people = set(by_folder.values())
    recordings = root / "data/data3"
    with (recordings / "final_data_details.csv").open(newline="") as stream:
        details = {int(row["ID"]): row for row in csv.DictReader(stream) if row["ID"].isdigit()
                   and int(row["ID"]) in people}
    intervals = Counter(_minute(row, "start_vid_time") - _minute(row, "start_cal_time") for row in details.values())
    grouped, present, local = {}, {}, {}
    for path in sorted(recordings.glob("*/*.csv")):
        name = _kind(path)
        grouped.setdefault(name, []).append(path)
        if path.parent.name in by_folder:
            person = by_folder[path.parent.name]
            present.setdefault(name, set()).add(person)
            if _local(path):
                local.setdefault(name, set()).add(person)
    coverage = {name: {"files_in_recording_tree": len(paths), "cohort_participants_with_file": len(present.get(name, ())),
                       "cohort_participants_with_local_file": len(local.get(name, ()))}
                for name, paths in grouped.items()}

    durations, paired_offsets, experience_durations, fields, offsets = [], [], [], set(), []
    event_count = 0
    for path in grouped.get("calibration_file", []):
        if path.parent.name not in by_folder or not _local(path):
            continue
        first, last, columns, events = _raw_bounds(path, scan_events=True)
        fields.update(name.split("/")[0] for name in columns if name not in ("Frame#", "Time"))
        event_count += events
        durations.append(round(last - first, 2))
        filename_date = datetime.strptime(path.name[:10], "%Y-%m-%d").date()
        offsets.append((filename_date - datetime.fromtimestamp(first, timezone.utc).date()).days)
        experience = path.with_name(path.name.replace("_calibration_file", "_experience_file"))
        if experience.is_file() and _local(experience):
            exp_first, exp_last, _, _ = _raw_bounds(experience)
            paired_offsets.append(round(exp_first - first, 2))
            experience_durations.append(round(exp_last - exp_first, 2))

    return {
        "cohort_participants": len(people), "recording_directories": len({p.parent for paths in grouped.values() for p in paths}),
        "recording_csv_files": sum(map(len, grouped.values())), "catalogue_counts": coverage,
        "cohort_with_all_five_derived_stream_categories": len(set.intersection(*(present[name] for name in FEATURE_MODALITIES))),
        "cohort_with_all_five_derived_stream_categories_local": len(set.intersection(*(local[name] for name in FEATURE_MODALITIES))),
        "cohort_with_minute_calibration_and_video_start_notes": len(details),
        "first_video_minus_calibration_start_minutes": dict(sorted(intervals.items())),
        "local_calibration_durations_seconds": sorted(durations),
        "local_experience_durations_seconds": sorted(experience_durations),
        "experience_start_minus_calibration_start_seconds": sorted(paired_offsets),
        "calibration_filename_date_minus_raw_utc_date_days": sorted(offsets),
        "calibration_recording_channel_families": sorted(fields),
        "calibration_comments_matching_protocol_event_terms": event_count,
        "scope": "Folder-level inventory. Raw timestamp probes use only the local calibration and paired experience CSVs. "
                 "Cloud placeholders were counted by name. Recording phases require independently aligned event boundaries.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, audit_recordings(Path.cwd()))


if __name__ == "__main__":
    main()
