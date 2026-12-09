"""Participant-grouped split manifests and compatibility checks for the Valence export."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import pandas as pd

from .data import ALIGNMENT_COLUMNS, KEYS, TARGET, by_scene_key
from .targets import TargetDefinition

INNER_FOLDS = 5


@dataclass(frozen=True)
class Split:
    """Describe one training and held-out partition using stable participant IDs."""

    name: str
    train: tuple[int, ...]
    held_out: tuple[int, ...]


@dataclass(frozen=True)
class OuterSplit:
    """Keep the outer split and the inner validation splits nested within it."""

    outer: Split
    inner: tuple[Split, ...]
    inner_source: str


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_partition(split: Split, eligible: set[int]) -> None:
    train, held = set(split.train), set(split.held_out)
    if (
        not train or not held or train & held or train | held != eligible
        or len(train) != len(split.train) or len(held) != len(split.held_out)
    ):
        raise ValueError(f"{split.name} is not a complete, participant-disjoint partition.")


def _verify_inner(inner: tuple[Split, ...], train: tuple[int, ...]) -> None:
    if (
        len(inner) != INNER_FOLDS or len({split.name for split in inner}) != INNER_FOLDS
        or Counter(person for split in inner for person in split.held_out) != Counter(train)
    ):
        raise ValueError("The five inner folds must hold out each outer-training participant once.")
    for split in inner:
        _verify_partition(split, set(train))


def _grouped_inner(train: tuple[int, ...]) -> tuple[Split, ...]:
    from sklearn.model_selection import GroupKFold

    return tuple(
        Split(f"inner_{i:03d}", tuple(train[j] for j in fit), tuple(train[j] for j in held))
        for i, (fit, held) in enumerate(GroupKFold(INNER_FOLDS).split(train, groups=train), 1)
    )


def build_nested_splits(
    frame: pd.DataFrame, valence_dir: Path,
) -> tuple[tuple[OuterSplit, ...], list[str]]:
    """Reuse valid export partitions and explicitly record any group-only fallback."""
    participants = tuple(sorted(map(int, frame[KEYS[0]].unique())))
    outer = []
    notes = []
    for i, held in enumerate(participants, 1):
        name = f"fold_{i:03d}"
        partition = Split(name, tuple(person for person in participants if person != held), (held,))
        try:
            saved = _load_json(valence_dir / "folds" / name / "metadata.json")
            if (
                saved["outer_fold"] != name or tuple(sorted(saved["score"]["participants"])) != (held,)
                or tuple(sorted(saved["fit"]["participants"])) != partition.train
            ):
                raise ValueError("Valence outer metadata does not match LOPO membership.")
            inner = tuple(
                Split(block["inner_fold"], tuple(sorted(block["base_fit_participants"])),
                      tuple(sorted(block["held_out_participants"])))
                for block in sorted(saved["meta_training_splits"], key=lambda block: block["inner_fold"])
            )
            _verify_inner(inner, partition.train)
            source = "Valence outer metadata"
        except (OSError, KeyError, TypeError, ValueError) as exc:
            notes.append(f"{name}: {exc}")
            inner = _grouped_inner(partition.train)
            source = "GroupKFold fallback"
        outer.append(OuterSplit(partition, inner, source))
    folds = tuple(outer)
    verify_nested_splits(frame, folds)
    return folds, notes


def verify_nested_splits(frame: pd.DataFrame, folds: tuple[OuterSplit, ...]) -> None:
    """Verify exact scene coverage and participant separation at both levels."""
    original = by_scene_key(frame).index
    participants = set(frame[KEYS[0]])
    if len({fold.outer.name for fold in folds}) != len(folds):
        raise ValueError("Outer fold names must be unique.")
    if Counter(person for fold in folds for person in fold.outer.held_out) != Counter(participants):
        raise ValueError("Outer LOPO must hold out each participant exactly once.")
    held_rows = []
    for fold in folds:
        split = fold.outer
        _verify_partition(split, participants)
        if len(split.held_out) != 1 or len(split.train) != len(participants) - 1:
            raise ValueError("Outer LOPO must hold out exactly one participant.")
        _verify_inner(fold.inner, split.train)
        rows = original[original.get_level_values(KEYS[0]).isin(split.held_out)]
        if len(rows) != 4:
            raise ValueError("Each held-out participant must supply four scenes.")
        held_rows.extend(rows)
    if Counter(held_rows) != Counter(original):
        raise ValueError("Each original participant-scene row must be held out exactly once.")


def save_split_manifest(path: Path, folds: tuple[OuterSplit, ...], dataset_sha256: str) -> None:
    """Save stable participant assignments and their associated dataset fingerprint."""
    payload = {
        "dataset_sha256": dataset_sha256,
        "row_key": KEYS,
        "outer_strategy": "Leave-One-Participant-Out",
        "inner_folds_per_outer": INNER_FOLDS,
        "folds": [asdict(fold) for fold in folds],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_split_manifest(path: Path, frame: pd.DataFrame, dataset_sha256: str) -> tuple[OuterSplit, ...]:
    """Read the audited participant assignments and verify their dataset and coverage."""
    payload = _load_json(path)
    if payload["dataset_sha256"] != dataset_sha256 or payload["row_key"] != KEYS:
        raise ValueError("The split manifest identifies a different dataset or row key.")

    def to_split(entry: dict) -> Split:
        return Split(entry["name"], tuple(entry["train"]), tuple(entry["held_out"]))

    folds = tuple(
        OuterSplit(to_split(entry["outer"]), tuple(map(to_split, entry["inner"])), entry["inner_source"])
        for entry in payload["folds"]
    )
    verify_nested_splits(frame, folds)
    return folds


def fold_class_coverage(
    frame: pd.DataFrame, folds: tuple[OuterSplit, ...], definitions: tuple[TargetDefinition, ...],
) -> pd.DataFrame:
    """Count fold classes after fitting boundaries once per candidate and training split."""
    rows = []
    for fold in folds:
        for partition in (fold.outer, *fold.inner):
            role = "test" if partition is fold.outer else "validation"
            train = frame.loc[frame[KEYS[0]].isin(partition.train), TARGET]
            held = frame.loc[frame[KEYS[0]].isin(partition.held_out), TARGET]
            for definition in definitions:
                if not definition.classes:
                    continue
                boundaries = definition.fit_boundaries(train)
                for label, scores in (("train", train), (role, held)):
                    counts = definition.encode(scores, boundaries=boundaries).value_counts(sort=False)
                    rows.append({
                        "outer_fold": fold.outer.name, "split": partition.name, "role": label,
                        "target": definition.identifier, "observations": len(scores),
                        "boundary_1": boundaries[0],
                        "boundary_2": boundaries[1] if len(boundaries) == 2 else None,
                        "low": counts["Low"], "medium": counts.get("Medium"), "high": counts["High"],
                        "missing_classes": ", ".join(counts.index[counts.eq(0)]),
                    })
    return pd.DataFrame(rows)


def _check_valence_tables(
    directory: Path,
    split: Split,
    outer_name: str,
    producers: dict[str, tuple[int, ...]],
    source: pd.DataFrame,
    classes: dict[str, int],
) -> tuple[pd.Series, pd.Series]:
    """Check key coverage, binary labels and declared producers for one pair of prediction files."""
    metadata = _load_json(directory / "metadata.json")
    if (
        metadata["outer_fold"] != outer_name or tuple(sorted(metadata["fit"]["participants"])) != split.train
        or tuple(sorted(metadata["score"]["participants"])) != split.held_out
        or (split.name != outer_name and metadata["inner_fold"] != split.name)
    ):
        raise ValueError("Saved Valence model metadata disagrees with the manifest.")
    if not (directory / "valence_pipeline.joblib").is_file():
        raise ValueError("The fitted Valence artifact is missing.")
    source_fields = [*ALIGNMENT_COLUMNS, "source_row_index", "target_valence"]
    labels = []
    for filename, assignments, participants in (
        ("train_oof_predictions.csv", producers, split.train),
        ("test_predictions.csv", {split.name: split.held_out}, split.held_out),
    ):
        predictions = by_scene_key(pd.read_csv(directory / filename))
        expected = source.loc[source.index.get_level_values(KEYS[0]).isin(participants)]
        pd.testing.assert_frame_equal(predictions[source_fields], expected[source_fields], check_exact=True)
        predicted = predictions["predicted_label"]
        if not predicted.isin(classes.values()).all() or not predicted.eq(
            predictions["predicted_valence"].map(classes),
        ).all():
            raise ValueError(f"Binary class map mismatch in {filename}.")
        producer_by_participant = {
            person: producer for producer, people in assignments.items() for person in people
        }
        expected_producers = predictions.index.get_level_values(KEYS[0]).map(producer_by_participant)
        if not predictions["valence_model_fold"].eq(expected_producers).all():
            raise ValueError(f"Scoring producers in {filename} disagree with held-out blocks.")
        labels.append(predicted)
    return labels[0], labels[1]


def verify_valence_artifacts(
    frame: pd.DataFrame,
    folds: tuple[OuterSplit, ...],
    valence_dir: Path,
    sensor_path: Path,
    classes: dict[str, int],
) -> pd.DataFrame:
    """Audit saved predictions and partition provenance without loading or fitting model weights."""
    source_columns = [*KEYS, *ALIGNMENT_COLUMNS, "target_valence"]
    source = by_scene_key(pd.read_csv(sensor_path, usecols=source_columns).assign(
        source_row_index=lambda rows: range(len(rows)),
    ))
    pooled = by_scene_key(frame)["predicted_valence"]
    results = []
    errors = (OSError, KeyError, TypeError, ValueError, AssertionError)
    for fold in folds:
        outer = fold.outer
        directory = valence_dir / "folds" / outer.name
        blocks = {split.name: split.held_out for split in fold.inner}
        outer_train = None
        try:
            if fold.inner_source != "Valence outer metadata":
                raise ValueError("Original inner block membership could not be verified.")
            train, test = _check_valence_tables(directory, outer, outer.name, blocks, source, classes)
            pd.testing.assert_series_equal(test, pooled.reindex(test.index), check_names=False)
            outer_train = train
            results.append((outer.name, outer.name, True, ""))
        except errors as exc:
            results.append((outer.name, outer.name, False, str(exc)))

        for inner in fold.inner:
            try:
                if fold.inner_source != "Valence outer metadata":
                    raise ValueError("Original inner block membership could not be verified.")
                path = directory / "inner_folds" / inner.name
                metadata = _load_json(path / "metadata.json")
                if not metadata["training_oof_reuses_remaining_outer_training_blocks"]:
                    raise ValueError("Missing nested training OOF provenance.")
                remaining = {name: block for name, block in blocks.items() if name != inner.name}
                declared = metadata["meta_training_splits"]
                if len(declared) != len(remaining) or {item["inner_fold"] for item in declared} != set(remaining):
                    raise ValueError("The inner scorer must use exactly the remaining outer-training blocks.")
                producers = {}
                for item in declared:
                    block_name = item["inner_fold"]
                    block = remaining[block_name]
                    first, second = sorted((inner.name, block_name))
                    producer = f"excluding_{first}_and_{second.removeprefix('inner_')}"
                    fit = set(inner.train) - set(block)
                    if (
                        tuple(sorted(item["held_out_participants"])) != block
                        or set(item["base_fit_participants"]) != fit
                        or item["training_oof_producer"] != producer
                    ):
                        raise ValueError(f"Inconsistent nested producer provenance for {block_name}.")
                    producer_splits = item["training_oof_producer_meta_splits"]
                    expected_blocks = {values for name, values in remaining.items() if name != block_name}
                    if (
                        len(producer_splits) != len(expected_blocks)
                        or {tuple(sorted(part["held_out_participants"])) for part in producer_splits}
                        != expected_blocks
                    ):
                        raise ValueError(f"Missing or mismatched producer blocks for {block_name}.")
                    for part in producer_splits:
                        held = set(part["held_out_participants"])
                        if set(part["base_fit_participants"]) != fit - held:
                            raise ValueError(f"A producer base fit leaks held-out groups for {block_name}.")
                    producers[producer] = block
                _, test = _check_valence_tables(path, inner, outer.name, producers, source, classes)
                if outer_train is not None:
                    pd.testing.assert_series_equal(test, outer_train.reindex(test.index))
                results.append((outer.name, inner.name, True, ""))
            except errors as exc:
                results.append((outer.name, inner.name, False, str(exc)))
    return pd.DataFrame(results, columns=["outer_fold", "split", "compatible", "issue"])
