"""Verify frozen E01 references and compare matched pooled E01 and E02 results."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS, TARGET, by_scene_key
from .evaluation import smaller_is_better
from .io import artifact_paths, completed_metrics, fingerprint, read_json
from .training import verify_predictions


def verify_finished(data, expected: int, *, historical: bool = False) -> dict:
    """Check the completed matrix, its configuration contracts and held-out keys."""
    from .experiment_runner import _configuration

    summary = read_json(data.output / "metrics" / "execution_summary.json")
    names = {experiment.identifier for experiment in data.experiments}
    completed = {path.stem for path in (data.output / "configurations").glob("*.json")}
    if (
        len(names) != expected or completed != names or summary["planned"] != expected
        or summary["completed"] != expected or summary["failures"]
    ):
        raise ValueError(f"{data.output.name} differs from the plan or has incomplete results.")
    references = {}
    for experiment in data.experiments:
        paths = artifact_paths(data.output, experiment.identifier)
        saved = read_json(paths["configuration"])
        signature = saved.pop("configuration_fingerprint")
        reference = completed_metrics(paths, signature)
        if reference is None or fingerprint(saved) != signature:
            raise ValueError(f"Artifacts failed integrity checks for {experiment.identifier}.")
        current = _configuration(data, experiment)
        for field in ("repository_base_commit", "protocol_code_sha256"):
            saved_value = saved.pop(field)
            current_value = current.pop(field)
            if field == "protocol_code_sha256":
                # Archived training.py predates the optional feature and balancing hooks.
                # The unbalanced fit is unchanged and the other protocol files must match.
                omitted = {"training"} if historical else set()
                if {key: value for key, value in saved_value.items() if key not in omitted} != {
                    key: value for key, value in current_value.items() if key not in omitted
                }:
                    raise ValueError(f"Protocol code differs for {experiment.identifier}.")
        for key, value in current.items():
            if saved[key] != value:
                raise ValueError(f"Configuration mismatch for {experiment.identifier}: {key}.")
        predictions = pd.read_csv(paths["predictions"], float_precision="round_trip")
        verify_predictions(data.frame, predictions, data.folds)
        references[experiment.identifier] = reference
    return references


def verify_baseline(data, expected: int) -> dict:
    """Verify archived E01 results and the equivalence of dummy references."""
    references = verify_finished(data, expected, historical=True)
    for target in data.config["targets"]:
        first = f"{target}_FS01_dummy"
        second = f"{target}_FS02_dummy"
        if (
            references[first]["metrics"] != references[second]["metrics"]
            or references[first]["artifact_sha256"]["predictions"] != references[second]["artifact_sha256"]["predictions"]
        ):
            raise ValueError(f"The two feature-agnostic dummy references differ for {target}.")
    return references


def verify_target_match(
    baseline_output: Path, baseline_id: str, predictions: pd.DataFrame, training: list[dict],
) -> None:
    """Require identical scene IDs, fold assignments, scores, targets and boundaries."""
    paths = artifact_paths(baseline_output, baseline_id)
    baseline = by_scene_key(pd.read_csv(paths["predictions"], float_precision="round_trip"))
    columns = [TARGET, "outer_fold", "encoded_target"] + [
        name for name in baseline if name.startswith("target_")
    ]
    current = by_scene_key(predictions)
    pd.testing.assert_frame_equal(baseline[columns], current[columns], check_exact=True, check_dtype=False)
    fields = ("outer_boundaries", "inner_boundaries")
    original = read_json(paths["training_metadata"])["folds"]
    expected = {row["outer_fold"]: [row[key] for key in fields] for row in original}
    actual = {row["outer_fold"]: [row[key] for key in fields] for row in training}
    if len(actual) != len(training) or actual != expected:
        raise ValueError(f"The target boundaries differ from the matched baseline {baseline_id}.")


def primary_improvement(task: str, before: float, after: float) -> float:
    """Use score/rank units for errors and percentage points for balanced accuracy."""
    return before - after if smaller_is_better(task) else 100 * (after - before)


def matched_performance(data, results: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Include both models and the matching dummy for every planned E02 result."""
    experiments = {experiment.identifier: experiment for experiment in data.experiments}
    if len(results) != len(experiments) or {row["configuration_id"] for row in results} != set(experiments):
        raise ValueError("The paired comparison requires all planned results.")
    rows, classes = [], []
    for result in results:
        e02_id = result["configuration_id"]
        experiment = experiments[e02_id]
        e01_id = experiment.baseline_id
        sensor = experiment.representation.removesuffix("-V")
        dummy_id = f"{experiment.target}_{sensor}_dummy"
        references = data.baseline_results
        baseline, dummy = references[e01_id], references[dummy_id]
        paths = artifact_paths(data.output, e02_id)
        predictions = pd.read_csv(paths["predictions"], float_precision="round_trip")
        training = read_json(paths["training_metadata"])["folds"]
        verify_predictions(data.frame, predictions, data.folds)
        verify_target_match(data.baseline_output, e01_id, predictions, training)
        metric, task = result["primary_metric"], result["task"]
        comparison = {"target": experiment.target, "task": task, "model": experiment.model,
                      "model_label": result["model_label"], "sensor_features": sensor,
                      "augmented_features": experiment.representation, "primary_metric": metric,
                      "adaptive_target": result["adaptive_target"], "e01_id": e01_id, "e02_id": e02_id,
                      "dummy_id": dummy_id, "observations": result["observations"]}
        metrics = {name: record["metrics"] for name, record in
                   (("e01", baseline), ("e02", result), ("dummy", dummy))}
        row = dict(comparison)
        for name, values in metrics.items():
            row[f"{name}_primary"] = values[metric]
            row.update({f"{name}_{key}": value for key, value in values.items() if not isinstance(value, (list, dict))})
        row["e02_improvement"] = primary_improvement(task, row["e01_primary"], row["e02_primary"])
        row["e01_improvement_over_dummy"] = primary_improvement(task, row["dummy_primary"], row["e01_primary"])
        row["e02_improvement_over_dummy"] = primary_improvement(task, row["dummy_primary"], row["e02_primary"])
        row["improvement_unit"] = {"mae": "score points", "mean_absolute_rank_error": "rank categories",
                                   "balanced_accuracy": "percentage points"}[metric]
        rows.append(row)
        for label, e02_values in result["metrics"].get("per_class", {}).items():
            values_by_model = {name: values["per_class"][label] for name, values in metrics.items()}
            if any(values["support"] != e02_values["support"] for values in values_by_model.values()):
                raise ValueError(f"Class support differs for {e02_id}, class {label}.")
            classes.append({
                **comparison, "class": label, "support": e02_values["support"],
                **{f"{name}_{key}": value for name, values in values_by_model.items()
                   for key, value in values.items() if key != "support"},
                "recall_change_pp": 100 * (e02_values["recall"] - values_by_model["e01"]["recall"]),
            })
    return pd.DataFrame(rows), pd.DataFrame(classes)


def improvement_summary(table: pd.DataFrame, group_by: list[str]) -> pd.DataFrame:
    """Summarise wins, ties, losses and the range of effects in their original units."""
    return (
        table.assign(
            improved=lambda rows: rows["e02_improvement"].gt(1e-12),
            tied=lambda rows: np.isclose(rows["e02_improvement"], 0, atol=1e-12, rtol=0),
            degraded=lambda rows: rows["e02_improvement"].lt(-1e-12),
            e01_above_dummy=lambda rows: rows["e01_improvement_over_dummy"].gt(1e-12),
            e02_above_dummy=lambda rows: rows["e02_improvement_over_dummy"].gt(1e-12),
        )
        .groupby(group_by, sort=False, as_index=False)
        .agg(pairs=("e02_id", "size"), improved=("improved", "sum"), tied=("tied", "sum"),
             degraded=("degraded", "sum"), median_improvement=("e02_improvement", "median"),
             minimum_improvement=("e02_improvement", "min"), maximum_improvement=("e02_improvement", "max"),
             e01_above_dummy=("e01_above_dummy", "sum"), e02_above_dummy=("e02_above_dummy", "sum"))
    )
