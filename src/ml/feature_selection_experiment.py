"""Matched nested LOPO experiments for fold-specific sensor feature selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from .data import KEYS, TARGET, file_sha256
from .evaluation import evaluate, primary_score
from .experiment_runner import DEFINITIONS, Experiment, RunData, prepare_run
from .features import load_feature_manifest
from .io import artifact_paths, completed_metrics, fingerprint, read_json, write_csv, write_json
from .matched_comparison import verify_finished, verify_target_match
from .sensor_selection import fit_sensor_selection, selected_sensors
from .training import FoldData, _fit_predict, _partition, verify_predictions

CLASSES = ("Low", "High")


@dataclass(frozen=True)
class SelectionModel:
    experiment: Experiment
    strategy: str

    @property
    def identifier(self) -> str:
        return f"{self.experiment.identifier}_{self.strategy}"


@dataclass
class SelectionRun:
    data: RunData
    plan: dict
    selections: dict
    feature_names: dict
    manifest_sha256: str
    experiments: tuple[SelectionModel, ...]
    references: dict
    output: Path

    @property
    def arm(self) -> str:
        return self.data.config["experiment"]


def _selection_manifest(run, root, plan):
    """Share sensor-only selection across arms and model candidates for exactly the frozen splits."""
    manifest = load_feature_manifest(root / "valence_model/feature_manifest.json")
    names = {sensor: list(manifest.columns(sensor)) for sensor in ("FS01", "FS02")}
    provenance = {
        **{key: run.provenance[key] for key in ("dataset_sha256", "split_sha256", "feature_manifest_sha256",
                                               "software_versions", "target_integrity")},
        "selector_sha256": file_sha256(Path(__file__).with_name("sensor_selection.py")),
        "partition_training_code_sha256": run.provenance["protocol_code_sha256"]["training"],
        "target": plan["target"], "spearman_threshold": plan["spearman_threshold"],
        "random_seed": run.config["random_seed"], "feature_names": names,
    }
    path = root / "outputs/07_baseline_models/metadata/feature_selection/sensor_selection_manifest.json"
    if path.is_file():
        saved = read_json(path)
        if saved["provenance"] == provenance and saved["selection_sha256"] == fingerprint(saved["selections"]):
            return names, saved["selections"], file_sha256(path)

    selection = {}
    participant = run.frame[KEYS[0]].to_numpy()
    definition = DEFINITIONS[plan["target"]]
    seed = run.config["random_seed"]
    with threadpool_limits(limits=1):
        for sensor in names:
            representation = sensor if run.valence is None else f"{sensor}-V"
            matrix = run.features[representation]
            selection[sensor] = {}
            for fold in run.folds:
                outer_name = fold.outer.name
                selection[sensor][outer_name] = {}
                for split in (fold.outer, *fold.inner):
                    if set(split.train) & set(fold.outer.held_out):
                        raise ValueError("Sensor selector training intersects the outer holdout.")
                    train = np.isin(participant, split.train)
                    scores = run.frame.loc[train, TARGET]
                    labels = definition.encode(scores, boundaries=definition.fit_boundaries(scores)).cat.codes.to_numpy()
                    selection[sensor][outer_name][split.name] = fit_sensor_selection(
                        matrix[train], labels, plan["spearman_threshold"], seed,
                    )
    write_json(path, {"provenance": provenance, "selections": selection, "selection_sha256": fingerprint(selection)})
    return names, selection, file_sha256(path)


def _f0_references(run, completed, models):
    """Reuse native classification metrics and the verified SVM score scale from Phase 2."""
    references = {}
    threshold_dir = run.output.parents[1] / "threshold_optimisation" / run.config["experiment"]
    for experiment in models:
        name = experiment.identifier
        result = completed[name]
        reference = {"metrics": result["metrics"], "configuration_fingerprint": result["configuration_fingerprint"],
                     "source_artifacts": result["artifact_sha256"], "archived_raw_roc_auc": result["metrics"]["roc_auc"]}
        if experiment.model == "rbf_svm":
            phase_files = artifact_paths(threshold_dir, name)
            configuration = read_json(phase_files["configuration"])
            signature = configuration.pop("configuration_fingerprint")
            scores = completed_metrics(phase_files, signature)
            if (
                scores is None or fingerprint(configuration) != signature
                or configuration["source_configuration_fingerprint"] != result["configuration_fingerprint"]
                or configuration["roc_score_method"] != "svm_original_training_empirical_percentile"
                or scores["archived_raw_roc_auc"] != result["metrics"]["roc_auc"]
                or scores["default_metrics"]["confusion_matrix"] != result["metrics"]["confusion_matrix"]
            ):
                raise ValueError(f"The SVM F0 score scale is unverified for {name}.")
            reference["metrics"] = {**result["metrics"], "roc_auc": scores["default_metrics"]["roc_auc"]}
            reference["score_reference_fingerprint"] = signature
        references[name] = reference
    return references


def prepare_feature_run(root: Path, config_path: Path, arm: str) -> SelectionRun:
    plan = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if (
        plan["phase"] != "feature_selection" or plan["target"] != "T02-A"
        or plan["balancing"] != "random_oversampling" or plan["decision_threshold"] != "default"
        or plan["strategies"] != ["F0", "F1", "F2"] or plan["spearman_threshold"] != .95
        or plan["mutual_information_sensor_counts"] != [10, 20] or plan["checkpoint_every_outer_folds"] < 1
    ):
        raise ValueError("The feature selection phase requires the fixed T02-A plan.")
    run = prepare_run(root, root / plan["class_balancing_plan"], experiment=arm)
    completed = verify_finished(run, len(run.experiments))
    models = tuple(item for item in run.experiments if item.balancing == plan["balancing"] and item.target == plan["target"])
    experiments = tuple(SelectionModel(item, strategy) for item in models for strategy in plan["strategies"][1:])
    if len(experiments) != plan["expected_new_configurations_per_arm"] or len(experiments) != 20:
        raise ValueError("Expected 20 new configurations for each architecture.")
    references = _f0_references(run, completed, models)
    names, selections, digest = _selection_manifest(run, root, plan)
    return SelectionRun(run, plan, selections, names, digest, experiments, references,
                        run.output.parents[1] / plan["phase"] / arm)


def _sensor_partition(part: FoldData, sensors: tuple[int, ...], n_sensor: int, with_valence: bool) -> FoldData:
    """Apply a training-derived mask to both partitions and preserve the separate E02 feature."""
    if any(index < 0 or index >= n_sensor for index in sensors):
        raise ValueError("Feature selection can only index sensor columns.")
    if part.train_x.shape[1] != n_sensor + int(with_valence):
        raise ValueError("The fit partition differs from the sensor and Valence feature contract.")
    keep = (*sensors, n_sensor) if with_valence else sensors
    return replace(part, train_x=part.train_x[:, keep], held_x=part.held_x[:, keep])


def _train_fold(run: SelectionRun, model: SelectionModel, fold):
    experiment = model.experiment
    data = run.data
    definition = DEFINITIONS[experiment.target]
    sensor = experiment.representation.removesuffix("-V")
    svm = experiment.model == "rbf_svm"
    has_valence = data.valence is not None
    n_sensor = len(run.feature_names[sensor])
    selectors = run.selections[sensor][fold.outer.name]
    seed = data.config["random_seed"]
    participants = data.frame[KEYS[0]].to_numpy()

    def partition(split):
        valence = data.valence[fold.outer.name][split.name] if has_valence else None
        return _partition(split, participants, data.features[experiment.representation],
                          data.frame[TARGET], definition, valence)

    inner = {split.name: partition(split) for split in fold.inner}
    pooled_truth = np.concatenate([part.held_y for part in inner.values()])
    counts = [None] if model.strategy == "F1" else run.plan["mutual_information_sensor_counts"]
    cache, candidates, warnings = {}, [], set()
    for count, (candidate_index, parameters) in product(counts, enumerate(experiment.candidates)):
        predictions = []
        for name, part in inner.items():
            selected = selected_sensors(selectors[name], count)
            key = (name, selected, candidate_index)
            if key not in cache:
                features = _sensor_partition(part, selected, n_sensor, has_valence)
                prediction, _, messages = _fit_predict(features, definition, experiment.model, parameters, seed,
                                                       collect_scores=False, balancing=experiment.balancing)
                cache[key] = prediction
                warnings.update(messages)
            predictions.append(cache[key])
        pooled = primary_score("binary", pooled_truth, np.concatenate(predictions), 2)
        if pooled is None:
            raise ValueError("Inner evaluation requires both empathy classes.")
        candidates.append({"sensor_count": count, "candidate_index": candidate_index,
                           "parameters": parameters, "pooled_inner_balanced_accuracy": pooled})

    # Counts are ordered from smallest to largest and model candidates retain the
    # original order, so max preserves both tie-breaking rules.
    best = max(candidates, key=lambda item: item["pooled_inner_balanced_accuracy"])
    outer_name = fold.outer.name
    indices = selected_sensors(selectors[outer_name], best["sensor_count"])
    outer = _sensor_partition(partition(fold.outer), indices, n_sensor, has_valence)
    prediction_input = outer
    if svm:
        # Obtain the same relative score scale as archived F0 by scoring the
        # original training rows after estimator fitting. Classification stays native.
        prediction_input = replace(outer, held_x=np.concatenate((outer.held_x, outer.train_x)),
                                   held_y=np.concatenate((outer.held_y, outer.train_y)))
    prediction, score, messages = _fit_predict(
        prediction_input, definition, experiment.model, best["parameters"], seed,
        collect_scores=True, balancing=experiment.balancing,
    )
    warnings.update(messages)
    size = len(outer.held_rows)
    predictions = data.frame.iloc[outer.held_rows][[*KEYS, TARGET]].copy()
    predictions["outer_fold"] = outer_name
    predictions["encoded_target"] = outer.held_y
    predictions["target_label"] = np.asarray(CLASSES)[outer.held_y.astype(int)]
    predictions["prediction"] = prediction[:size]
    predictions["prediction_label"] = np.asarray(CLASSES)[prediction[:size].astype(int)]
    predictions["target_boundary_1"] = outer.boundaries[0]
    for key, values in score.items():
        predictions[key] = values[:size]
    if svm:
        raw = score["decision_score_class_1"]
        reference_margins = np.sort(raw[size:])
        predictions["roc_score"] = np.searchsorted(reference_margins, raw[:size], side="right") / len(reference_margins)
    else:
        predictions["roc_score"] = score["probability_class_1"]
    names = run.feature_names[sensor]
    metadata = {
        "outer_fold": outer_name, "outer_boundaries": list(outer.boundaries),
        "inner_boundaries": {name: list(part.boundaries) for name, part in inner.items()},
        "selected_sensor_count_candidate": best["sensor_count"], "retained_sensor_count": len(indices),
        "selected_sensor_features": [names[index] for index in indices],
        "valence_retained": has_valence, "selected_parameters": best["parameters"],
        "selected_candidate_index": best["candidate_index"],
        "pooled_inner_balanced_accuracy": best["pooled_inner_balanced_accuracy"],
        "candidate_scores": candidates, "inner_unique_model_fits": len(cache),
        "inner_candidate_model_fits": len(counts) * len(experiment.candidates) * len(inner),
        "warnings": sorted(warnings),
    }
    return predictions, metadata


def _configuration(run, item):
    experiment = item.experiment
    reference = run.references[experiment.identifier]
    return {
        "phase": run.plan["phase"], "experiment": run.arm, "configuration_id": item.identifier,
        "target": experiment.target, "model": experiment.model, "representation": experiment.representation,
        "balancing": experiment.balancing, "feature_strategy": item.strategy,
        "candidate_parameters": list(experiment.candidates), "decision_threshold": run.plan["decision_threshold"],
        "reference_configuration_fingerprint": reference["configuration_fingerprint"],
        "reference_artifacts": reference["source_artifacts"],
        "svm_score_reference_fingerprint": reference.get("score_reference_fingerprint"),
        "sensor_selection_manifest_sha256": run.manifest_sha256, "data_provenance": run.data.provenance,
        "feature_selection_plan": run.plan, "runner_sha256": file_sha256(Path(__file__)),
    }


def run_selection_configuration(run, item):
    configuration = _configuration(run, item)
    signature = fingerprint(configuration)
    files = artifact_paths(run.output, item.identifier)
    cached = completed_metrics(files, signature)
    if cached is not None:
        return cached
    state = {"configuration_fingerprint": signature, "folds": {}}
    if files["checkpoint"].is_file():
        saved = read_json(files["checkpoint"])
        if saved.get("configuration_fingerprint") == signature:
            state = saved
    completed = state["folds"]
    interval = run.plan["checkpoint_every_outer_folds"]
    with threadpool_limits(limits=1):
        for index, fold in enumerate(run.data.folds, 1):
            name = fold.outer.name
            if name not in completed:
                prediction, metadata = _train_fold(run, item, fold)
                completed[name] = {"predictions": prediction.to_dict(orient="records"), "metadata": metadata}
                if index % interval == 0:
                    write_json(files["checkpoint"], state)
    write_json(files["checkpoint"], state)
    rows, details = [], []
    for fold in run.data.folds:
        block = completed[fold.outer.name]
        rows.extend(block["predictions"])
        details.append(block["metadata"])
    predictions = pd.DataFrame(rows).sort_values(KEYS)
    experiment = item.experiment
    verify_predictions(run.data.frame, predictions, run.data.folds)
    verify_target_match(run.data.output, experiment.identifier, predictions, details)
    metrics = evaluate("binary", predictions["encoded_target"].to_numpy(), predictions["prediction"].to_numpy(),
                       CLASSES, predictions["roc_score"].to_numpy())
    write_csv(files["predictions"], predictions)
    write_json(files["configuration"], {**configuration, "configuration_fingerprint": signature})
    write_json(files["training_metadata"], {"configuration_fingerprint": signature, "folds": details})
    result = {
        "experiment": run.arm, "configuration_id": item.identifier, "configuration_fingerprint": signature,
        "reference_id": experiment.identifier, "representation": experiment.representation,
        "model": experiment.model, "feature_strategy": item.strategy,
        "observations": len(predictions), "participants": int(predictions[KEYS[0]].nunique()),
        "metrics": metrics, "inner_unique_model_fits": sum(record["inner_unique_model_fits"] for record in details),
        "inner_candidate_model_fits": sum(record["inner_candidate_model_fits"] for record in details),
        "outer_model_fits": len(details), "folds_with_fit_warnings": sum(bool(record["warnings"]) for record in details),
        "artifact_sha256": {key: file_sha256(files[key]) for key in ("predictions", "configuration", "training_metadata")},
    }
    write_json(files["metrics"], result)
    files["checkpoint"].unlink(missing_ok=True)
    return result


def _initialise_worker(run):
    global _worker_run
    _worker_run = run


def _execute_model(item):
    return run_selection_configuration(_worker_run, item)


def run_feature_selection(run, workers=1, *, verbose=False):
    """Run or reuse the scoped phase with resumable checkpoints."""
    if workers < 1:
        raise ValueError("At least one worker is required.")
    results, failures, pending = [], [], []
    for item in run.experiments:
        paths = artifact_paths(run.output, item.identifier)
        cached = completed_metrics(paths, fingerprint(_configuration(run, item)))
        if cached is None:
            pending.append(item)
        else:
            results.append(cached)

    def collect(item, resolve):
        try:
            results.append(resolve())
            status = "complete"
        except Exception as exc:
            failures.append({"configuration_id": item.identifier, "error": f"{type(exc).__name__}: {exc}"})
            status = "failed"
        if verbose:
            print(f"{len(results) + len(failures)}/{len(run.experiments)} {item.identifier} {status}", flush=True)

    if pending and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_initialise_worker, initargs=(run,)) as pool:
            futures = {pool.submit(_execute_model, item): item for item in pending}
            for future in as_completed(futures):
                collect(futures[future], future.result)
    else:
        for item in pending:
            collect(item, lambda: run_selection_configuration(run, item))
    results.sort(key=lambda result: result["configuration_id"])
    failures.sort(key=lambda failure: failure["configuration_id"])
    write_json(run.output / "metrics" / "execution_summary.json",
               {"planned": len(run.experiments), "completed": len(results), "failures": failures})
    return results, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=("E01", "E02"))
    parser.add_argument("--config", type=Path, default=Path("configs/feature_selection_experiments.yaml"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run = prepare_feature_run(Path.cwd(), args.config, args.experiment)
    if args.smoke:
        checks = []
        with threadpool_limits(limits=1):
            for item in run.experiments:
                if not item.experiment.representation.startswith("FS01"):
                    continue
                predictions, metadata = _train_fold(run, item, run.data.folds[0])
                if len(predictions) != 4 or not np.isfinite(predictions["roc_score"]).all():
                    raise ValueError("Smoke run produced invalid outer predictions.")
                checks.append({"configuration_id": item.identifier,
                               "retained_sensor_count": metadata["retained_sensor_count"],
                               "warnings": metadata["warnings"]})
        write_json(run.output / "training_metadata" / "smoke.json", {"checks": checks})
        print(f"{run.arm}: {len(checks)} feature-selection smoke fits", flush=True)
    else:
        results, failures = run_feature_selection(run, workers=args.workers, verbose=True)
        print(f"Completed {len(results)} configurations. Failures: {failures}", flush=True)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
