"""Joint downstream T02-A search with matched, saved nested participant splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET, file_sha256
from .evaluation import evaluate
from .experiment_runner import DEFINITIONS, RunData, _cached_configuration, prepare_run
from .features import load_feature_manifest
from .io import artifact_paths, fingerprint, read_json, write_csv, write_json
from .models import NOMINAL, model_family
from .sampling import BALANCING_STRATEGIES
from .sensor_selection import fit_sensor_selection, selected_sensors
from .splits import OuterSplit
from .threshold_optimisation import BASE_THRESHOLDS, SCORE_COLUMNS, Scores, _rule, select_threshold
from .training import FoldData, _fit_predict, _partition, verify_predictions
from .valence_integration import PREDICTED_VALENCE, align_valence, audit_valence

NOTEBOOKS = {"E01": "07_baseline_models", "E02": "08_three_stage_model"}
PHASE = "joint_optimisation"
DEFINITION = DEFINITIONS["T02-A"]
STEM = "T02-A_joint_optimised"
SVM_FAMILIES = {"linear_svm", "rbf_svm"}


@dataclass(frozen=True)
class JointRun:
    data: RunData
    arm: str
    directory: Path
    configuration: dict


def generate_candidates(plan: dict) -> list[dict]:
    """Draw a marginally stratified, joint search and fix its tie-breaking order."""
    seed = plan["random_seed"]
    rng = np.random.default_rng(seed)
    count = plan["trials_per_family"]
    representations = plan["sensor_representations"]
    balancing = plan["balancing"]
    preparation = plan["feature_preparation"]
    if (
        count != len(preparation) or count % len(representations) or count % len(balancing)
        or representations != ["FS01", "FS02"] or balancing != ["none", *BALANCING_STRATEGIES]
        or set(plan["models"]) != NOMINAL.keys() - {"dummy"}
    ):
        raise ValueError("The bounded search must cover the approved families and pipeline options.")

    def shuffled(options):
        if count % len(options):
            raise ValueError("Each option must have equal representation within a family or parameter.")
        repeated = options * (count // len(options))
        return [repeated[i] for i in rng.permutation(count)]

    candidates = []
    for name, space in plan["models"].items():
        parameters = [dict(zip(space, row)) for row in zip(*(shuffled(space[key]) for key in space))]
        for representation, balance, selector, params in zip(
            shuffled(representations), shuffled(balancing), shuffled(preparation), parameters,
        ):
            candidates.append({"model": name, "representation": representation, "balancing": balance,
                               "feature_preparation": selector, "parameters": params})
    return [{"candidate_id": i, **candidates[j]} for i, j in enumerate(rng.permutation(len(candidates)), 1)]


def prepare_joint_run(root: Path, arm: str, path: Path | None = None) -> JointRun:
    """Load the frozen sensor inputs and verify the staged binary Valence provenance for E02."""
    path = path or root / "configs/joint_optimisation_experiments.yaml"
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (plan["phase"], plan["target"], plan["selection_metric"]) != (PHASE, DEFINITION.identifier, "balanced_accuracy"):
        raise ValueError("This phase uses T02-A and balanced accuracy.")
    if DEFINITION.boundaries != (2.0,) or DEFINITION.quantiles:
        raise ValueError("The fixed theoretical-midpoint target has changed.")
    for key, default, limits in (("probability", 0.5, (0, 1)), ("svm_percentile_offset", 0.0, (-1, 1))):
        grid = plan["threshold_search"][key]
        if grid != sorted(set(grid)) or default not in grid or not all(limits[0] < cut < limits[1] for cut in grid):
            raise ValueError(f"Invalid threshold candidates for {key}.")
    candidates = generate_candidates(plan)
    data = prepare_run(root, root / plan["initial_plans"]["E01"])
    truth = DEFINITION.encode(data.frame[TARGET]).cat.codes
    if np.bincount(truth).tolist() != [100, 284] or any(len(fold.inner) != 5 for fold in data.folds):
        raise ValueError("Expected the frozen class counts and five saved inner folds per participant.")
    directory = root / "outputs" / NOTEBOOKS[arm] / PHASE
    provenance = data.provenance.copy()
    if arm == "E02":
        e02 = yaml.safe_load((root / plan["initial_plans"][arm]).read_text(encoding="utf-8"))
        audit = audit_valence(data.frame, data.folds, root / e02["valence_directory"], root / e02["valence_source"])
        archived = read_json(directory.parent / "metadata/valence_integration/valence_audit.json")
        for key in ("artifact_sha256", "prediction_sha256"):
            if audit.summary[key] != archived[key]:
                raise ValueError(f"The Valence export differs from the previously verified archive ({key}).")
            provenance[f"valence_{key}"] = audit.summary[key]
        data.valence = align_valence(audit, data.frame, data.folds)
        provenance["valence_verified_prediction_tables"] = audit.summary["valid_prediction_tables"]
    seed = plan["random_seed"]
    modules = ("joint_optimisation", "experiment_runner", "sampling", "sensor_selection", "threshold_optimisation",
               "valence_integration")
    config = {
        "experiment": arm, "phase": PHASE, "plan": plan, "random_seed": seed, "candidates": candidates,
        "candidate_space_sha256": fingerprint({"candidates": candidates, "thresholds": plan["threshold_search"]}),
        "sensor_columns": {name: list(load_feature_manifest(root / "valence_model/feature_manifest.json").columns(name))
                           for name in plan["sensor_representations"]},
        "inputs": ["sensors", PREDICTED_VALENCE] if data.valence is not None else ["sensors"],
        "target_boundary": 2.0, "data_provenance": provenance, "fold_count": len(data.folds),
        "inner_fits_per_arm": len(data.folds) * 5 * len(candidates), "outer_refits_per_arm": len(data.folds),
        "repository_base_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                                 text=True, check=False).stdout.strip() or None,
        "phase_code_sha256": {name: file_sha256(Path(__file__).with_name(name + ".py")) for name in modules},
        "tie_break": "Within a trial, prefer the native threshold then the closest cut then the lower cut. "
                     "Across trials, prefer a native threshold then the earlier seeded candidate.",
        "roc_score": "Right-inclusive empirical percentile of the native score in the original training rows.",
    }
    return JointRun(data, arm, directory, config)


def sensor_masks(train: np.ndarray, labels: np.ndarray, plan: dict) -> dict[tuple, tuple[int, ...]]:
    """Prepare all candidate sensor masks from original training rows, before balancing."""
    seed = plan["random_seed"]
    imputed = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(train)
    variable = np.flatnonzero(np.ptp(imputed, axis=0) > 0)
    _, distinct = np.unique(imputed[:, variable], axis=1, return_index=True)
    unique = variable[np.sort(distinct)]
    redundancy = fit_sensor_selection(train, labels, plan["spearman_cutoff"], seed)
    ranker = model_family("binary", "extra_trees").factory(seed, **plan["tree_selector"])
    ranker.fit(imputed[:, unique], labels)
    tree_rank = unique[np.argsort(-ranker.feature_importances_, kind="stable")]
    masks = {
        ("all", None): tuple(range(train.shape[1])),
        ("constant_duplicate", None): tuple(map(int, unique)),
        ("correlation", None): selected_sensors(redundancy, None),
    }
    for selection in plan["feature_preparation"]:
        method, count = selection["method"], selection.get("sensor_count")
        if method == "mutual_information":
            masks[method, count] = selected_sensors(redundancy, count)
        if method == "tree_importance":
            masks[method, count] = tuple(sorted(map(int, tree_rank[:count])))
        if (method, count) not in masks or not masks[method, count]:
            raise ValueError(f"Selector {method} has no usable sensor columns.")
    return masks


def _apply_features(partition: FoldData, sensors: tuple[int, ...], *, include_valence: bool) -> FoldData:
    columns = (*sensors, partition.train_x.shape[1] - 1) if include_valence else sensors
    return replace(partition, train_x=partition.train_x[:, columns], held_x=partition.held_x[:, columns])


def _fit_scores(partition: FoldData, candidate: dict, seed: int, *, training_reference: bool):
    svm = candidate["model"] in SVM_FAMILIES
    scoring_partition = replace(partition, held_x=np.concatenate([partition.held_x, partition.train_x])) \
        if training_reference else partition
    labels, values, diagnostics = _fit_predict(
        scoring_partition, DEFINITION, candidate["model"], candidate["parameters"], seed,
        collect_scores=True, balancing=candidate["balancing"],
    )
    raw = values[SCORE_COLUMNS[svm]]
    if not np.isfinite(raw).all():
        raise ValueError("The fitted model returned a nonfinite score.")
    size = len(partition.held_y)
    return Scores(partition.held_y, labels[:size], raw[:size], raw[size:] if training_reference else None), diagnostics


def _prepare_fold(run: JointRun, fold: OuterSplit, split, representation: str):
    data = run.data
    sensors = data.features[representation]
    valence = data.valence[fold.outer.name][split.name] if data.valence is not None else None
    partition = _partition(split, data.frame[KEYS[0]].to_numpy(), sensors, data.frame[TARGET], DEFINITION, valence)
    masks = sensor_masks(partition.train_x[:, :sensors.shape[1]], partition.train_y, run.configuration["plan"])
    return partition, masks


def _selected_partition(base: tuple, candidate: dict, include_valence: bool):
    partition, masks = base
    option = candidate["feature_preparation"]
    chosen = masks[option["method"], option.get("sensor_count")]
    return _apply_features(partition, chosen, include_valence=include_valence), chosen


def joint_outer_fold(run: JointRun, fold: OuterSplit) -> dict:
    """Select jointly using the grouped inner holdouts, then fit once on the outer training data."""
    started = perf_counter()
    config = run.configuration
    plan = config["plan"]
    seed = config["random_seed"]
    include_valence = run.data.valence is not None
    prepared = {
        (representation, split.name): _prepare_fold(run, fold, split, representation)
        for representation in plan["sensor_representations"] for split in fold.inner
    }
    reference_representation = plan["sensor_representations"][0]
    all_held = np.concatenate([prepared[reference_representation, split.name][0].held_rows for split in fold.inner])
    outer_train = np.flatnonzero(run.data.frame[KEYS[0]].isin(fold.outer.train))
    np.testing.assert_array_equal(np.sort(all_held), outer_train)
    trials = []
    for candidate in config["candidates"]:
        svm = candidate["model"] in SVM_FAMILIES
        inner = []
        warnings = set()
        for split in fold.inner:
            base = prepared[candidate["representation"], split.name]
            selected, _ = _selected_partition(base, candidate, include_valence)
            scores, diagnostics = _fit_scores(selected, candidate, seed, training_reference=svm)
            inner.append(scores)
            warnings.update(diagnostics)
        grid = plan["threshold_search"]["svm_percentile_offset" if svm else "probability"]
        cut, score_grid = select_threshold(inner, grid, svm)
        scores_by_cut = {row["candidate"]: row["pooled_inner_balanced_accuracy"] for row in score_grid}
        trials.append({
            "candidate_id": candidate["candidate_id"], "inner_balanced_accuracy": scores_by_cut[cut],
            "native_inner_balanced_accuracy": scores_by_cut[BASE_THRESHOLDS[svm]], "threshold_candidate": cut,
            "native_threshold": cut == BASE_THRESHOLDS[svm], "threshold_scores": score_grid,
            "warnings": sorted(warnings),
        })
    best = max(trials, key=lambda row: (row["inner_balanced_accuracy"], row["native_threshold"]))
    winner = config["candidates"][best["candidate_id"] - 1]
    svm = winner["model"] in SVM_FAMILIES
    # Build the outer fit and inspect its scores only after inner selection is final.
    base = _prepare_fold(run, fold, fold.outer, winner["representation"])
    part, sensors = _selected_partition(base, winner, include_valence)
    scores, warnings = _fit_scores(part, winner, seed, training_reference=True)
    predictions, cut, quantile = _rule(scores, best["threshold_candidate"], svm)
    percentile = np.searchsorted(np.sort(scores.train), scores.held, side="right") / len(scores.train)
    held = run.data.frame.iloc[part.held_rows][KEYS + [TARGET]].copy()
    classes = np.asarray(DEFINITION.classes)
    held = held.assign(
        outer_fold=fold.outer.name, encoded_target=scores.truth, prediction=predictions, target_boundary_1=2.0,
        target_label=classes[scores.truth], prediction_label=classes[predictions], native_prediction=scores.default,
        native_score=scores.held, roc_score=percentile,
    )
    columns = config["sensor_columns"][winner["representation"]]
    selected_features = [columns[i] for i in sensors]
    if include_valence:
        selected_features.append(PREDICTED_VALENCE)
    metadata = {
        "outer_fold": fold.outer.name, "selected_pipeline": winner, "selected_features": selected_features,
        "selected_sensor_count": len(sensors), "selected_inner_balanced_accuracy": best["inner_balanced_accuracy"],
        "threshold_kind": "svm_percentile_offset" if svm else "probability",
        "threshold_candidate": best["threshold_candidate"], "native_threshold": best["native_threshold"],
        "outer_applied_threshold": cut, "outer_training_margin_quantile": quantile,
        "outer_boundaries": list(part.boundaries), "inner_boundaries": {split.name: [2.0] for split in fold.inner},
        "trials": trials, "outer_fit_warnings": warnings, "duration_seconds": perf_counter() - started,
    }
    return {"predictions": held.to_dict(orient="records"), "metadata": metadata}


def _init_worker(run: JointRun):
    global _run
    _run = run


def _execute(fold: OuterSplit):
    with threadpool_limits(limits=1):
        return joint_outer_fold(_run, fold)


def _record_result(run: JointRun, paths: dict, signature: str, checkpoints: dict) -> dict:
    folds = [checkpoints[fold.outer.name]["metadata"] for fold in run.data.folds]
    predictions = pd.DataFrame([row for block in checkpoints.values() for row in block["predictions"]]).sort_values(KEYS)
    verify_predictions(run.data.frame, predictions, run.data.folds)
    np.testing.assert_array_equal(predictions["encoded_target"], DEFINITION.encode(predictions[TARGET]).cat.codes)
    if not predictions["roc_score"].between(0.0, 1.0).all() or not predictions["target_boundary_1"].eq(2.0).all():
        raise ValueError("Saved predictions have invalid ranking scores or target boundaries.")
    scores = evaluate("binary", predictions["encoded_target"].to_numpy(), predictions["prediction"].to_numpy(),
                      DEFINITION.classes, predictions["roc_score"].to_numpy())
    write_csv(paths["predictions"], predictions)
    write_json(paths["training_metadata"], {"configuration_fingerprint": signature, "folds": folds})
    result = {
        "configuration_fingerprint": signature, "experiment": run.arm, "target": DEFINITION.identifier,
        "metrics": scores, "observations": len(predictions), "participants": predictions[KEYS[0]].nunique(),
        "completed_folds": len(folds), "inner_model_fits": run.configuration["inner_fits_per_arm"],
        "outer_refits": run.configuration["outer_refits_per_arm"],
        "folds_with_fit_warnings": sum(bool(row["outer_fit_warnings"]) or any(trial["warnings"] for trial in row["trials"])
                                      for row in folds),
        "summed_fold_seconds": sum(row["duration_seconds"] for row in folds),
        "artifact_sha256": {key: file_sha256(paths[key]) for key in ("configuration", "predictions", "training_metadata")},
    }
    write_json(paths["metrics"], result)
    return result


def run_joint_experiment(run: JointRun, workers: int = 1, *, benchmark: bool = False, verbose: bool = False):
    """Fit or resume fingerprinted outer folds. Keep exactly one completed result per arm."""
    if workers < 1:
        raise ValueError("At least one worker is required.")
    paths = artifact_paths(run.directory, STEM)
    paths["configuration"].parent.mkdir(parents=True, exist_ok=True)
    with (run.directory / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        cached = _cached_configuration(paths, run.configuration)
        if cached is not None:
            return cached
        if paths["configuration"].is_file():
            stored = read_json(paths["configuration"])
            signature = stored.pop("configuration_fingerprint")
            expected = {**run.configuration, "repository_base_commit": stored["repository_base_commit"]}
            if stored != expected or fingerprint(stored) != signature:
                raise ValueError("Existing output uses a different plan or code. Preserve this iteration before starting another.")
        else:
            signature = fingerprint(run.configuration)
            write_json(paths["configuration"], {**run.configuration, "configuration_fingerprint": signature})

        partial = paths["checkpoint"].with_suffix("")
        checkpoints = {}
        pending = []
        for fold in run.data.folds:
            name = fold.outer.name
            path = partial / f"{name}.json"
            if path.is_file():
                record = read_json(path)
                if record["configuration_fingerprint"] != signature or record["metadata"]["outer_fold"] != name:
                    raise ValueError(f"Checkpoint provenance differs in {name}.")
                checkpoints[name] = record
            else:
                pending.append(fold)

        def save_fold(record):
            name = record["metadata"]["outer_fold"]
            record["configuration_fingerprint"] = signature
            write_json(partial / f"{name}.json", record)
            checkpoints[name] = record
            if verbose and (len(checkpoints) % 8 == 0 or len(checkpoints) == len(run.data.folds)):
                print(f"{run.arm}: {len(checkpoints)}/{len(run.data.folds)} outer folds complete", flush=True)

        if benchmark:
            if not checkpoints:
                _init_worker(run)
                save_fold(_execute(pending[0]))
            timing = next(iter(checkpoints.values()))["metadata"]["duration_seconds"]
            return {"experiment": run.arm, "benchmark_fold_seconds": timing,
                    "estimated_serial_fit_seconds": timing * len(run.data.folds),
                    "inner_fits_per_arm": run.configuration["inner_fits_per_arm"]}
        if pending and workers == 1:
            _init_worker(run)
            for fold in pending:
                save_fold(_execute(fold))
        elif pending:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(run,)) as pool:
                futures = [pool.submit(_execute, fold) for fold in pending]
                for future in as_completed(futures):
                    save_fold(future.result())

        result = _record_result(run, paths, signature, checkpoints)
        for name in checkpoints:
            (partial / f"{name}.json").unlink()
        partial.rmdir()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=NOTEBOOKS, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--benchmark", action="store_true", help="Time and checkpoint the first production fold.")
    args = parser.parse_args()
    run = prepare_joint_run(Path.cwd(), args.experiment)
    result = run_joint_experiment(run, args.workers, benchmark=args.benchmark, verbose=True)
    if "metrics" in result:
        print(f"{run.arm}: balanced accuracy {result['metrics']['balanced_accuracy']:.2%} on {result['observations']} scenes")
    else:
        print(result)


if __name__ == "__main__":
    main()
