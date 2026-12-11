"""Run the focused Stage 3 search in the original nested LOPO partitions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET, file_sha256
from .experiment_runner import _cached_configuration
from .feature_selection_stability import _verified_record
from .io import artifact_paths, fingerprint, read_json, write_json
from .joint_optimisation import (
    DEFINITION, NOTEBOOKS, JointRun, PHASE as PREVIOUS_PHASE, STEM as PREVIOUS_STEM, _record_result, prepare_joint_run,
)
from .threshold_optimisation import BASE_THRESHOLDS, _rule, select_threshold
from .training import _partition
from .valence_aware import candidate_panels, fit_scores, prepare_sensors
from .valence_integration import PREDICTED_VALENCE

PHASE = "valence_aware_optimisation"
STEM = "T02-A_valence_aware_optimised"
CONFIG = "configs/valence_aware_optimisation_experiments.yaml"


def prepare_aware_run(root: Path, arm: str, path: Path | None = None) -> JointRun:
    """Verify the previous archive and the frozen, cross-fitted inputs for this arm."""
    path = path or root / CONFIG
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (plan["phase"], plan["target"], plan["selection_metric"]) != (PHASE, "T02-A", "balanced_accuracy"):
        raise ValueError("Iteration 2 uses the fixed T02-A target and balanced accuracy.")
    cutoffs = plan["correlation_cutoffs"]
    if cutoffs != sorted(set(cutoffs)) or not cutoffs or not all(0 < cut < 1 for cut in cutoffs):
        raise ValueError("Supply distinct, sorted Spearman filtering thresholds between zero and one.")
    for name, default, limits in (("probability", .5, (0, 1)), ("svm_percentile_offset", 0., (-1, 1))):
        grid = plan["threshold_search"][name]
        if grid != sorted(set(grid)) or default not in grid or not all(limits[0] < value < limits[1] for value in grid):
            raise ValueError(f"The decision grid for {name} must include the native rule and valid alternatives.")
    panels = candidate_panels(plan)
    source = prepare_joint_run(root, arm)
    _, previous_config, previous = _verified_record(source.directory, PREVIOUS_STEM)
    provenance = source.configuration["data_provenance"]
    for key in ("dataset_sha256", "split_sha256", "feature_manifest_sha256"):
        if previous_config["data_provenance"][key] != provenance[key]:
            raise ValueError(f"Iteration 2 requires the same frozen {key} as Iteration 1.")
    if arm == "E02":
        for key in ("valence_artifact_sha256", "valence_prediction_sha256"):
            if previous_config["data_provenance"][key] != provenance[key]:
                raise ValueError(f"Iteration 2 requires the same frozen {key} as Iteration 1.")
    candidates = panels[arm]
    modules = ("valence_aware", "valence_aware_optimisation")
    config = {
        **source.configuration,
        "plan": plan, "random_seed": plan["random_seed"], "phase": PHASE, "candidates": candidates,
        "candidate_space_sha256": fingerprint({"candidates": candidates, "thresholds": plan["threshold_search"]}),
        "matched_budget_sha256": fingerprint({"panels": panels, "thresholds": plan["threshold_search"]}),
        "inner_fits_per_arm": len(source.data.folds) * 5 * len(candidates),
        "iteration_1_configuration_fingerprint": previous["configuration_fingerprint"],
        "iteration_1_predictions_sha256": previous["artifact_sha256"]["predictions"],
        "iteration_1_phase": PREVIOUS_PHASE,
        "phase_code_sha256": {**source.configuration["phase_code_sha256"], **{
            name: file_sha256(Path(__file__).with_name(name + ".py")) for name in modules
        }},
        "preprocessing": "Training median, constant/duplicate and Spearman filtering, then training standardisation. "
                         "A01 and A02 append the unscaled binary code after sensor preparation. A02 then appends "
                         "each scaled sensor multiplied by minus one for code zero or plus one for code one.",
        "kernel": "RBF of the prepared input. A03 scales every cross-class entry by 1 - rho and keeps "
                  "same-class entries unchanged. At rho zero the exact sensor-only RBF is used.",
        "class_weights": "Low-to-High fit weights have mean one on the original training rows. "
                         "Inverse frequency recomputes High / Low counts in that training split.",
        "tie_break": "Within a trial, prefer native, then the closest cut to native, then the lower cut. "
                     "Across trials, prefer native then the earlier seeded trial for scores within 1e-12 of best.",
    }
    return replace(source, directory=source.directory.parent / PHASE, configuration=config)


def _prepare_partition(run: JointRun, fold, split, representation: str):
    data = run.data
    partition = _partition(split, data.frame[KEYS[0]].to_numpy(), data.features[representation],
                           data.frame[TARGET], DEFINITION)
    sensors = prepare_sensors(partition.train_x, partition.held_x, run.configuration["plan"]["correlation_cutoffs"])
    valence = data.valence[fold.outer.name][split.name] if data.valence is not None else None
    return partition, sensors, valence


def _score_candidate(prepared, candidate: dict, seed: int, *, outer=False):
    part, sensors, valence = prepared
    return fit_scores(sensors[candidate["correlation_cutoff"]], part.train_y, part.held_y, candidate,
                      seed, valence, outer=outer)


def select_pipeline(trials: list[dict]) -> dict:
    """Choose using grouped inner scores alone, with deterministic numerical ties."""
    best = max(row["inner_balanced_accuracy"] for row in trials)
    tied = [row for row in trials if best - row["inner_balanced_accuracy"] <= 1e-12]
    return max(tied, key=lambda row: (row["native_threshold"], -row["candidate_id"]))


def fit_outer_fold(run: JointRun, fold) -> dict:
    """Fit 42 shared-budget candidates on five inner partitions and refit one winner."""
    started = perf_counter()
    config = run.configuration
    seed = config["random_seed"]
    cuts = config["plan"]["threshold_search"]
    prepared = {(rep, split.name): _prepare_partition(run, fold, split, rep)
                for rep in config["sensor_columns"] for split in fold.inner}
    all_held = np.concatenate([prepared["FS01", split.name][0].held_rows for split in fold.inner])
    np.testing.assert_array_equal(np.sort(all_held), np.flatnonzero(run.data.frame[KEYS[0]].isin(fold.outer.train)))
    trials = []
    for candidate in config["candidates"]:
        svm = candidate["model"] == "rbf_svm"
        fits = [_score_candidate(prepared[candidate["representation"], split.name], candidate, seed)
                for split in fold.inner]
        cut, grid = select_threshold([scores for scores, _, _ in fits],
                                     cuts["svm_percentile_offset" if svm else "probability"], svm)
        by_cut = {row["candidate"]: row["pooled_inner_balanced_accuracy"] for row in grid}
        trials.append({
            "candidate_id": candidate["candidate_id"], "inner_balanced_accuracy": by_cut[cut],
            "native_inner_balanced_accuracy": by_cut[BASE_THRESHOLDS[svm]], "threshold_candidate": cut,
            "native_threshold": cut == BASE_THRESHOLDS[svm], "threshold_scores": grid,
            "warnings": sorted({warning for _, _, messages in fits for warning in messages}),
        })
    best = select_pipeline(trials)
    candidate = config["candidates"][best["candidate_id"] - 1]
    svm = candidate["model"] == "rbf_svm"
    outer = _prepare_partition(run, fold, fold.outer, candidate["representation"])
    partition, prepared_sensors, _ = outer
    scores, weights, warnings = _score_candidate(outer, candidate, seed, outer=True)
    predictions, threshold, quantile = _rule(scores, best["threshold_candidate"], svm)
    roc_score = np.searchsorted(np.sort(scores.train), scores.held, side="right") / len(scores.train)
    classes = np.asarray(DEFINITION.classes)
    pred = run.data.frame.iloc[partition.held_rows][KEYS + [TARGET]].assign(
        outer_fold=fold.outer.name, encoded_target=scores.truth, prediction=predictions, target_boundary_1=2.0,
        target_label=classes[scores.truth], prediction_label=classes[predictions], native_prediction=scores.default,
        native_score=scores.held, roc_score=roc_score,
    )
    sensor_mask = prepared_sensors[candidate["correlation_cutoff"]].indices
    columns = config["sensor_columns"][candidate["representation"]]
    sensors = [columns[i] for i in sensor_mask]
    uses_valence = candidate["approach"] in ("A01", "A02") or bool(candidate["rho"])
    metadata = {
        "outer_fold": fold.outer.name, "selected_pipeline": candidate, "selected_sensor_count": len(sensors),
        "selected_sensors": sensors, "uses_valence": uses_valence, "interaction_sensor_count": len(sensors)
        if candidate["approach"] == "A02" else 0,
        "valence_input": PREDICTED_VALENCE if uses_valence else None, "outer_class_weights": weights,
        "selected_inner_balanced_accuracy": best["inner_balanced_accuracy"], "threshold_candidate": best["threshold_candidate"],
        "threshold_kind": "svm_percentile_offset" if svm else "probability", "native_threshold": best["native_threshold"],
        "outer_applied_threshold": threshold, "outer_training_margin_quantile": quantile,
        "outer_boundaries": list(partition.boundaries), "inner_boundaries": {split.name: [2.0] for split in fold.inner},
        "outer_fit_warnings": warnings, "trials": trials, "duration_seconds": perf_counter() - started,
    }
    return {"predictions": pred.to_dict(orient="records"), "metadata": metadata}


def _init_worker(run: JointRun):
    global _run
    _run = run


def _fit_worker(fold):
    with threadpool_limits(limits=1):
        return fit_outer_fold(_run, fold)


def run_aware_experiment(run: JointRun, workers: int = 1, *, verbose: bool = False) -> dict:
    """Reuse verified results or checkpoint completed folds before evaluating the pool."""
    if workers < 1:
        raise ValueError("Supply at least one worker.")
    paths = artifact_paths(run.directory, STEM)
    run.directory.mkdir(parents=True, exist_ok=True)
    with (run.directory / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        cached = _cached_configuration(paths, run.configuration)
        if cached is not None:
            return cached
        signature = fingerprint(run.configuration)
        config = {**run.configuration, "configuration_fingerprint": signature}
        if paths["configuration"].is_file() and read_json(paths["configuration"]) != config:
            raise ValueError("The recorded configuration differs. Preserve this run before applying changes.")
        write_json(paths["configuration"], config)
        partial = paths["checkpoint"].with_suffix("")
        checkpoints, pending = {}, []
        for fold in run.data.folds:
            name = fold.outer.name
            path = partial / f"{name}.json"
            if path.is_file():
                saved = read_json(path)
                if saved["configuration_fingerprint"] != signature or saved["metadata"]["outer_fold"] != name:
                    raise ValueError(f"Checkpoint provenance differs in {name}.")
                checkpoints[name] = saved
            else:
                pending.append(fold)

        def save(record):
            name = record["metadata"]["outer_fold"]
            record["configuration_fingerprint"] = signature
            write_json(partial / f"{name}.json", record)
            checkpoints[name] = record
            if verbose and (len(checkpoints) % 8 == 0 or len(checkpoints) == len(run.data.folds)):
                print(f"{run.arm}: {len(checkpoints)}/{len(run.data.folds)} outer folds complete", flush=True)

        if pending and workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(run,)) as pool:
                for future in as_completed([pool.submit(_fit_worker, fold) for fold in pending]):
                    save(future.result())
        elif pending:
            _init_worker(run)
            for fold in pending:
                save(_fit_worker(fold))
        result = _record_result(run, paths, signature, checkpoints)
        for name in checkpoints:
            (partial / f"{name}.json").unlink()
        partial.rmdir()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=NOTEBOOKS, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run = prepare_aware_run(Path.cwd(), args.experiment)
    result = run_aware_experiment(run, workers=args.workers, verbose=True)
    print(f"{run.arm}: balanced accuracy {result['metrics']['balanced_accuracy']:.2%} on {result['observations']} scenes")


if __name__ == "__main__":
    main()
