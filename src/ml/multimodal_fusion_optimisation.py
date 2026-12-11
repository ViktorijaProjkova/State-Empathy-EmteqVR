"""Jointly select matched early, stacked or hybrid Empathy pipelines inside LOPO."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET, file_sha256
from .experiment_runner import _cached_configuration
from .features import MODALITY_LABELS, load_feature_manifest
from .io import artifact_paths, fingerprint, read_json, write_json
from .joint_optimisation import (
    DEFINITION, NOTEBOOKS, PHASE as EARLY_PHASE, STEM as EARLY_STEM, JointRun, _fit_scores, _prepare_fold,
    _record_result, _selected_partition, prepare_joint_run,
)
from .multimodal_stacking import MetaPartition, crossfit_modalities, sensor_indices, source_manifest
from .threshold_optimisation import BASE_THRESHOLDS, _rule, select_threshold
from .training import FoldData
from .valence_aware_optimisation import select_pipeline
from .valence_integration import PREDICTED_VALENCE

PHASE = "multimodal_fusion_optimisation"
STEM = "T02-A_multimodal_fusion_optimised"
CONFIG = f"configs/{PHASE}_experiments.yaml"
ARCHITECTURES = {"M01": "Early fusion", "M02": "Modality-specific stacking", "M03": "Hybrid fusion"}


@dataclass(frozen=True)
class FusionRun:
    sources: dict[str, JointRun]
    arms: dict[str, JointRun]
    early_trials: dict
    modality_inputs: dict
    shared_output: Path


def candidate_panel(plan: dict, early_candidates: list[dict]) -> list[dict]:
    """Build one candidate list, shared across both architectures that supply inputs."""
    selected = [row for row in early_candidates if row["model"] in ("rbf_svm", "logistic")]
    if [row["candidate_id"] for row in selected] != plan["early_fusion_candidate_ids"]:
        raise ValueError("M01 must use the prespecified Iteration 1 linear and RBF candidates.")
    candidates = [{**row, "architecture": "M01", "early_candidate_id": row["candidate_id"]} for row in selected]
    for architecture, key in (("M02", "stacking_fusion_models"), ("M03", "hybrid_fusion_models")):
        candidates.extend({**fusion, "architecture": architecture, "profile": profile,
                           "representation": base["representation"]}
                          for profile, base in plan["modality_profiles"].items() for fusion in plan[key])
    if not len(candidates) == plan["candidate_budget_per_arm"] <= 42:
        raise ValueError("Both arms require the same compact candidate budget.")
    return [{**candidate, "candidate_id": i} for i, candidate in enumerate(candidates, 1)]


def prepare_fusion_run(root: Path) -> FusionRun:
    """Verify the frozen cohort and early-fusion archives before constructing a matched run."""
    plan = yaml.safe_load((root / CONFIG).read_text(encoding="utf-8"))
    if (plan["phase"], plan["target"], plan["selection_metric"]) != (PHASE, "T02-A", "balanced_accuracy"):
        raise ValueError("This phase requires the frozen midpoint target and balanced accuracy.")
    sources = {arm: prepare_joint_run(root, arm) for arm in NOTEBOOKS}
    source = sources["E01"]
    candidates = candidate_panel(plan, source.configuration["candidates"])
    seed = plan["random_seed"]
    if any(run.configuration["random_seed"] != seed or run.data.folds != source.data.folds for run in sources.values()):
        raise ValueError("Early-fusion reuse requires the exact seed and participant splits.")
    manifest = load_feature_manifest(root / "valence_model/feature_manifest.json")
    groups = {rep: {name: manifest.groups(rep)[name] for name in MODALITY_LABELS} for rep in source.data.features}
    modality_inputs = {}
    for rep, matrix in source.data.features.items():
        names = source.configuration["sensor_columns"][rep]
        if not all(groups[rep].values()) or sorted(sum(groups[rep].values(), ())) != sorted(names):
            raise ValueError("The five modality memberships must cover each sensor feature exactly once.")
        modality_inputs[rep] = {modality: matrix[:, [names.index(name) for name in columns]]
                                for modality, columns in groups[rep].items()}
    shared = {
        "phase": PHASE, "plan": plan, "candidates": candidates, "modalities": groups, "random_seed": seed,
        "candidate_space_sha256": fingerprint({"candidates": candidates, "plan": plan}),
        "threshold_search": source.configuration["plan"]["threshold_search"],
        "base_score": "Linearly interpolated empirical midrank percentile among original base training rows.",
        "meta_provenance": "Reuse four remaining saved participant blocks for the third level. "
                           "Base producers exclude the scored block and all enclosing held-out participants.",
        "early_reuse": "Reuse the matching Iteration 1 grouped inner threshold score summaries. "
                       "The primary comparison refits each selected pipeline on the original outer training split.",
        "tie_break": "Prefer native thresholds among tied cuts, then the nearest and the lower cut. "
                     "For pipeline scores within 1e-12, prefer native operating points then the earlier candidate.",
    }
    early_trials = {}
    arms = {}
    for arm, original in sources.items():
        paths = artifact_paths(original.directory, EARLY_STEM)
        archived = _cached_configuration(paths, original.configuration)
        if archived is None:
            raise ValueError(f"The Iteration 1 archive for {arm} does not match the frozen inputs and fit protocol.")
        records = read_json(paths["training_metadata"])["folds"]
        early_trials[arm] = {row["outer_fold"]: row["trials"] for row in records}
        if list(early_trials[arm]) != [fold.outer.name for fold in source.data.folds]:
            raise ValueError(f"Missing or unordered Iteration 1 inner scores for {arm}.")
        configurations = [row for row in candidates if row["architecture"] != "M01"]
        config = {**original.configuration, **shared,
                  "modalities": {rep: {name: list(cols) for name, cols in by_modality.items()}
                                 for rep, by_modality in groups.items()},
                  "iteration_1_configuration_fingerprint": archived["configuration_fingerprint"],
                  "iteration_1_training_metadata_sha256": archived["artifact_sha256"]["training_metadata"],
                  "inner_fits_per_arm": len(configurations) * 5 * len(source.data.folds),
                  "early_candidate_inner_fits_reused_per_arm": len(plan["early_fusion_candidate_ids"]) * 5 * len(source.data.folds),
                  "phase_code_sha256": {**original.configuration["phase_code_sha256"], **{
                      module: file_sha256(Path(__file__).with_name(module + ".py"))
                      for module in ("multimodal_stacking", "multimodal_fusion_optimisation", "valence_aware_optimisation")
                  }}}
        arms[arm] = replace(original, directory=original.directory.parent / PHASE, configuration=config)
    return FusionRun(sources, arms, early_trials, modality_inputs, arms["E01"].directory / "metadata")


def fusion_inputs(meta: MetaPartition, sensors: tuple[np.ndarray, np.ndarray] | None,
                  valence: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    """Build meta matrices from common sensor scores and the optional frozen Valence bit."""
    matrices = []
    for i, stack in enumerate((meta.train_scores, meta.held_scores)):
        fields = [stack] if sensors is None else [sensors[i], stack]
        if valence is not None:
            bit = valence[i].reshape(-1)
            if len(bit) != len(stack) or not np.isin(bit, [0, 1]).all():
                raise ValueError("A fusion partition requires an aligned exported binary Valence feature.")
            fields.append(bit)
        matrices.append(np.column_stack(fields))
    return tuple(matrices)


def _fit_stacked(run: FusionRun, arm: str, candidate: dict, fold, split, meta: MetaPartition,
                 target: np.ndarray, sensor_cache: dict):
    data = run.arms[arm].data
    config = run.arms[arm].configuration
    train, held = meta.train_rows, meta.held_rows
    valence = data.valence[fold.outer.name][split.name] if data.valence is not None else None
    sensors = None
    selected_columns = []
    if candidate["architecture"] == "M03":
        rep, prep = candidate["representation"], candidate["preparation"]
        key = (split.name, rep, prep)
        if key not in sensor_cache:
            matrix = data.features[rep]
            cols = sensor_indices(matrix[train], prep, config["plan"]["spearman_cutoff"])
            sensor_cache[key] = ((matrix[train][:, cols], matrix[held][:, cols]), cols)
        sensors, indices = sensor_cache[key]
        selected_columns = [config["sensor_columns"][rep][i] for i in indices]
    train_x, held_x = fusion_inputs(meta, sensors, valence)
    part = FoldData(train_x, held_x, target[train], target[held], held, DEFINITION.boundaries)
    svm = candidate["model"] == "rbf_svm"
    scores, messages = _fit_scores(part, candidate, config["random_seed"], training_reference=svm or split is fold.outer)
    features = selected_columns + [f"{modality}_empathy_score" for modality in run.modality_inputs[candidate["representation"]]]
    if valence is not None:
        features.append(PREDICTED_VALENCE)
    return part, scores, messages, features


def _archive_trial(run: FusionRun, arm: str, fold, candidate: dict) -> dict:
    old_id = candidate["early_candidate_id"]
    old = run.early_trials[arm][fold.outer.name][old_id - 1]
    if old["candidate_id"] != old_id:
        raise ValueError("Archived M01 inner summaries have mismatched candidate IDs.")
    return {**old, "candidate_id": candidate["candidate_id"], "score_source": "Iteration 1 grouped inner archive"}


def _choose_stacked_threshold(fits, candidate, config) -> dict:
    svm = candidate["model"] == "rbf_svm"
    cuts = config["threshold_search"]["svm_percentile_offset" if svm else "probability"]
    cut, grid = select_threshold([item[1] for item in fits], cuts, svm)
    values = {row["candidate"]: row["pooled_inner_balanced_accuracy"] for row in grid}
    return {"candidate_id": candidate["candidate_id"], "inner_balanced_accuracy": values[cut],
            "native_inner_balanced_accuracy": values[BASE_THRESHOLDS[svm]], "threshold_candidate": cut,
            "native_threshold": cut == BASE_THRESHOLDS[svm], "threshold_scores": grid,
            "warnings": sorted({message for item in fits for message in item[2]}), "score_source": "Iteration 3 grouped inner fits"}


def _finish_fold(run, arm, fold, candidate, chosen, trials, part, scores, warnings, features, score_hash):
    classes = np.asarray(DEFINITION.classes)
    svm = candidate["model"] == "rbf_svm"
    predictions, threshold, quantile = _rule(scores, chosen["threshold_candidate"], svm)
    reference = np.searchsorted(np.sort(scores.train), scores.held, side="right") / len(scores.train)
    frame = run.arms[arm].data.frame
    pred = frame.iloc[part.held_rows][KEYS + [TARGET]].assign(
        outer_fold=fold.outer.name, encoded_target=scores.truth, prediction=predictions, target_boundary_1=2.0,
        target_label=classes[scores.truth], prediction_label=classes[predictions], native_prediction=scores.default,
        native_score=scores.held, roc_score=reference,
    )
    if (PREDICTED_VALENCE in features) != (arm == "E02"):
        raise ValueError(f"Winner received the wrong input set for {arm}.")
    metadata = {
        "outer_fold": fold.outer.name, "selected_pipeline": candidate, "selected_features": features,
        "selected_inner_balanced_accuracy": chosen["inner_balanced_accuracy"], "trials": trials,
        "threshold_candidate": chosen["threshold_candidate"], "native_threshold": chosen["native_threshold"],
        "threshold_kind": "svm_percentile_offset" if svm else "probability", "outer_applied_threshold": threshold,
        "outer_training_margin_quantile": quantile, "outer_boundaries": list(part.boundaries),
        "inner_boundaries": {split.name: list(DEFINITION.boundaries) for split in fold.inner},
        "outer_fit_warnings": warnings, "shared_outer_modality_scores_sha256": score_hash,
    }
    return {"predictions": pred.to_dict(orient="records"), "metadata": metadata}


def fit_fusion_fold(run: FusionRun, fold) -> dict:
    """Reuse each base fit across both arms and select using grouped inner scores only."""
    started = perf_counter()
    config = run.arms["E01"].configuration
    plan = config["plan"]
    frame = run.arms["E01"].data.frame
    participants = frame[KEYS[0]].to_numpy()
    target = DEFINITION.encode(frame[TARGET]).cat.codes.to_numpy()
    metas, provenance, outer_provenance, cache = {}, {}, {}, {}
    for name, profile in plan["modality_profiles"].items():
        metas[name], provenance[name] = crossfit_modalities(
            participants, fold, profile, run.modality_inputs[profile["representation"]], target, DEFINITION,
            config["random_seed"], plan["spearman_cutoff"], selected_splits=tuple(split.name for split in fold.inner), cache=cache,
        )
    sensor_cache, selections = {}, {}
    for arm in run.arms:
        trials = []
        for candidate in config["candidates"]:
            if candidate["architecture"] == "M01":
                trials.append(_archive_trial(run, arm, fold, candidate))
                continue
            fits = [_fit_stacked(run, arm, candidate, fold, split, metas[candidate["profile"]][split.name], target, sensor_cache)
                    for split in fold.inner]
            trials.append(_choose_stacked_threshold(fits, candidate, config))
        best = select_pipeline(trials)
        selections[arm] = (config["candidates"][best["candidate_id"] - 1], best, trials)
    # Only construct the outer scoring inputs after both arm selections are final.
    outer = {}
    for candidate, _, _ in selections.values():
        name = candidate.get("profile")
        if name is not None and name not in outer:
            profile = plan["modality_profiles"][name]
            outer[name], outer_provenance[name] = crossfit_modalities(
                participants, fold, profile, run.modality_inputs[profile["representation"]], target, DEFINITION,
                config["random_seed"], plan["spearman_cutoff"], selected_splits=(fold.outer.name,), cache=cache,
            )
    work = {"outer_fold": fold.outer.name, **source_manifest(fold), "inner_profiles": provenance,
            "outer_profiles": outer_provenance}
    results = {}
    for arm, (candidate, best, trials) in selections.items():
        score_hash = None
        if candidate["architecture"] == "M01":
            original = run.sources[arm]
            base = _prepare_fold(original, fold, fold.outer, candidate["representation"])
            part, indices = _selected_partition(base, candidate, arm == "E02")
            scores, warnings = _fit_scores(part, candidate, config["random_seed"], training_reference=True)
            features = [config["sensor_columns"][candidate["representation"]][i] for i in indices]
            if arm == "E02":
                features.append(PREDICTED_VALENCE)
        else:
            name = candidate["profile"]
            part, scores, warnings, features = _fit_stacked(
                run, arm, candidate, fold, fold.outer, outer[name][fold.outer.name], target, sensor_cache,
            )
            score_hash = outer_provenance[name]["score_sha256"][fold.outer.name]
        results[arm] = _finish_fold(run, arm, fold, candidate, best, trials, part, scores, warnings, features, score_hash)
    work["duration_seconds"] = perf_counter() - started
    for result in results.values():
        result["metadata"]["duration_seconds"] = work["duration_seconds"]
        result["metadata"]["shared_modality_provenance_sha256"] = fingerprint(work)
    return {"arms": results, "stacking": work}


def _init_worker(run: FusionRun):
    global _run
    _run = run


def _fit_worker(fold):
    with threadpool_limits(limits=1):
        return fit_fusion_fold(_run, fold)


def run_fusion_experiment(run: FusionRun, workers: int = 1, *, verbose: bool = False) -> dict:
    """Checkpoint matched folds atomically and reuse fully verified outputs."""
    if workers < 1:
        raise ValueError("Choose at least one worker.")
    paths = {arm: artifact_paths(item.directory, STEM) for arm, item in run.arms.items()}
    run.shared_output.mkdir(parents=True, exist_ok=True)
    shared_path = run.shared_output / "stacking_provenance.json"
    partial = run.shared_output / "fold_checkpoints"
    with (run.shared_output / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        cached = {arm: _cached_configuration(paths[arm], item.configuration) for arm, item in run.arms.items()}
        if all(cached.values()) and shared_path.is_file():
            expected = file_sha256(shared_path)
            if all(item.get("shared_modality_provenance_sha256") == expected for item in cached.values()):
                return cached
        signatures = {arm: fingerprint(item.configuration) for arm, item in run.arms.items()}
        for arm, item in run.arms.items():
            record = {**item.configuration, "configuration_fingerprint": signatures[arm]}
            path = paths[arm]["configuration"]
            if path.is_file() and read_json(path) != record:
                raise ValueError("The new configuration differs from an existing run. Preserve the existing outputs first.")
            write_json(path, record)
        folds = run.arms["E01"].data.folds
        checkpoints, pending = {}, []
        for fold in folds:
            name = fold.outer.name
            path = partial / f"{name}.json"
            if path.is_file():
                saved = read_json(path)
                if saved["signatures"] != signatures or saved["stacking"]["outer_fold"] != name:
                    raise ValueError(f"Checkpoint does not match the candidate panel or split {name}.")
                checkpoints[name] = saved
            else:
                pending.append(fold)

        def save(record):
            name = record["stacking"]["outer_fold"]
            record["signatures"] = signatures
            write_json(partial / f"{name}.json", record)
            checkpoints[name] = record
            if verbose and (len(checkpoints) % 8 == 0 or len(checkpoints) == len(folds)):
                print(f"Matched folds complete: {len(checkpoints)}/{len(folds)}", flush=True)

        if pending and workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(run,)) as pool:
                for future in as_completed([pool.submit(_fit_worker, fold) for fold in pending]):
                    save(future.result())
        elif pending:
            _init_worker(run)
            for fold in pending:
                save(_fit_worker(fold))
        write_json(shared_path, {"folds": [checkpoints[fold.outer.name]["stacking"] for fold in folds]})
        results = {}
        for arm, item in run.arms.items():
            records = {name: record["arms"][arm] for name, record in checkpoints.items()}
            result = _record_result(item, paths[arm], signatures[arm], records)
            result["shared_modality_provenance_sha256"] = file_sha256(shared_path)
            write_json(paths[arm]["metrics"], result)
            results[arm] = result
        for name in checkpoints:
            (partial / f"{name}.json").unlink()
        partial.rmdir()
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = run_fusion_experiment(prepare_fusion_run(Path.cwd()), workers=args.workers, verbose=True)
    for arm, row in result.items():
        print(f"{arm}: balanced accuracy {row['metrics']['balanced_accuracy']:.2%} on {row['observations']} scenes")


if __name__ == "__main__":
    main()
