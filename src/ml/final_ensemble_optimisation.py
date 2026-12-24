"""Matched final nested selection of early fusion, stacking or a score-level ensemble."""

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
from .io import artifact_paths, fingerprint, read_json, write_json
from .joint_optimisation import DEFINITION, _fit_scores, _prepare_fold, _record_result, _selected_partition
from .multimodal_fusion_optimisation import (
    NOTEBOOKS, PHASE as FUSION_PHASE, STEM as FUSION_STEM, FusionRun, _choose_stacked_threshold, _finish_fold,
    fusion_inputs, prepare_fusion_run,
)
from .multimodal_stacking import MetaPartition, crossfit_modalities, source_manifest
from .training import FoldData
from .valence_aware_optimisation import select_pipeline
from .valence_integration import PREDICTED_VALENCE

PHASE = "final_ensemble_optimisation"
STEM = "T02-A_final_ensemble_optimised"
CONFIG = f"configs/{PHASE}_experiments.yaml"
ARCHITECTURES = {"M01": "Early fusion", "M02": "Modality-specific stacking", "M04": "Global and modality score ensemble"}
GLOBAL_FEATURE = "global_empathy_score"


@dataclass(frozen=True)
class EnsembleRun:
    fusion: FusionRun
    arms: dict
    historical_trials: dict
    historical_meta: dict
    shared_output: Path


def final_panel(plan, previous_candidates, profiles):
    """Keep the established RBF and stacking references and add twenty score ensembles."""
    fallback = []
    for candidate in previous_candidates:
        if candidate["architecture"] == "M02" or (candidate["architecture"] == "M01" and candidate["model"] == "rbf_svm"):
            fallback.append({**candidate, "archived_candidate_id": candidate["candidate_id"]})
    additions = [{**model, "architecture": "M04", "profile": name, "representation": profile["representation"],
                  "meta_profile": f"{name}_with_global"}
                 for name, profile in profiles.items() for model in plan["ensemble_fusion_models"]]
    panel = fallback + additions
    if len(panel) != plan["candidate_budget_per_arm"] or len(panel) > 42:
        raise ValueError("The two arms require one identical compact panel of at most 42 trials.")
    return [{**candidate, "candidate_id": i} for i, candidate in enumerate(panel, 1)]


def prepare_ensemble_run(root: Path) -> EnsembleRun:
    """Require verified historical inputs and freeze the final matching protocol."""
    plan = yaml.safe_load((root / CONFIG).read_text(encoding="utf-8"))
    if (plan["phase"], plan["target"], plan["selection_metric"]) != (PHASE, "T02-A", "balanced_accuracy"):
        raise ValueError("Final selection uses only the fixed midpoint target and balanced accuracy.")
    fusion = prepare_fusion_run(root)
    prior = fusion.arms["E01"].configuration
    if plan["random_seed"] != prior["random_seed"] or set(plan["global_models"]) != set(fusion.modality_inputs):
        raise ValueError("Expected the frozen seed and a global model for each sensor representation.")
    if any(rep != spec["representation"] or spec["model"] != "rbf_svm" or spec["preparation"] != "correlation"
           or spec["balancing"] != "class_weight" for rep, spec in plan["global_models"].items()):
        raise ValueError("Both fixed global estimators must use weighted and correlation-filtered sensor RBF SVMs.")
    profiles = prior["plan"]["modality_profiles"]
    candidates = final_panel(plan, prior["candidates"], profiles)
    historical_path = fusion.shared_output / "stacking_provenance.json"
    historical_hash = file_sha256(historical_path)
    historical_meta = {fold["outer_fold"]: fold for fold in read_json(historical_path)["folds"]}
    arms, history = {}, {}
    for arm, source in fusion.arms.items():
        cfg = source.configuration
        paths = artifact_paths(source.directory, FUSION_STEM)
        cached = _cached_configuration(paths, cfg)
        if cached is None or cached["shared_modality_provenance_sha256"] != historical_hash:
            raise ValueError(f"The Iteration 3 archive for {arm} does not match its participant and scoring provenance.")
        rows = read_json(paths["training_metadata"])["folds"]
        history[arm] = {row["outer_fold"]: row["trials"] for row in rows}
        if list(history[arm]) != [fold.outer.name for fold in source.data.folds] or list(history[arm]) != list(historical_meta):
            raise ValueError("Invalid Iteration 3 archive coverage.")
        n_folds = len(source.data.folds)
        new = sum(row["architecture"] == "M04" for row in candidates)
        config = {
            **cfg, "phase": PHASE, "plan": plan, "candidates": candidates, "modality_profiles": profiles,
            "spearman_cutoff": prior["plan"]["spearman_cutoff"],
            "candidate_space_sha256": fingerprint({"candidates": candidates, "plan": plan, "profiles": profiles}),
            "inner_fits_per_arm": new * 5 * n_folds,
            "archived_inner_fits_reused_per_arm": (len(candidates) - new) * 5 * n_folds,
            "early_candidate_inner_fits_reused_per_arm": sum(row["architecture"] == "M01" for row in candidates) * 5 * n_folds,
            "iteration_3_configuration_fingerprint": cached["configuration_fingerprint"],
            "iteration_3_training_metadata_sha256": cached["artifact_sha256"]["training_metadata"],
            "iteration_3_shared_provenance_sha256": historical_hash,
            "phase_code_sha256": {**cfg["phase_code_sha256"], "final_ensemble_optimisation": file_sha256(Path(__file__))},
            "early_reuse": "Reuse the archived grouped inner threshold summaries for M01 and M02. "
                           "All final selected estimators are refitted within their respective outer folds.",
            "ensemble_inputs": "One global RBF SVM score and five modality Empathy scores. E02 appends frozen binary Valence. "
                               "No raw sensor features enter M04. Fusion scaling is fitted to each meta-training partition.",
        }
        arms[arm] = replace(source, directory=source.directory.parent / PHASE, configuration=config)
    return EnsembleRun(fusion, arms, history, historical_meta, arms["E01"].directory / "metadata")


def combine_score_partitions(global_scores: MetaPartition, modality_scores: MetaPartition) -> MetaPartition:
    """Combine the one global and five modality scores only when split row order matches."""
    for role in ("train", "held"):
        indices = getattr(modality_scores, f"{role}_rows")
        if not np.array_equal(indices, getattr(global_scores, f"{role}_rows")):
            raise ValueError(f"Global and modality {role} scores have different row provenance.")
        if getattr(global_scores, f"{role}_scores").shape != (len(indices), 1) or getattr(
            modality_scores, f"{role}_scores",
        ).shape != (len(indices), 5):
            raise ValueError("The final ensemble requires exactly one global and five modality scores.")
    return replace(modality_scores,
                   train_scores=np.column_stack((global_scores.train_scores, modality_scores.train_scores)),
                   held_scores=np.column_stack((global_scores.held_scores, modality_scores.held_scores)))


def _fit_meta(run, arm, candidate, fold, split, meta, target):
    data = run.arms[arm].data
    if (data.valence is not None) != (arm == "E02"):
        raise ValueError(f"Missing or unexpected frozen binary Valence for {arm}.")
    valence = data.valence[fold.outer.name][split.name] if data.valence is not None else None
    train, held = fusion_inputs(meta, None, valence)
    part = FoldData(train, held, target[meta.train_rows], target[meta.held_rows], meta.held_rows, DEFINITION.boundaries)
    scores, warnings = _fit_scores(part, candidate, run.arms[arm].configuration["random_seed"],
                                  training_reference=candidate["model"] == "rbf_svm" or split is fold.outer)
    features = [f"{name}_empathy_score" for name in run.fusion.modality_inputs[candidate["representation"]]]
    if candidate["architecture"] == "M04":
        features.insert(0, GLOBAL_FEATURE)
    if valence is not None:
        features.append(PREDICTED_VALENCE)
    if part.train_x.shape[1] != len(features):
        raise ValueError("The fusion columns do not match the declared score inputs.")
    return part, scores, warnings, features


def _score_sources(run, fold, participants, target, specs, inner_names, cache):
    """Materialise sensor-derived scores once for both arms and all fusion trials."""
    conf = run.arms["E01"].configuration
    matrices, provenance = {}, {}
    for name, profile in specs.items():
        rep = profile["representation"]
        sensors = ({"global": run.arms["E01"].data.features[rep]} if name in conf["plan"]["global_models"]
                   else run.fusion.modality_inputs[rep])
        matrices[name], provenance[name] = crossfit_modalities(
            participants, fold, profile, sensors, target, DEFINITION, conf["random_seed"], conf["spearman_cutoff"],
            selected_splits=inner_names, cache=cache,
        )
    return matrices, provenance


def fit_ensemble_fold(run: EnsembleRun, fold) -> dict:
    """Use inner grouped validation for the only selection decision in each arm."""
    started = perf_counter()
    conf = run.arms["E01"].configuration
    frame = run.arms["E01"].data.frame
    participants = frame[KEYS[0]].to_numpy()
    target = DEFINITION.encode(frame[TARGET]).cat.codes.to_numpy()
    global_models = conf["plan"]["global_models"]
    profiles = {**conf["modality_profiles"], **global_models}
    name = fold.outer.name
    inner_names = tuple(split.name for split in fold.inner)
    cache = {}
    inner, inner_provenance = _score_sources(run, fold, participants, target, profiles, inner_names, cache)
    historical = run.historical_meta[name]
    for profile, old in historical["inner_profiles"].items():
        if inner_provenance[profile] != old:
            raise ValueError(f"Recomputed modality scores differ from the frozen Iteration 3 archive in {name}/{profile}.")
    combined = {profile: {split: combine_score_partitions(inner[spec["representation"]][split], inner[profile][split])
                          for split in inner_names} for profile, spec in conf["modality_profiles"].items()}
    selections = {}
    for arm in run.arms:
        trials = []
        for candidate in conf["candidates"]:
            if candidate["architecture"] == "M04":
                fits = [_fit_meta(run, arm, candidate, fold, split, combined[candidate["profile"]][split.name], target)
                        for split in fold.inner]
                trial = _choose_stacked_threshold(fits, candidate, conf)
                trial["score_source"] = "Iteration 4 grouped inner fits"
            else:
                old_id = candidate["archived_candidate_id"]
                old = run.historical_trials[arm][name][old_id - 1]
                if old["candidate_id"] != old_id:
                    raise ValueError("Archived fallback score refers to the wrong candidate.")
                trial = {**old, "candidate_id": candidate["candidate_id"]}
            trials.append(trial)
        winner = select_pipeline(trials)
        selections[arm] = (conf["candidates"][winner["candidate_id"] - 1], winner, trials)
    needed = set()
    for candidate, _, _ in selections.values():
        if candidate["architecture"] != "M01":
            needed.add(candidate["profile"])
        if candidate["architecture"] == "M04":
            needed.add(candidate["representation"])
    outer, outer_provenance = _score_sources(run, fold, participants, target,
                                             {item: profiles[item] for item in profiles if item in needed}, (name,), cache)
    for profile in needed.intersection(historical["outer_profiles"]):
        if outer_provenance[profile] != historical["outer_profiles"][profile]:
            raise ValueError(f"Outer modality score provenance changed in {name}/{profile}.")
    results, combined_hashes = {}, {}
    for arm, (candidate, best, trials) in selections.items():
        score_hash = None
        if candidate["architecture"] == "M01":
            source = run.fusion.sources[arm]
            base = _prepare_fold(source, fold, fold.outer, candidate["representation"])
            part, positions = _selected_partition(base, candidate, arm == "E02")
            scores, warnings = _fit_scores(part, candidate, conf["random_seed"], training_reference=True)
            features = [conf["sensor_columns"][candidate["representation"]][i] for i in positions]
            if arm == "E02":
                features.append(PREDICTED_VALENCE)
        else:
            profile = candidate["profile"]
            meta = outer[profile][name]
            score_hash = outer_provenance[profile]["score_sha256"][name]
            if candidate["architecture"] == "M04":
                rep = candidate["representation"]
                meta = combine_score_partitions(outer[rep][name], meta)
                score_hash = fingerprint({"global": outer_provenance[rep]["score_sha256"][name], "modalities": score_hash})
                combined_hashes[candidate["meta_profile"]] = score_hash
            part, scores, warnings, features = _fit_meta(run, arm, candidate, fold, fold.outer, meta, target)
        results[arm] = _finish_fold(run, arm, fold, candidate, best, trials, part, scores, warnings, features, score_hash)
    trace = {"outer_fold": name, **source_manifest(fold), "inner_profiles": inner_provenance,
             "outer_profiles": outer_provenance, "outer_combined_scores_sha256": combined_hashes,
             "duration_seconds": perf_counter() - started}
    for result in results.values():
        result["metadata"].update({"duration_seconds": trace["duration_seconds"],
                                   "shared_modality_provenance_sha256": fingerprint(trace)})
    return {"arms": results, "stacking": trace}


def _init_worker(run):
    global _run
    _run = run


def _fit_worker(fold):
    with threadpool_limits(limits=1):
        return fit_ensemble_fold(_run, fold)


def run_ensemble(run: EnsembleRun, workers: int = 1, *, verbose=False) -> dict:
    """Resume matched fold checkpoints and fingerprint both final result bundles."""
    if workers < 1:
        raise ValueError("Choose at least one worker.")
    run.shared_output.mkdir(parents=True, exist_ok=True)
    trace_path = run.shared_output / "stacking_provenance.json"
    partial = run.shared_output / "fold_checkpoints"
    files = {arm: artifact_paths(item.directory, STEM) for arm, item in run.arms.items()}
    with (run.shared_output / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        cached = {arm: _cached_configuration(files[arm], item.configuration) for arm, item in run.arms.items()}
        if trace_path.is_file():
            expected = file_sha256(trace_path)
            if all(result is not None and result.get("shared_modality_provenance_sha256") == expected
                   for result in cached.values()):
                return cached
        signatures = {arm: fingerprint(item.configuration) for arm, item in run.arms.items()}
        for arm, item in run.arms.items():
            config = {**item.configuration, "configuration_fingerprint": signatures[arm]}
            path = files[arm]["configuration"]
            if path.is_file() and read_json(path) != config:
                raise ValueError("The final phase already has a different configuration. Preserve those results first.")
            write_json(path, config)
        folds = run.arms["E01"].data.folds
        ready, pending = {}, []
        for fold in folds:
            name = fold.outer.name
            path = partial / f"{name}.json"
            if path.is_file():
                record = read_json(path)
                if record["signatures"] != signatures or record["stacking"]["outer_fold"] != name:
                    raise ValueError(f"Invalid final checkpoint for {name}.")
                ready[name] = record
            else:
                pending.append(fold)

        def save(record):
            name = record["stacking"]["outer_fold"]
            record["signatures"] = signatures
            write_json(partial / f"{name}.json", record)
            ready[name] = record
            if verbose and (len(ready) % 8 == 0 or len(ready) == len(folds)):
                print(f"Matched final folds complete: {len(ready)}/{len(folds)}", flush=True)

        if pending and workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(run,)) as pool:
                for future in as_completed([pool.submit(_fit_worker, fold) for fold in pending]):
                    save(future.result())
        elif pending:
            _init_worker(run)
            for fold in pending:
                save(_fit_worker(fold))
        write_json(trace_path, {"folds": [ready[fold.outer.name]["stacking"] for fold in folds]})
        trace_sha256 = file_sha256(trace_path)
        results = {}
        for arm, item in run.arms.items():
            records = {name: record["arms"][arm] for name, record in ready.items()}
            result = _record_result(item, files[arm], signatures[arm], records)
            result["shared_modality_provenance_sha256"] = trace_sha256
            write_json(files[arm]["metrics"], result)
            results[arm] = result
        for name in ready:
            (partial / f"{name}.json").unlink()
        partial.rmdir()
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = run_ensemble(prepare_ensemble_run(Path.cwd()), workers=args.workers, verbose=True)
    for arm, row in result.items():
        print(f"{arm}: balanced accuracy {row['metrics']['balanced_accuracy']:.2%} on {row['observations']} scenes")


if __name__ == "__main__":
    main()
