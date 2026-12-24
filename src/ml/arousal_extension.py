"""Fit only the two Arousal-assisted arms using the archived R02 protocol."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from .data import AROUSAL, KEYS, TARGET, by_scene_key, file_sha256, questionnaire_path
from .final_r02_evaluation import FINAL_CONFIG, FINAL_OUTPUT, prepare_final_run
from .final_r02_workflow import verify_files
from .io import fingerprint, read_json, write_csv, write_json
from .joint_optimisation import DEFINITION, _fit_scores, _prepare_fold, _selected_partition
from .multimodal_fusion_optimisation import _finish_fold, fusion_inputs
from .multimodal_stacking import sensor_indices, source_manifest
from .refinement_scores import ScoreBank
from .refinement_selection import choose_candidate, choose_cut, threshold_grid
from .target_integrity import reconstruct_scores
from .threshold_optimisation import BASE_THRESHOLDS
from .training import FoldData, verify_predictions
from .valence_integration import PREDICTED_VALENCE

CONFIG = Path("configs/arousal_extension.yaml")
OUTPUT = Path("outputs/08_ml_arousal_extension")
BASE_ARMS = {"E03": "E01", "E04": "E02"}
FROZEN_ARMS = ("E01", "E02")


def protected_files(root):
    """Capture the existing study inputs, release, and historical outputs."""
    output = root / OUTPUT
    files = {
        path for directory in ("data", "valence_model", "outputs")
        for path in (root / directory).rglob("*")
        if path.is_file() and not path.is_relative_to(output)
        and "__pycache__" not in path.parts and not path.name.endswith(".lock")
        and path.name != ".DS_Store" and not getattr(path.stat(), "st_flags", 0) & 0x40000000
        and (directory != "data" or path.parent == root / "data" or path == questionnaire_path(root / "data"))
    }
    files.update((root / "notebooks").glob("0[1-7]_*.ipynb"))
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in sorted(files)}


def frozen_reference(root, frame, folds):
    """Use the release predictions after checking their receipts and exact cohort."""
    directory = root / FINAL_OUTPUT
    manifest = read_json(directory / "freeze_manifest.json")
    receipt = read_json(directory / "validation/reproduction.json")
    if (fingerprint(manifest["release_files"]) != manifest["release_sha256"]
        or manifest["dataset_sha256"] != file_sha256(root / "data/state_empathy_dataset.csv")
        or not receipt["equal_archived_prediction_files"]
        or not receipt["exact_candidate_cut_and_inner_grids"]
        or (receipt["folds"], receipt["rows_per_arm"]) != (len(folds), len(frame))):
        raise ValueError("The frozen R02 release or reproduction receipt differs from the study protocol.")
    verify_files(root, manifest["release_files"])
    predictions = {}
    encoded = DEFINITION.encode(by_scene_key(frame)[TARGET]).cat.codes
    for arm in FROZEN_ARMS:
        path = directory / "predictions" / f"{arm}.csv"
        if file_sha256(path) != receipt["prediction_sha256"][arm]:
            raise ValueError(f"Frozen R02 predictions changed for {arm}.")
        pred = pd.read_csv(path, float_precision="round_trip")
        verify_predictions(frame, pred, folds)
        ordered = by_scene_key(pred)
        np.testing.assert_array_equal(ordered["encoded_target"], encoded)
        if not ordered["target_boundary_1"].eq(2.0).all() or not ordered["roc_score"].between(0, 1).all():
            raise ValueError(f"Frozen R02 target or score range differs for {arm}.")
        predictions[arm] = ordered
    return predictions, manifest


def prepare_extension(root, output):
    plan = yaml.safe_load((root / CONFIG).read_text())
    final, run, _, source_signature = prepare_final_run(root, output / "validation")
    if (plan["base_protocol"] != final["version"] or plan["base_configuration"] != FINAL_CONFIG.as_posix()
        or list(BASE_ARMS) != plan["new_arms"] or list(FROZEN_ARMS) != plan["frozen_arms"]
        or (plan["arousal_column"], plan["arousal_scale"], plan["arousal_stage"])
        != (AROUSAL, list(range(5)), "final_empathy_fusion")
        or plan["validation"] != final["evaluation"]
        or any(plan[key] != final[key] for key in ("dataset", "target", "primary_metric",
                                                   "candidate_budget_per_arm"))
        or any(plan[key] != run.plan[key] for key in ("bootstrap_draws", "random_seed"))
        or plan["arm_inputs"] != {
            "E01": ["sensors"], "E02": ["sensors", PREDICTED_VALENCE],
            "E03": ["sensors", AROUSAL], "E04": ["sensors", PREDICTED_VALENCE, AROUSAL],
        } or plan["dummy_balanced_accuracy"] != .5):
        raise ValueError("The Arousal extension must use the frozen R02 protocol and prespecified inputs.")

    data = run.fusion.arms["E01"].data
    frame = data.frame
    reconstruct_scores(frame, root / "data")
    arousal = frame[AROUSAL]
    if not arousal.isin(plan["arousal_scale"]).all():
        raise ValueError("Arousal must be complete and on the original integer 0–4 scale.")
    valence = run.fusion.arms["E02"].data.valence
    if any(set(valence[fold.outer.name]) != {part.name for part in (fold.outer, *fold.inner)}
           for fold in data.folds):
        raise ValueError("Frozen Valence coverage does not match the nested R02 splits.")
    frozen, release = frozen_reference(root, frame, data.folds)
    if release["version"] != final["version"] or release["r02_archive_fingerprint"] != source_signature:
        raise ValueError("The R02 release and the fitting archive use different protocols.")
    questionnaire = questionnaire_path(root / "data")
    audit = {
        "observations": len(frame), "participants": int(frame[KEYS[0]].nunique()),
        "class_counts": DEFINITION.encode(frame[TARGET]).value_counts(sort=False).to_dict(),
        "target_boundary": DEFINITION.boundaries[0], "arousal_questionnaire_matches": len(frame),
        "arousal_exclusions": 0, "arousal_scale": plan["arousal_scale"],
        "arousal_distribution": {str(i): int(arousal.eq(i).sum()) for i in plan["arousal_scale"]},
        "outer_folds": len(data.folds), "inner_folds_per_outer": len(data.folds[0].inner),
        "valence_prediction_tables_verified": run.fusion.sources["E02"].configuration["data_provenance"][
            "valence_verified_prediction_tables"],
    }
    setup = run.fusion.sources["E02"].configuration
    provenance = {
        "plan": plan, "candidate_panel": run.candidates, "candidate_order": list(next(iter(run.panels.values()))[0]),
        "threshold_search": run.fusion.arms["E01"].configuration["threshold_search"],
        "r02_archive_fingerprint": source_signature, "r02_release_sha256": release["release_sha256"],
        "questionnaire_sha256": file_sha256(questionnaire),
        "input_provenance": setup["data_provenance"], "repository_commit": setup["repository_base_commit"],
        "fitting_code_sha256": file_sha256(Path(__file__)),
    }
    return run, frozen, audit, provenance


def _fit_candidate(run, base_arm, candidate, bank, split, early_cache, sensor_cache):
    """Use the frozen sensor paths and add Arousal to the final partition only."""
    fusion, fold = run.fusion, bank.fold
    source = fusion.arms[base_arm]
    setup = source.configuration
    rep, architecture = candidate["representation"], candidate["architecture"]
    train, held = bank.row_ids(split.train), bank.row_ids(split.held_out)
    arousal = source.data.frame[AROUSAL].to_numpy()
    meta = None
    if architecture == "M01":
        key = (base_arm, split.name, rep)
        if key not in early_cache:
            early_cache[key] = _prepare_fold(fusion.sources[base_arm], fold, split, rep)
        part, columns = _selected_partition(early_cache[key], candidate, base_arm == "E02")
        features = [setup["sensor_columns"][rep][i] for i in columns]
    else:
        profile = candidate["profile"]
        modalities = fusion.modality_inputs[rep]
        meta = bank.meta(setup["plan"]["modality_profiles"][profile], modalities, split,
                         candidate["score_representation"], profile)
        sensors, features = None, []
        if architecture == "M03":
            preparation = candidate["preparation"]
            key = (split.name, rep, preparation)
            if key not in sensor_cache:
                matrix = source.data.features[rep]
                cols = sensor_indices(matrix[train], preparation, setup["plan"]["spearman_cutoff"])
                sensor_cache[key] = (matrix[train][:, cols], matrix[held][:, cols]), cols
            sensors, cols = sensor_cache[key]
            features = [setup["sensor_columns"][rep][i] for i in cols]
        values = source.data.valence
        valence = values[fold.outer.name][split.name] if values is not None else None
        train_x, held_x = fusion_inputs(meta, sensors, valence)
        part = FoldData(train_x, held_x, bank.target[train], bank.target[held], held, DEFINITION.boundaries)
        features.extend(f"{modality}_empathy_score" for modality in modalities)
    if base_arm == "E02":
        features.append(PREDICTED_VALENCE)
    features.append(AROUSAL)
    part = replace(part, train_x=np.column_stack((part.train_x, arousal[train])),
                   held_x=np.column_stack((part.held_x, arousal[held])))
    if len(features) != part.train_x.shape[1] or len(features) != len(set(features)):
        raise ValueError("Each final model input must be present exactly once.")
    np.testing.assert_array_equal(part.held_rows, held)
    scores, messages = _fit_scores(part, candidate, bank.seed,
                                   training_reference=split == fold.outer or candidate["model"] == "rbf_svm")
    return part, scores, messages, features, meta


def fit_outer_fold(run, fold):
    """Select 42 candidates per new arm on the five saved inner folds, then refit each winner."""
    source = run.fusion.arms["E01"]
    plan = run.plan
    panel, cut_rule, candidate_rule = next(iter(run.panels.values()))
    bank = ScoreBank(source.data.frame[KEYS[0]].to_numpy(),
                     DEFINITION.encode(source.data.frame[TARGET]).cat.codes.to_numpy(),
                     fold, plan["random_seed"], source.configuration["plan"]["spearman_cutoff"], plan["sigmoid_C"])
    early_cache, sensor_cache, arms = {}, {}, {}
    for arm, base_arm in BASE_ARMS.items():
        grids, trials, inner_warnings = {}, [], set()
        for order, key in enumerate(panel):
            candidate = run.candidates[key]
            svm = candidate["model"] == "rbf_svm"
            fits = [_fit_candidate(run, base_arm, candidate, bank, split, early_cache, sensor_cache)
                    for split in fold.inner]
            inner_warnings.update(message for fit in fits for message in fit[2])
            cuts = source.configuration["threshold_search"]["svm_percentile_offset" if svm else "probability"]
            grids[key] = threshold_grid([fit[1] for fit in fits], cuts, svm)
            choice = choose_cut(grids[key], svm, cut_rule, plan)
            trials.append({**choice, "key": key, "order": order, "native": choice["cut"] == BASE_THRESHOLDS[svm]})
        choice = choose_candidate(trials, candidate_rule, plan)
        key = choice["key"]
        candidate = run.candidates[key]
        part, scores, messages, features, meta = _fit_candidate(
            run, base_arm, candidate, bank, fold.outer, early_cache, sensor_cache)
        score_hash = None if meta is None else fingerprint(
            {"train": meta.train_scores.tolist(), "held": meta.held_scores.tolist()})
        picked = {"threshold_candidate": choice["cut"], "inner_balanced_accuracy": choice["ba"],
                  "native_threshold": choice["native"]}
        result = _finish_fold(run.fusion, base_arm, fold, candidate, picked, trials,
                              part, scores, messages, features, score_hash)
        result["metadata"].update(arm=arm, candidate_key=key, inner_fit_warnings=sorted(inner_warnings))
        arms[arm] = {**result, "inner_grid": grids}
    return {"fold": fold.outer.name, "arms": arms, "producer_warnings": sorted(bank.warnings),
            "sensor_producer_sources": source_manifest(fold)}


def _initialize(run):
    global _run
    _run = run


def _worker(fold):
    with threadpool_limits(limits=1):
        return fit_outer_fold(_run, fold)


def collect_folds(output, run, provenance, *, workers=1, fit_pending=False):
    """Load verified checkpoints, optionally computing missing participant folds."""
    if workers < 1:
        raise ValueError("Set a positive number of workers.")
    directory = output / "folds"
    directory.mkdir(parents=True, exist_ok=True)
    folds = run.fusion.arms["E01"].data.folds
    signature = fingerprint({key: value for key, value in provenance.items() if key != "repository_commit"})
    complete, pending = {}, []
    with (directory / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        for fold in folds:
            name = fold.outer.name
            path = directory / f"{name}.json"
            if not path.is_file():
                pending.append(fold)
                continue
            receipt = read_json(path)
            result = receipt["payload"]
            if (receipt["signature"] != signature or receipt["content_sha256"] != fingerprint(result)
                or result["fold"] != name):
                raise ValueError(f"Arousal checkpoint failed verification at {path}.")
            complete[name] = result

        def save(result):
            name = result["fold"]
            write_json(directory / f"{name}.json", {
                "signature": signature, "content_sha256": fingerprint(result), "payload": result,
            })
            complete[name] = result
            if len(complete) == 1 or len(complete) % 12 == 0:
                print(f"Finished {len(complete)}/{len(folds)} matched participant folds", flush=True)

        if pending and not fit_pending:
            raise ValueError("Missing verified folds. Run python -B -m src.ml.arousal_extension --workers 6.")
        if pending and workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_initialize, initargs=(run,)) as pool:
                for future in as_completed([pool.submit(_worker, fold) for fold in pending]):
                    save(future.result())
        elif pending:
            _initialize(run)
            for fold in pending:
                save(_worker(fold))
    return [complete[fold.outer.name] for fold in folds]


def export_new_arms(output, run, records):
    """Export the verified held-out predictions, split definitions and per-fold decisions."""
    data = run.fusion.arms["E01"].data
    write_json(output / "validation/splits.json", {"folds": [asdict(fold) for fold in data.folds]})
    encoded = DEFINITION.encode(by_scene_key(data.frame)[TARGET]).cat.codes
    predictions, selections = {}, []
    for arm in BASE_ARMS:
        fits = [fold["arms"][arm] for fold in records]
        pred = pd.DataFrame([row for fit in fits for row in fit["predictions"]])
        verify_predictions(data.frame, pred, data.folds)
        ordered = by_scene_key(pred)
        np.testing.assert_array_equal(ordered["encoded_target"], encoded)
        if not ordered["roc_score"].between(0, 1).all():
            raise ValueError(f"{arm} has scores outside the training-relative percentile range.")
        predictions[arm] = ordered
        write_csv(output / "predictions" / f"{arm}.csv", ordered.reset_index())
        for fit in fits:
            metadata = fit["metadata"]
            pipeline = metadata["selected_pipeline"]
            selections.append({
                **{k: metadata[k] for k in ("arm", "outer_fold", "candidate_key", "selected_inner_balanced_accuracy",
                                             "threshold_candidate", "threshold_kind", "outer_applied_threshold")},
                **{k: pipeline[k] for k in ("architecture", "representation", "model", "balancing")},
                "parameters": yaml.safe_dump(pipeline["parameters"], default_flow_style=True).strip(),
                "direct_sensor_preparation": pipeline.get("feature_preparation", {}).get("method", pipeline.get("preparation")),
                "modality_profile": pipeline.get("profile"),
                "selected_inputs": ", ".join(metadata["selected_features"]),
                "inner_fit_warnings": len(metadata["inner_fit_warnings"]),
                "outer_fit_warnings": len(metadata["outer_fit_warnings"]),
            })
    write_csv(output / "tables/fold_selections.csv", pd.DataFrame(selections))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = root / OUTPUT
    receipt = output / "validation/protected_files.json"
    if receipt.is_file():
        protected = read_json(receipt)
        verify_files(root, protected)
    else:
        protected = protected_files(root)
        write_json(receipt, protected)
    run, _, audit, provenance = prepare_extension(root, output)
    write_json(output / "configuration.json", provenance)
    write_json(output / "validation/cohort.json", audit)
    print(f"Verified {audit['observations']} scenes and {audit['valence_prediction_tables_verified']} frozen Valence tables.",
          flush=True)
    records = collect_folds(output, run, provenance, workers=args.workers, fit_pending=True)
    export_new_arms(output, run, records)
    verify_files(root, protected)


if __name__ == "__main__":
    main()
