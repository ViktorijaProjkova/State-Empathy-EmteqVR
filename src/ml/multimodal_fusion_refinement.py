"""Evaluate the prespecified Stage 3 refinements under the saved nested LOPO design."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET, file_sha256
from .features import MODALITY_LABELS, load_feature_manifest
from .fusion_workflow import verify_evaluation
from .io import artifact_paths, fingerprint, read_json, write_json
from .joint_optimisation import DEFINITION, _fit_scores, _prepare_fold, _selected_partition, prepare_joint_run
from .multimodal_fusion_optimisation import (
    CONFIG, STEM, FusionRun, _finish_fold, _fit_stacked, candidate_panel, fusion_inputs,
)
from .multimodal_stacking import empirical_score, source_manifest
from .refinement_scores import ScoreBank
from .refinement_selection import choose_candidate, choose_cut, threshold_grid
from .repository_layout import EXPERIMENT_OUTPUT, MAIN_OUTPUT
from .threshold_optimisation import BASE_THRESHOLDS
from .training import FoldData
from .valence_integration import PREDICTED_VALENCE

OUTPUT = EXPERIMENT_OUTPUT / "10_multimodal_fusion_refinement"
ARMS = ("E01", "E02")


@dataclass(frozen=True)
class RefinementRun:
    fusion: FusionRun
    plan: dict
    panels: dict
    candidates: dict
    archive: dict


def design_panel(base, plan):
    candidates = {}
    for representation in ("percentile", "standardised", "sigmoid"):
        for choice in base:
            if representation != "percentile" and choice["architecture"] == "M01":
                continue
            key = f'{choice["candidate_id"]:02d}.{representation}'
            candidates[key] = {**choice, "score_representation": representation}
    for formulation in ("additive", "interaction"):
        for producer in plan["late_producers"]:
            model = base[producer - 1]
            if model["architecture"] != "M01":
                raise ValueError("Late correction requires an existing early sensor configuration.")
            for c in plan["late_correction_C"]:
                key = f"late.{producer:02d}.{c:g}.{formulation}"
                candidates[key] = {"architecture": "Late", "model": "logistic", "parameters": {"C": c},
                                   "representation": model["representation"], "producer": producer,
                                   "formulation": formulation, "balancing": "none",
                                   "score_representation": "standardised"}
    reference = tuple(key for key in candidates if key.endswith(".percentile"))
    early = tuple(key for key in reference if candidates[key]["architecture"] == "M01")
    additive = tuple(key for key in candidates if key.endswith(".additive"))
    interaction = tuple(key for key in candidates if key.endswith(".interaction"))
    alternative = tuple(f"{cid:02d}.{rep}" for rep in ("standardised", "sigmoid")
                        for cid in plan["combined_alternative_candidate_ids"])
    panels = {
        "Replay": (reference, "best", "pooled"),
        "R01 penalty 0.25": (reference, "best", plan["stability_penalties"][0]),
        "R01 penalty 0.50": (reference, "best", plan["stability_penalties"][1]),
        "R01 simplicity": (reference, "best", "simple"),
        "R02 standardised": (early + tuple(key for key in candidates if key.endswith(".standardised")), "best", "pooled"),
        "R02 sigmoid": (early + tuple(key for key in candidates if key.endswith(".sigmoid")), "best", "pooled"),
        "R03 additive": (additive, "best", "pooled"),
        "R03 interaction": (interaction, "best", "pooled"),
        "R04 near-optimal": (reference, "near", "pooled"),
        "R04 regularised": (reference, "regularised", "pooled"),
        "Combined": (reference + alternative + additive, "near", plan["stability_penalties"][0]),
    }
    expected = [42, 42, 42, 42, 42, 42, 4, 4, 42, 42, 58]
    if [len(set(keys)) for keys, _, _ in panels.values()] != expected or any(
        key not in candidates for keys, _, _ in panels.values() for key in keys
    ):
        raise ValueError("The prespecified matched refinement budget changed.")
    return candidates, panels


def prepare_refinement(root, output):
    plan = yaml.safe_load((root / "configs/multimodal_fusion_refinement.yaml").read_text())
    original = yaml.safe_load((root / CONFIG).read_text())
    if (plan["target"], plan["random_seed"]) != (original["target"], original["random_seed"]):
        raise ValueError("Refinement must preserve the target and seed.")
    sources = {arm: prepare_joint_run(root, arm) for arm in ARMS}
    base = candidate_panel(original, sources["E01"].configuration["candidates"])
    manifest = load_feature_manifest(root / "valence_model/feature_manifest.json")
    inputs = {}
    for rep, matrix in sources["E01"].data.features.items():
        columns = list(manifest.columns(rep))
        inputs[rep] = {name: matrix[:, [columns.index(c) for c in manifest.groups(rep)[name]]]
                       for name in MODALITY_LABELS}
    if set(inputs) != {"FS01", "FS02"} or any(len(groups) != 5 for groups in inputs.values()):
        raise ValueError("Only the five established sensor modalities in FS01 and FS02 are eligible.")
    evaluation = root / MAIN_OUTPUT / "evaluation"
    arms = {}
    for arm, source in sources.items():
        config = read_json(artifact_paths(evaluation / arm, STEM)["configuration"])
        if config.pop("configuration_fingerprint") != fingerprint(config):
            raise ValueError("The reference configuration checksum does not match.")
        live = source.configuration
        current = live["data_provenance"]
        saved = config["data_provenance"]
        versions = set(current["software_versions"]) - {"xgboost", "catboost"}
        if (config["candidates"] != base or config["plan"] != original
            or any(live[key] != config[key] for key in ("sensor_columns", "threshold_search") if key in live)
            or live["plan"]["threshold_search"] != config["threshold_search"]
            or {k: v for k, v in current.items() if k != "software_versions"}
               != {k: v for k, v in saved.items() if k != "software_versions"}
            or any(current["software_versions"][k] != saved["software_versions"][k] for k in versions)
            or any(file_sha256(Path(__file__).with_name(module + ".py")) != digest
                   for module, digest in config["phase_code_sha256"].items())):
            raise ValueError(f"Live inputs or relevant software differ from the verified {arm} archive.")
        arms[arm] = replace(source, directory=evaluation / arm, configuration=config)
    fusion = FusionRun(sources, arms, {}, inputs, evaluation / "E01/metadata")
    reference = verify_evaluation(fusion, output / "reference", figures=False)
    candidates, panels = design_panel(base, plan)
    archive = {arm: {record["outer_fold"]: record for record in records}
               for arm, records in reference.fit_records.items()}
    return RefinementRun(fusion, plan, panels, candidates, archive), reference


def _complexity(candidate, profiles):
    architecture = candidate["architecture"]
    components = {"M01": 1, "M02": 6, "M03": 6, "Late": 2}[architecture]
    nonlinear = int(candidate["model"] == "rbf_svm")
    if "profile" in candidate:
        nonlinear += 5 * int(profiles[candidate["profile"]]["model"] != "logistic")
    return [components, nonlinear, int(architecture == "M03"), candidate["parameters"]["C"],
            int(candidate["representation"] == "FS02")]


def _fit_candidate(run, candidate, bank, arm, split, caches):
    early, sensors = caches
    fusion, fold = run.fusion, bank.fold
    setup = fusion.arms[arm].configuration
    profile = setup["plan"]["modality_profiles"]
    rep = candidate["representation"]
    architecture = candidate["architecture"]
    outer = split == fold.outer
    if architecture == "M01":
        key = (arm, split.name, rep)
        if key not in early:
            early[key] = _prepare_fold(fusion.sources[arm], fold, split, rep)
        part, columns = _selected_partition(early[key], candidate, arm == "E02")
        scores, messages = _fit_scores(part, candidate, bank.seed, training_reference=outer or candidate["model"] == "rbf_svm")
        features = [setup["sensor_columns"][rep][i] for i in columns]
        if arm == "E02":
            features.append(PREDICTED_VALENCE)
        return part, scores, messages, features, None
    if architecture in {"M02", "M03"}:
        name = candidate["profile"]
        meta = bank.meta(profile[name], fusion.modality_inputs[rep], split, candidate["score_representation"], name)
        return (*_fit_stacked(fusion, arm, candidate, fold, split, meta, bank.target, sensors), meta)
    base = setup["candidates"][candidate["producer"] - 1]
    preparation = {"correlation": "correlation", "all": "all"}[base["feature_preparation"]["method"]]
    spec = {**base, "preparation": preparation}
    meta = bank.meta(spec, {"global": fusion.arms["E01"].data.features[rep]}, split, "standardised", f"global-{candidate['producer']}")
    values = fusion.arms[arm].data.valence
    bit = values[fold.outer.name][split.name] if values is not None else None
    train, held = fusion_inputs(meta, None, bit)
    features = ["global_empathy_score"]
    if bit is not None:
        features.append(PREDICTED_VALENCE)
        if candidate["formulation"] == "interaction":
            train, held = (np.column_stack((x, x[:, 0] * x[:, 1])) for x in (train, held))
            features.append("global_empathy_score_x_valence")
    part = FoldData(train, held, bank.target[meta.train_rows], bank.target[meta.held_rows], meta.held_rows, DEFINITION.boundaries)
    scores, messages = _fit_scores(part, candidate, bank.seed, training_reference=outer)
    return part, scores, messages, features, meta


def _fit_key(key, arm):
    # The secondary E02 interaction has the same E01 comparator and search
    # opportunities as the additive correction. Share its identical E01 fits.
    return key.replace(".interaction", ".additive") if arm == "E01" else key


def fit_refinement_fold(run, fold):
    """Rank frozen panels on grouped inner scores and refit each distinct winner."""
    frame = run.fusion.arms["E01"].data.frame
    config = run.fusion.arms["E01"].configuration
    seed = run.plan["random_seed"]
    bank = ScoreBank(frame[KEYS[0]].to_numpy(), DEFINITION.encode(frame[TARGET]).cat.codes.to_numpy(),
                     fold, seed, config["plan"]["spearman_cutoff"], run.plan["sigmoid_C"])
    caches = ({}, {})
    results, trials_saved = {}, {}
    for arm in ARMS:
        grids, outer, selections = {}, {}, {}
        for key, candidate in run.candidates.items():
            fitted_key = _fit_key(key, arm)
            if fitted_key not in grids:
                values = [_fit_candidate(run, run.candidates[fitted_key], bank, arm, split, caches) for split in fold.inner]
                svm = candidate["model"] == "rbf_svm"
                cuts = config["threshold_search"]["svm_percentile_offset" if svm else "probability"]
                grids[fitted_key] = threshold_grid([item[1] for item in values], cuts, svm)
            grids[key] = grids[fitted_key]
        archived = run.archive[arm][fold.outer.name]
        for item in archived["trials"]:
            key = f'{item["candidate_id"]:02d}.percentile'
            np.testing.assert_allclose([record["ba"] for record in grids[key]],
                                       [entry["pooled_inner_balanced_accuracy"] for entry in item["threshold_scores"]],
                                       rtol=0, atol=1e-12, err_msg=f"{arm} {fold.outer.name} {key}")
        for phase, (keys, cut_rule, select_rule) in run.panels.items():
            choices = []
            for order, key in enumerate(keys):
                candidate = run.candidates[key]
                svm = candidate["model"] == "rbf_svm"
                selected = choose_cut(grids[key], svm, cut_rule, run.plan)
                choices.append({**selected, "key": key, "order": order, "native": selected["cut"] == BASE_THRESHOLDS[svm],
                                "complexity": _complexity(candidate, config["plan"]["modality_profiles"])})
            selections[phase] = choose_candidate(choices, select_rule, run.plan)
        trials_saved[arm] = grids
        results[arm] = {}
        for phase, choice in selections.items():
            key = _fit_key(choice["key"], arm)
            candidate = run.candidates[key]
            svm = candidate["model"] == "rbf_svm"
            if key not in outer:
                outer[key] = _fit_candidate(run, candidate, bank, arm, fold.outer, caches)
            part, scores, messages, features, meta = outer[key]
            scores_hash = None if meta is None else fingerprint({"train": meta.train_scores.tolist(), "held": meta.held_scores.tolist()})
            picked = {"threshold_candidate": choice["cut"], "inner_balanced_accuracy": choice["ba"],
                      "native_threshold": choice["native"]}
            result = _finish_fold(run.fusion, arm, fold, candidate, picked, [], part, scores, messages, features, scores_hash)
            record = result["metadata"]
            record.update(candidate_key=key, inner_block_ba=choice["block_ba"], inner_block_sd=choice["block_sd"],
                          native_rank=float(empirical_score(scores.train, np.array([0.0 if svm else 0.5]))[0]),
                          threshold_rank=float(empirical_score(scores.train, np.array([record["outer_applied_threshold"]]))[0]))
            if candidate["score_representation"] == "sigmoid":
                result["modality_probabilities"] = {modality: column.tolist() for modality, column in
                                                    zip(fusion_modalities(run, candidate), meta.held_scores.T, strict=True)}
            if phase == "Replay":
                assert candidate["candidate_id"] == archived["selected_pipeline"]["candidate_id"]
                assert choice["cut"] == archived["threshold_candidate"]
            results[arm][phase] = result
    return {"fold": fold.outer.name, "arms": results, "inner_grids": trials_saved,
            "score_sources": source_manifest(fold), "calibration_sources": bank.calibration_audit,
            "sensor_fit_warnings": sorted(bank.warnings)}


def fusion_modalities(run, candidate):
    return run.fusion.modality_inputs[candidate["representation"]]


def _init_worker(run):
    global _worker_run
    _worker_run = run


def _work(fold):
    with threadpool_limits(limits=1):
        return fit_refinement_fold(_worker_run, fold)


def run_refinement(run, output, workers=1):
    """Resume matched folds only if the exact fit protocol and inputs match."""
    directory = output / "folds"
    directory.mkdir(parents=True, exist_ok=True)
    configuration = {"plan": run.plan, "panels": run.panels, "candidates": run.candidates,
                     "inputs": {arm: {k: item.configuration[k] for k in ("data_provenance", "repository_base_commit")}
                                for arm, item in run.fusion.sources.items()},
                     "reference": {arm: fingerprint(item.configuration)
                                   for arm, item in run.fusion.arms.items()},
                     "code": {name: file_sha256(Path(__file__).with_name(name + ".py")) for name in
                              ("refinement_scores", "refinement_selection", "multimodal_fusion_refinement")}}
    signature = fingerprint(configuration)
    with (directory / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        config_path = output / "configuration.json"
        if config_path.is_file() and read_json(config_path)["signature"] != signature:
            raise ValueError("The refinement checkpoints belong to a different input or protocol fingerprint.")
        if not config_path.is_file():
            write_json(config_path, {"signature": signature, **configuration})
        completed, pending = {}, []
        for fold in run.fusion.arms["E01"].data.folds:
            path = directory / f"{fold.outer.name}.json"
            if path.is_file():
                result = read_json(path)
                if result["signature"] != signature or result["content_sha256"] != fingerprint(result["fold_result"]):
                    raise ValueError(f"Invalid fold checkpoint {fold.outer.name}.")
                completed[fold.outer.name] = result["fold_result"]
            else:
                pending.append(fold)

        def save(record):
            name = record["fold"]
            write_json(directory / f"{name}.json", {"signature": signature, "content_sha256": fingerprint(record),
                                                   "fold_result": record})
            completed[name] = record
            if len(completed) % 8 == 0 or len(completed) == 1:
                print(f"Completed {len(completed)}/96 matched folds", flush=True)

        if pending and workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(run,)) as pool:
                for future in as_completed([pool.submit(_work, fold) for fold in pending]):
                    save(future.result())
        elif pending:
            _init_worker(run)
            for fold in pending:
                save(_work(fold))
    return [completed[fold.outer.name] for fold in run.fusion.arms["E01"].data.folds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = Path.cwd()
    output = root / OUTPUT
    run, _ = prepare_refinement(root, output)
    run_refinement(run, output, args.workers)


if __name__ == "__main__":
    main()
