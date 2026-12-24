"""Matched selective Empathy stacking with producer-local modality tuning."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET, by_scene_key, file_sha256, questionnaire_path
from .evaluation import primary_score
from .experiment_runner import _cached_configuration
from .features import MODALITY_LABELS, load_feature_manifest
from .io import artifact_paths, fingerprint, read_json, software_versions, write_json
from .joint_optimisation import DEFINITION, NOTEBOOKS, JointRun, _fit_scores, _record_result, prepare_joint_run
from .models import model_family
from .multimodal_fusion_optimisation import _choose_stacked_threshold, _finish_fold, fusion_inputs
from .multimodal_stacking import MetaPartition, crossfit_plan, empirical_score, positional_rows, sensor_indices, source_manifest
from .preprocessing import training_pipeline
from .target_integrity import EXACT_TARGET, reconstruct_scores
from .threshold_optimisation import SCORE_COLUMNS
from .training import FoldData, _fit_predict
from .valence_aware_optimisation import select_pipeline
from .valence_integration import PREDICTED_VALENCE

PHASE = "selective_multimodal_optimisation"
STEM = "T02-A_selective_multimodal_optimised"
MODALITIES = tuple(MODALITY_LABELS)
SCORE_TYPES = {"classification": ("classification",), "ridge": ("ridge",), "combined": ("classification", "ridge")}


@dataclass(frozen=True)
class SelectiveRun:
    arms: dict[str, JointRun]
    modality_inputs: dict[str, dict[str, np.ndarray]]
    target: np.ndarray
    exact_scores: np.ndarray | None
    metadata: Path


def candidate_panel(plan: dict, include_ridge: bool) -> list[dict]:
    subsets = {"all": MODALITIES, **{
        f"without_{name}": tuple(modality for modality in MODALITIES if modality != name) for name in MODALITIES
    }, **plan["reduced_subsets"]}
    selective = plan["fusion_groups"]["selective"]
    entries = [("classification", name, selective + plan["fusion_groups"]["all_modalities"] if name == "all"
                else selective) for name in subsets]
    if include_ridge:
        entries.extend((mode, "all", selective) for mode in ("ridge", "combined"))
    candidates = [
        {**spec, "candidate_id": index, "score_mode": mode, "subset": name, "modalities": list(subsets[name])}
        for index, (mode, name, spec) in enumerate(
            ((mode, name, spec) for mode, name, options in entries for spec in options), 1
        )
    ]
    expected = plan["candidate_budget_per_arm"] - (0 if include_ridge else 2 * len(selective))
    if len(candidates) != expected or not all(set(row["modalities"]) <= set(MODALITIES) for row in candidates):
        raise ValueError("The declared selective fusion panel is invalid.")
    return candidates


def _verified_exact_target(root, frame):
    """Reconstruct in memory and require agreement with the previous integrity audit."""
    base = root / "outputs/07_baseline_models"
    try:
        evidence = read_json(base / "metadata/target_integrity/target_integrity.json")
        archived = base / "tables/target_integrity/reconstructed_empathy_scores.csv"
        if (file_sha256(questionnaire_path(root / "data")) != evidence["questionnaire_sha256"]
                or file_sha256(archived) != evidence["reconstructed_target_sha256"]):
            raise ValueError("The questionnaire or reconstructed-score archive differs from the target audit.")
        reconstructed = reconstruct_scores(frame, root / "data")
        previous = by_scene_key(pd.read_csv(archived, float_precision="round_trip"))
        pd.testing.assert_frame_equal(reconstructed, previous, check_exact=True, check_dtype=False)
        exact = reconstructed.reindex(pd.MultiIndex.from_frame(frame[KEYS]))[EXACT_TARGET]
        if not exact.notna().all():
            raise ValueError("The reconstructed scores do not cover the full cohort.")
        np.testing.assert_array_equal(DEFINITION.encode(exact).cat.codes, DEFINITION.encode(frame[TARGET]).cat.codes)
    except (OSError, ValueError, AssertionError, KeyError) as error:
        return None, {"included": False, "reason": f"{type(error).__name__}: {str(error).splitlines()[0]}"}
    return exact.to_numpy(), {"included": True, "version": EXACT_TARGET,
                             "questionnaire_sha256": evidence["questionnaire_sha256"],
                             "reconstructed_target_sha256": evidence["reconstructed_target_sha256"]}


def prepare_selective_run(root: Path) -> SelectiveRun:
    plan = yaml.safe_load((root / f"configs/{PHASE}_experiments.yaml").read_text())
    if (plan["phase"], plan["target"], plan["selection_metric"]) != (PHASE, "T02-A", "balanced_accuracy"):
        raise ValueError("This phase uses the frozen midpoint target and balanced accuracy.")
    originals = {arm: prepare_joint_run(root, arm) for arm in NOTEBOOKS}
    source = originals["E01"]
    if any(original.data.folds != source.data.folds or original.configuration["random_seed"] != plan["random_seed"]
           for original in originals.values()):
        raise ValueError("Both arms require the frozen splits and seed.")
    for arm, original in originals.items():
        reference = read_json(original.directory.parent / "multimodal_fusion_optimisation/configurations"
                              / "T02-A_multimodal_fusion_optimised.json")
        for key in ("sensor_columns", "target_boundary"):
            if reference[key] != original.configuration[key]:
                raise ValueError(f"{arm} differs from Iteration 3 in {key}.")
        for key, value in reference["data_provenance"].items():
            if key != "software_versions" and value != original.configuration["data_provenance"].get(key):
                raise ValueError(f"{arm} differs from Iteration 3 in {key}.")
    frame = source.data.frame
    if len(frame) != 384 or frame[KEYS[0]].nunique() != 96:
        raise ValueError("Selective stacking requires the complete frozen cohort.")
    target = DEFINITION.encode(frame[TARGET]).cat.codes.to_numpy()
    exact, exact_provenance = _verified_exact_target(root, frame)

    manifest = load_feature_manifest(root / "valence_model/feature_manifest.json")
    groups, modality_inputs = {}, {}
    for rep, matrix in source.data.features.items():
        names = source.configuration["sensor_columns"][rep]
        groups[rep] = {modality: list(manifest.groups(rep)[modality]) for modality in MODALITIES}
        if not all(groups[rep].values()) or sorted(sum(groups[rep].values(), [])) != sorted(names):
            raise ValueError(f"Invalid modality coverage for {rep}.")
        modality_inputs[rep] = {name: matrix[:, [names.index(column) for column in columns]]
                                for name, columns in groups[rep].items()}

    candidates = candidate_panel(plan, exact is not None)
    threshold_count = sum(len(plan["threshold_search"]["svm_percentile_offset" if item["model"] == "rbf_svm"
                                                        else "probability"]) for item in candidates)
    shared = {
        "phase": PHASE, "candidates": candidates, "plan": plan, "modalities": groups,
        "exact_target": exact_provenance, "software": software_versions(),
        "threshold_search": plan["threshold_search"], "threshold_options_per_arm_per_outer_fold": threshold_count,
        "inner_fits_per_arm": len(source.data.folds) * 5 * len(candidates),
        "candidate_space_sha256": fingerprint({"candidates": candidates, "plan": plan}),
        "base_selection": "Each modality selects independently by pooled native balanced accuracy on the saved blocks "
                          "remaining inside each producer's training set. Ties prefer the first declared base candidate.",
        "base_scores": "Classification uses training-relative empirical midranks. Ridge uses raw continuous predictions.",
        "base_budget_per_outer_fold": {"max_classification_fits_shared": (25 * len(plan["base_candidates"]) + 1) * len(MODALITIES),
                                      "max_ridge_fits_shared": 16 * len(MODALITIES) if exact is not None else 0},
    }
    code = {Path(__file__).stem, "multimodal_stacking", "multimodal_fusion_optimisation", "training", "models",
            "preprocessing", "evaluation", "valence_aware_optimisation", "target_integrity"}
    arms = {}
    for arm, original in originals.items():
        phase_hashes = dict(original.configuration["phase_code_sha256"])
        phase_hashes.update({name: file_sha256(Path(__file__).with_name(name + ".py")) for name in sorted(code)})
        config = {**original.configuration, **shared, "phase_code_sha256": phase_hashes}
        arms[arm] = replace(original, directory=original.directory.parent / PHASE, configuration=config)
    return SelectiveRun(arms, modality_inputs, target, exact, arms["E01"].directory / "metadata")


class ModalityStack:
    """Fit and reuse scores on exact saved-block partitions within one outer fold."""

    def __init__(self, run, fold):
        self.run = run
        self.fold = fold
        self.plan = run.arms["E01"].configuration["plan"]
        participants = run.arms["E01"].data.frame[KEYS[0]].to_numpy()
        self.producers, self.sources = crossfit_plan(fold)
        self.blocks = {split.name: positional_rows(participants, split.held_out) for split in fold.inner}
        self.outer_held = positional_rows(participants, fold.outer.held_out)
        self.block_people = {split.name: set(split.held_out) for split in fold.inner}
        self.producer_scores = {}
        self.base_fits = {}
        self.choices = {}
        self.score_hashes = {}
        self.fit_counts = {"classification": 0, "ridge": 0}
        self.warnings = set()

    def _fit(self, training_blocks, modality, candidate_id, spec):
        # Same outer fold, exact train blocks, complement, modality, model and target.
        # The complement contains only outer training rows unless the fit uses all five blocks.
        key = (training_blocks, modality, candidate_id)
        if key not in self.base_fits:
            train = np.sort(np.concatenate([self.blocks[name] for name in training_blocks]))
            omitted = [rows for name, rows in self.blocks.items() if name not in training_blocks]
            held = np.sort(np.concatenate(omitted)) if omitted else self.outer_held
            matrix = self.run.modality_inputs[spec["representation"]][modality]
            columns = sensor_indices(matrix[train], spec["preparation"], self.plan["spearman_cutoff"])
            train_x, held_x = matrix[train][:, columns], matrix[held][:, columns]
            seed = self.plan["random_seed"]
            if candidate_id == "ridge":
                family = model_family("regression", "ridge")
                model = training_pipeline(family.factory(seed, **spec["parameters"]), scale=family.scale)
                model.fit(train_x, self.run.exact_scores[train])
                scores, labels = model.predict(held_x), None
                self.fit_counts["ridge"] += 1
            else:
                target = self.run.target
                if len(np.unique(target[train])) != 2:
                    raise ValueError("A base producer needs both Empathy classes.")
                scored = FoldData(train_x, np.concatenate((held_x, train_x)), target[train],
                                  target[held], held, DEFINITION.boundaries)
                labels, values, warnings = _fit_predict(
                    scored, DEFINITION, spec["model"], spec["parameters"], seed,
                    collect_scores=True, balancing=spec["balancing"],
                )
                self.warnings.update(warnings)
                raw = values[SCORE_COLUMNS[spec["model"] == "rbf_svm"]]
                labels = labels[:len(held)]
                scores = empirical_score(raw[len(held):], raw[:len(held)])
                self.fit_counts["classification"] += 1
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite base scores cannot be passed to fusion.")
            self.base_fits[key] = (held, scores, labels)
        return self.base_fits[key]

    def _select(self, blocks, modality):
        pooled_rows = np.concatenate([self.blocks[name] for name in blocks])
        scores = {}
        for candidate, spec in self.plan["base_candidates"].items():
            validation = []
            for block in blocks:
                train = tuple(name for name in blocks if name != block)
                held, _, labels = self._fit(train, modality, candidate, spec)
                validation.append(labels[np.searchsorted(held, self.blocks[block])])
            scores[candidate] = primary_score("binary", self.run.target[pooled_rows],
                                              np.concatenate(validation), 2)
        if any(score is None for score in scores.values()):
            raise ValueError("The grouped base validation requires both binary classes.")
        best = max(scores.values())
        return next(candidate for candidate, score in scores.items() if best - score <= 1e-12), scores

    def _producer(self, producer_name, score_type):
        key = (producer_name, score_type)
        if key not in self.producer_scores:
            producer = self.producers[producer_name]
            train_people = set(producer.train)
            blocks = tuple(name for name, people in self.block_people.items() if people <= train_people)
            if set().union(*(self.block_people[name] for name in blocks)) != train_people:
                raise ValueError("A producer's training set must comprise intact saved blocks.")
            selections, columns = {}, []
            for modality in MODALITIES:
                if score_type == "classification":
                    candidate, scores = self._select(blocks, modality)
                    spec = self.plan["base_candidates"][candidate]
                    selections[modality] = {"selected": candidate, "validation_balanced_accuracy": scores}
                else:
                    candidate, spec = "ridge", self.plan["ridge"]
                held, values, _ = self._fit(blocks, modality, candidate, spec)
                columns.append(values)
            expected = self.run.arms["E01"].data.frame.iloc[held][KEYS[0]]
            if set(expected) != set(producer.held_out):
                raise ValueError("The cached base scores do not match the producer's held-out participants.")
            self.choices.setdefault(producer_name, {"training_blocks": list(blocks)})[score_type] = selections
            self.producer_scores[key] = held, np.column_stack(columns)
        return self.producer_scores[key]

    def partition(self, split, score_type):
        source = self.sources[split.name]
        held, scores = self._producer(source.held, score_type)
        frame = self.run.arms["E01"].data.frame
        participants = frame[KEYS[0]].to_numpy()
        train = positional_rows(participants, split.train)
        crossfit = np.full((len(frame), len(MODALITIES)), np.nan)
        for block, producer in source.training:
            rows, values = self._producer(producer, score_type)
            mask = np.isin(participants[rows], block)
            crossfit[rows[mask]] = values[mask]
        if not np.array_equal(np.flatnonzero(np.isfinite(crossfit[:, 0])), train):
            raise ValueError("Cross-fitted scores must cover the complete parent training partition.")
        meta = MetaPartition(train, held, crossfit[train], scores)
        self.score_hashes.setdefault(split.name, {})[score_type] = fingerprint({
            "train": train.tolist(), "held": held.tolist(), "train_scores": meta.train_scores.tolist(),
            "held_scores": scores.tolist(),
        })
        return meta


def _fit_fusion(run, arm, fold, split, candidate, metas):
    modes = SCORE_TYPES[candidate["score_mode"]]
    columns = [MODALITIES.index(name) for name in candidate["modalities"]]
    blocks = [metas[mode] for mode in modes]
    train, held = blocks[0].train_rows, blocks[0].held_rows
    meta = MetaPartition(train, held, np.column_stack([block.train_scores[:, columns] for block in blocks]),
                         np.column_stack([block.held_scores[:, columns] for block in blocks]))
    source = run.arms[arm]
    valence = source.data.valence[fold.outer.name][split.name] if arm == "E02" else None
    if arm == "E02" and valence is None:
        raise ValueError("Every E02 fusion fit requires its archived binary Valence values.")
    train_x, held_x = fusion_inputs(meta, None, valence)
    part = FoldData(train_x, held_x, run.target[train], run.target[held], held, DEFINITION.boundaries)
    scores, warnings = _fit_scores(part, candidate, source.configuration["random_seed"],
                                   training_reference=split == fold.outer or candidate["model"] == "rbf_svm")
    features = [f"{name}_{mode}_score" for mode in modes for name in candidate["modalities"]]
    if valence is not None:
        features.append(PREDICTED_VALENCE)
    return part, scores, warnings, features


def fit_selective_fold(run, fold):
    started = perf_counter()
    stack = ModalityStack(run, fold)
    modes = ("classification", "ridge") if run.exact_scores is not None else ("classification",)
    inner = {split.name: {mode: stack.partition(split, mode) for mode in modes} for split in fold.inner}
    config = run.arms["E01"].configuration
    candidates = config["candidates"]
    selections = {}
    for arm in run.arms:
        trials = []
        for candidate in candidates:
            fits = [_fit_fusion(run, arm, fold, split, candidate, inner[split.name]) for split in fold.inner]
            trial = _choose_stacked_threshold(fits, candidate, config)
            trial["score_source"] = "Selective grouped inner fits"
            trial["sensor_score_sha256"] = {
                split.name: {mode: stack.score_hashes[split.name][mode] for mode in SCORE_TYPES[candidate["score_mode"]]}
                for split in fold.inner
            }
            trials.append(trial)
        best = select_pipeline(trials)
        selections[arm] = candidates[best["candidate_id"] - 1], best, trials

    # The full outer fit and its scoring role are opened only after both inner selections.
    selected_modes = {mode for candidate, _, _ in selections.values() for mode in SCORE_TYPES[candidate["score_mode"]]}
    outer = {mode: stack.partition(fold.outer, mode) for mode in modes if mode in selected_modes}
    results = {}
    for arm, (candidate, best, trials) in selections.items():
        part, scores, warnings, features = _fit_fusion(run, arm, fold, fold.outer, candidate, outer)
        digests = {mode: stack.score_hashes[fold.outer.name][mode] for mode in SCORE_TYPES[candidate["score_mode"]]}
        results[arm] = _finish_fold(run, arm, fold, candidate, best, trials, part, scores, warnings, features, digests)
    work = {"outer_fold": fold.outer.name, **source_manifest(fold), "base_selection": stack.choices,
            "sensor_score_sha256": stack.score_hashes, "base_fit_counts": stack.fit_counts,
            "base_warnings": sorted(stack.warnings), "duration_seconds": perf_counter() - started}
    for result in results.values():
        result["metadata"]["duration_seconds"] = work["duration_seconds"]
        result["metadata"]["shared_modality_provenance_sha256"] = fingerprint(work)
    return {"arms": results, "stacking": work}


def _init_worker(run):
    global _run
    _run = run


def _fit_worker(fold):
    with threadpool_limits(limits=1):
        return fit_selective_fold(_run, fold)


def run_selective_experiment(run: SelectiveRun, workers=1, *, verbose=False):
    """Run matched folds once and verify fingerprints before resuming or reusing them."""
    paths = {arm: artifact_paths(source.directory, STEM) for arm, source in run.arms.items()}
    run.metadata.mkdir(parents=True, exist_ok=True)
    provenance = run.metadata / "stacking_provenance.json"
    partial = run.metadata / "fold_checkpoints"
    with (run.metadata / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        cached = {arm: _cached_configuration(paths[arm], source.configuration) for arm, source in run.arms.items()}
        if all(cached.values()) and provenance.is_file():
            digest = file_sha256(provenance)
            if all(result["shared_modality_provenance_sha256"] == digest for result in cached.values()):
                return cached
        signatures = {arm: fingerprint(source.configuration) for arm, source in run.arms.items()}
        for arm, source in run.arms.items():
            expected = {**source.configuration, "configuration_fingerprint": signatures[arm]}
            path = paths[arm]["configuration"]
            if path.is_file() and read_json(path) != expected:
                raise ValueError(f"Configuration differs from the existing {arm} selective run.")
            if not path.is_file():
                write_json(path, expected)

        folds = run.arms["E01"].data.folds
        completed, pending = {}, []
        for fold in folds:
            name = fold.outer.name
            path = partial / f"{name}.json"
            if not path.is_file():
                pending.append(fold)
                continue
            saved = read_json(path)
            if (saved["signatures"] != signatures or saved["record"]["stacking"]["outer_fold"] != name
                    or saved["record_sha256"] != fingerprint(saved["record"])):
                raise ValueError(f"Checkpoint provenance does not match {name}.")
            completed[name] = saved["record"]

        def save(record):
            name = record["stacking"]["outer_fold"]
            write_json(partial / f"{name}.json", {"signatures": signatures, "record": record,
                                                "record_sha256": fingerprint(record)})
            completed[name] = record
            if verbose and (len(completed) % 8 == 0 or len(completed) == len(folds)):
                print(f"Matched folds complete: {len(completed)}/{len(folds)}", flush=True)

        if pending and workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(run,)) as pool:
                for record in pool.map(_fit_worker, pending):
                    save(record)
        elif pending:
            _init_worker(run)
            for fold in pending:
                save(_fit_worker(fold))

        write_json(provenance, {"folds": [completed[fold.outer.name]["stacking"] for fold in folds]})
        digest = file_sha256(provenance)
        results = {}
        for arm, source in run.arms.items():
            records = {name: record["arms"][arm] for name, record in completed.items()}
            result = _record_result(source, paths[arm], signatures[arm], records)
            result["shared_modality_provenance_sha256"] = digest
            write_json(paths[arm]["metrics"], result)
            results[arm] = result
        if partial.exists():
            for name in completed:
                (partial / f"{name}.json").unlink(missing_ok=True)
            partial.rmdir()
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--benchmark", action="store_true", help="Check a single matched fold without saving fits.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose at least one worker.")
    run = prepare_selective_run(Path.cwd())
    if args.benchmark:
        _init_worker(run)
        result = _fit_worker(run.arms["E01"].data.folds[0])["stacking"]
        print(f"{result['outer_fold']} took {result['duration_seconds']:.2f} s. Base fits {result['base_fit_counts']}.")
    else:
        results = run_selective_experiment(run, args.workers, verbose=True)
        for arm, result in results.items():
            print(f"{arm} balanced accuracy {result['metrics']['balanced_accuracy']:.2%}")


if __name__ == "__main__":
    main()
