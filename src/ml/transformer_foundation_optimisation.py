"""Matched nested-LOPO evaluation of lightweight Transformers and local TabPFN."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from importlib.metadata import PackageNotFoundError, version
import platform
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml

from .data import KEYS, TARGET, file_sha256
from .empathy_transformers import epoch_partition, neural_scores
from .experiment_runner import _cached_configuration
from .io import artifact_paths, fingerprint, read_json, write_json
from .joint_optimisation import DEFINITION, _record_result
from .multimodal_fusion_optimisation import NOTEBOOKS, fusion_inputs, prepare_fusion_run
from .multimodal_stacking import crossfit_modalities, positional_rows, sensor_indices, source_manifest
from .tabpfn_empathy import fit_tabpfn
from .threshold_optimisation import _rule, select_threshold
from .training import FoldData
from .valence_aware_optimisation import select_pipeline
from .valence_integration import PREDICTED_VALENCE

PHASE = "transformer_foundation_optimisation"
CONFIG = f"configs/{PHASE}_experiments.yaml"
FAMILIES = {"TFM01": "Direct TabPFN", "TFM02": "Stacked TabPFN", "TFM03": "Modality Attention Transformer",
            "TFM04": "FT-Transformer"}
TABPFN = {"TFM01", "TFM02"}
PRIMARY = "primary"


@dataclass(frozen=True)
class Study:
    fusion: object
    plan: dict
    candidates: tuple[dict, ...]
    directory: Path
    checkpoint: Path
    torch_device: dict

    @property
    def folds(self):
        return self.fusion.arms["E01"].data.folds


def prepare_study(root: Path) -> Study:
    plan = yaml.safe_load((root / CONFIG).read_text(encoding="utf-8"))
    if (plan["phase"], plan["target"], plan["selection_metric"]) != (PHASE, "T02-A", "balanced_accuracy"):
        raise ValueError("This phase uses the fixed midpoint target and balanced accuracy.")
    fusion = prepare_fusion_run(root)
    candidates = tuple({**item, "candidate_id": i} for i, item in enumerate(plan["candidates"], 1))
    if len({item["id"] for item in candidates}) != len(candidates) or {item["family"] for item in candidates} != set(FAMILIES):
        raise ValueError("Expected a unique, predeclared candidate panel for all requested families.")
    directory = root / "outputs" / NOTEBOOKS["E01"] / PHASE
    device = {"device": "cpu", "platform": platform.platform(), "python": platform.python_version(),
              "cuda_available": torch.cuda.is_available(), "mps_built": torch.backends.mps.is_built(),
              "mps_available": torch.backends.mps.is_available()}
    return Study(fusion, plan, candidates, directory, directory / "models" / plan["tabpfn"]["checkpoint"], device)


def _fit_settings(study, family):
    required = ["torch"]
    if family in TABPFN:
        required.extend(["tabpfn", *study.plan["tabpfn"].get("runtime_dependencies", {})])
    if family == "TFM04":
        required.append("rtdl-revisiting-models")
    pins = {**study.plan["packages"], **study.plan["tabpfn"].get("runtime_dependencies", {})}
    packages = {}
    for package in required:
        try:
            actual = version(package)
        except PackageNotFoundError as exc:
            raise ValueError(f"Missing pinned package {package}=={pins[package]}.") from exc
        if actual != pins[package]:
            raise ValueError(f"Expected {package}=={pins[package]}, found {actual}.")
        packages[package] = actual
    if family in TABPFN and (not study.checkpoint.is_file() or file_sha256(study.checkpoint) != study.plan["tabpfn"]["sha256"]):
        raise ValueError("The local TabPFN checkpoint is missing or does not match its published SHA-256.")
    return packages


class FoldEvaluator:
    """Share identical modality scores between arms while keeping the outer split lazy."""

    def __init__(self, study, fold):
        self.study, self.fold = study, fold
        self.source = study.fusion.arms["E01"]
        self.people = self.source.data.frame[KEYS[0]].to_numpy()
        self.target = DEFINITION.encode(self.source.data.frame[TARGET]).cat.codes.to_numpy()
        self.base_profiles = self.source.configuration["plan"]["modality_profiles"]
        self.seed = study.plan["random_seed"]
        self.meta, self.base_cache, self.trace = {}, {}, {}

    def _stacked(self, profile, split):
        key = (profile, split.name)
        if key not in self.meta:
            spec = self.base_profiles[profile]
            splits = ((self.fold.outer.name,) if split is self.fold.outer else tuple(item.name for item in self.fold.inner))
            matrices, trace = crossfit_modalities(
                self.people, self.fold, spec, self.study.fusion.modality_inputs[spec["representation"]],
                self.target, DEFINITION, self.seed, self.source.configuration["plan"]["spearman_cutoff"],
                selected_splits=splits, cache=self.base_cache,
            )
            for name, data in matrices.items():
                self.meta[profile, name] = data
            self.trace[profile, split is self.fold.outer] = trace
        return self.meta[key]

    def inputs(self, arm, candidate, split):
        include = arm == "E02"
        data = self.study.fusion.arms[arm].data
        bit = data.valence[self.fold.outer.name][split.name] if include else None
        groups = ()
        digest = None
        train = positional_rows(self.people, split.train)
        held = positional_rows(self.people, split.held_out)
        if candidate["family"] == "TFM02":
            profile = candidate["profile"]
            meta = self._stacked(profile, split)
            np.testing.assert_array_equal(meta.train_rows, train)
            np.testing.assert_array_equal(meta.held_rows, held)
            x_train, x_held = fusion_inputs(meta, None, bit)
            features = [f"{name}_empathy_score" for name in self.study.fusion.modality_inputs[self.base_profiles[profile]["representation"]]]
            digest = self.trace[profile, split is self.fold.outer]["score_sha256"][split.name]
        else:
            representation = candidate["representation"]
            matrix = data.features[representation]
            columns = tuple(range(matrix.shape[1]))
            if candidate.get("preparation") == "redundancy":
                columns = sensor_indices(matrix[train], "redundancy", 0.95)
            all_features = self.source.configuration["sensor_columns"][representation]
            features = [all_features[i] for i in columns]
            if candidate["family"] not in TABPFN:
                modalities = self.source.configuration["modalities"][representation]
                groups = tuple(tuple(features.index(name) for name in group) for group in modalities.values())
            x_train, x_held = matrix[train][:, columns], matrix[held][:, columns]
            if bit is not None:
                if not all(np.isin(role, (0, 1)).all() for role in bit):
                    raise ValueError("The verified Valence feature must be unchanged and binary.")
                x_train, x_held = np.column_stack((x_train, bit[0])), np.column_stack((x_held, bit[1]))
        if include:
            features.append(PREDICTED_VALENCE)
        part = FoldData(x_train, x_held, self.target[train], self.target[held], held, DEFINITION.boundaries)
        return part, train, groups, features, digest

    def evaluate(self, arm, candidate, split, *, check_queries=False):
        part, train, groups, features, digest = self.inputs(arm, candidate, split)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            if candidate["family"] in TABPFN:
                scores, details = fit_tabpfn(part, candidate, self.study.plan["tabpfn"], self.study.checkpoint, self.seed,
                                             arm == "E02", check_queries=check_queries)
            else:
                epoch_rows = epoch_partition(self.people[train], split.train, self.fold.inner)
                scores, details = neural_scores(part, candidate, groups, epoch_rows, self.study.plan["neural"], self.seed)
        details.update({"split": split.name, "warnings": sorted({f"{type(w.message).__name__}: {w.message}" for w in captured}),
                        "modality_scores_sha256": digest})
        return part, scores, details, features


def smoke(study: Study, workers: int) -> dict:
    """Check both arms using one saved inner split before evaluating any outer predictions."""
    _configure_process()
    run = FoldEvaluator(study, study.folds[0])
    split = run.fold.inner[0]
    status = {}
    for family in FAMILIES:
        try:
            packages = _fit_settings(study, family)
            checks = []
            for item in study.candidates:
                if item["family"] != family:
                    continue
                for arm in NOTEBOOKS:
                    start = perf_counter()
                    _, scores, details, features = run.evaluate(arm, item, split, check_queries=family in TABPFN)
                    checks.append({"arm": arm, "candidate": item["id"], "seconds": perf_counter() - start,
                                   "validation_rows": len(scores.truth), "inputs": len(features), **details})
            fit_seconds = sum(row.get("fit_and_predict_seconds", row["seconds"]) for row in checks)
            longest = max(row.get("fit_and_predict_seconds", row["seconds"]) for row in checks)
            estimate = (fit_seconds * 5 + longest * 2) * len(study.folds) / workers
            ready = family not in TABPFN or estimate <= study.plan["tabpfn"]["max_estimated_wall_seconds"]
            status[family] = {"status": "ready" if ready else "blocked", "packages": packages, "checks": checks,
                              "estimated_wall_seconds": estimate, "workers": workers}
            if not ready:
                status[family]["reason"] = "Grouped smoke estimate exceeded the predefined local TabPFN wall-time budget."
        except (ImportError, ValueError, TypeError, AttributeError, RuntimeError, OSError) as exc:
            status[family] = {"status": "blocked", "reason": f"{type(exc).__name__}: {exc}"}
        print(f"{family} {status[family]['status']} {status[family].get('reason', '')}", flush=True)
    record = {"plan_sha256": fingerprint(study.plan), "code_sha256": protocol_hashes(),
              "device": study.torch_device, "grouped_smoke_partition": split.name, "families": status}
    write_json(study.directory / "metadata/smoke_test.json", record)
    return record


def _configure_process():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def protocol_hashes():
    return {name: file_sha256(Path(__file__).with_name(name + ".py")) for name in (
        "transformer_foundation_optimisation", "empathy_transformers", "tabpfn_empathy", "multimodal_stacking",
    )}


def phase_settings(study):
    evidence = read_json(study.directory / "metadata/smoke_test.json")
    if evidence["plan_sha256"] != fingerprint(study.plan) or evidence["code_sha256"] != protocol_hashes():
        raise ValueError("Run the grouped smoke test for the exact pinned plan and code first.")
    families = tuple(family for family in FAMILIES if evidence["families"][family]["status"] == "ready")
    for family in families:
        if _fit_settings(study, family) != evidence["families"][family]["packages"]:
            raise ValueError("The current package environment differs from the grouped smoke test.")
    if not families:
        raise ValueError("No candidate family passed the grouped smoke tests.")
    return evidence, families


def _trial(run, arm, candidate, cutoffs):
    checks = [run.evaluate(arm, candidate, split) for split in run.fold.inner]
    cut, grid = select_threshold([row[1] for row in checks], cutoffs, False)
    by_cut = {row["candidate"]: row["pooled_inner_balanced_accuracy"] for row in grid}
    return {"candidate_id": candidate["candidate_id"], "family": candidate["family"], "threshold_candidate": cut,
            "native_threshold": cut == .5, "inner_balanced_accuracy": by_cut[cut], "threshold_scores": grid,
            "partitions": [row[2] for row in checks], "warnings": sorted({w for row in checks for w in row[2]["warnings"]})}


def fit_fold(study, fold, families):
    started = perf_counter()
    evaluator = FoldEvaluator(study, fold)
    cutoffs = study.plan["probability_thresholds"]
    candidates = {item["candidate_id"]: item for item in study.candidates if item["family"] in families}
    selections = {}
    for arm in NOTEBOOKS:
        trials = [_trial(evaluator, arm, item, cutoffs) for item in candidates.values()]
        best_by_family = {name: select_pipeline([row for row in trials if row["family"] == name]) for name in families}
        selections[arm] = (trials, best_by_family, select_pipeline(trials))
    results = {}
    # Refit one winner per family only after all primary and secondary inner selections are frozen.
    for arm, (trials, best_by_family, primary) in selections.items():
        records = {}
        for family, best in best_by_family.items():
            item = candidates[best["candidate_id"]]
            part, scores, details, features = evaluator.evaluate(arm, item, fold.outer)
            labels, cut, _ = _rule(scores, best["threshold_candidate"], False)
            classes = np.asarray(DEFINITION.classes)
            held = evaluator.source.data.frame.iloc[part.held_rows][KEYS + [TARGET]].assign(
                outer_fold=fold.outer.name, encoded_target=scores.truth, target_boundary_1=2.0,
                prediction=labels, target_label=classes[scores.truth], prediction_label=classes[labels],
                native_prediction=scores.default, roc_score=scores.held,
            )
            info = {"outer_fold": fold.outer.name, "selected_pipeline": item, "selected_features": features,
                    "selected_inner_balanced_accuracy": best["inner_balanced_accuracy"], "threshold_candidate": cut,
                    "native_threshold": best["native_threshold"], "outer_applied_threshold": cut,
                    "outer_boundaries": [2.0], "inner_boundaries": {split.name: [2.0] for split in fold.inner},
                    "outer_fit": details, "outer_fit_warnings": details["warnings"],
                    "trials": [row for row in trials if row["family"] == family]}
            records[family] = {"predictions": held.to_dict(orient="records"), "metadata": info}
        selected = records[primary["family"]]
        records[PRIMARY] = {**selected, "metadata": {**selected["metadata"], "trials": trials}}
        results[arm] = records
    trace = {"outer_fold": fold.outer.name, "duration_seconds": perf_counter() - started}
    if evaluator.trace:
        trace.update({**source_manifest(fold), "profiles": {f"{profile}_{'outer' if outer else 'inner'}": details
                      for (profile, outer), details in evaluator.trace.items()}})
    for records in results.values():
        for data in records.values():
            data["metadata"]["duration_seconds"] = trace["duration_seconds"]
    return {"arms": results, "trace": trace}


def _init_worker(study, families):
    global _state
    _configure_process()
    _state = study, families


def _fit_worker(fold):
    with threadpool_limits(limits=1):
        return fit_fold(_state[0], fold, _state[1])


def paths_for(study, arm, group):
    return artifact_paths(study.fusion.arms[arm].directory.parent / PHASE, group)


def run_study(study: Study, workers=1) -> dict:
    evidence, families = phase_settings(study)
    active = [item for item in study.candidates if item["family"] in families]
    groups = (PRIMARY, *families)
    configs, files = {}, {}
    for arm, source in study.fusion.arms.items():
        for group in groups:
            candidates = [item for item in active if group in (PRIMARY, item["family"])]
            configs[arm, group] = {**source.configuration, "phase": PHASE, "plan": study.plan, "group": group,
                "candidates": candidates, "families": list(families), "smoke_sha256": fingerprint(evidence),
                "phase_code_sha256": {**source.configuration["phase_code_sha256"], **protocol_hashes()},
                "inner_fits_per_arm": len(candidates) * len(study.folds) * 5, "outer_refits_per_arm": len(study.folds),
                "roc_score": "Native High-class probability", "device": study.torch_device}
            files[arm, group] = paths_for(study, arm, group)
    meta = study.directory / "metadata"
    partial = meta / "checkpoints"
    trace_file = meta / "fold_provenance.json"
    with (meta / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        cached = {key: _cached_configuration(files[key], config) for key, config in configs.items()}
        if trace_file.is_file():
            digest = file_sha256(trace_file)
            if all(row is not None and row.get("shared_fold_provenance_sha256") == digest for row in cached.values()):
                return cached
        signatures = {key: fingerprint(config) for key, config in configs.items()}
        checkpoint_signature = fingerprint({f"{arm}/{group}": val for (arm, group), val in signatures.items()})
        for key, config in configs.items():
            path = files[key]["configuration"]
            record = {**config, "configuration_fingerprint": signatures[key]}
            if path.is_file() and read_json(path) != record:
                raise ValueError("An existing Transformer run uses a different fingerprint.")
            write_json(path, record)
        completed, pending = {}, []
        for fold in study.folds:
            name = fold.outer.name
            path = partial / f"{name}.json"
            if path.is_file():
                record = read_json(path)
                if record["signature"] != checkpoint_signature or record["trace"]["outer_fold"] != name:
                    raise ValueError(f"Invalid Transformer checkpoint at {name}.")
                completed[name] = record
            else:
                pending.append(fold)

        def save(record):
            name = record["trace"]["outer_fold"]
            record["signature"] = checkpoint_signature
            write_json(partial / f"{name}.json", record)
            completed[name] = record
            if len(completed) % 8 == 0 or len(completed) == len(study.folds):
                print(f"Matched outer folds complete: {len(completed)}/{len(study.folds)}", flush=True)

        if pending and workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(study, families)) as pool:
                for future in as_completed([pool.submit(_fit_worker, fold) for fold in pending]):
                    save(future.result())
        elif pending:
            _init_worker(study, families)
            for fold in pending:
                save(_fit_worker(fold))
        write_json(trace_file, {"folds": [completed[fold.outer.name]["trace"] for fold in study.folds]})
        digest = file_sha256(trace_file)
        results = {}
        for (arm, group), config in configs.items():
            key = (arm, group)
            source = replace(study.fusion.arms[arm], configuration=config)
            outputs = {name: val["arms"][arm][group] for name, val in completed.items()}
            result = _record_result(source, files[key], signatures[key], outputs)
            result["shared_fold_provenance_sha256"] = digest
            write_json(files[key]["metrics"], result)
            results[key] = result
        for name in completed:
            (partial / f"{name}.json").unlink()
        partial.rmdir()
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    study = prepare_study(Path.cwd())
    if args.smoke:
        smoke(study, args.workers)
    else:
        for (arm, group), result in run_study(study, args.workers).items():
            print(f"{arm} {group}: balanced accuracy {result['metrics']['balanced_accuracy']:.2%}")


if __name__ == "__main__":
    main()
