"""Run the matched FS03 extension of the nominated Iteration 3 procedure."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .experiment_runner import _cached_configuration
from .extended_sensor_features import OUTPUT, PREPARED, fs03_manifest, signal_spec
from .feature_selection_stability import _verified_record
from .fusion_workflow import METRICS, _differences
from .io import artifact_paths, fingerprint, read_json, write_csv, write_json
from .joint_optimisation import DEFINITION, NOTEBOOKS, _fit_scores, _prepare_fold, _record_result, _selected_partition
from .multimodal_fusion_optimisation import (
    FusionRun, STEM, _choose_stacked_threshold, _finish_fold, _fit_stacked, candidate_panel, prepare_joint_run,
)
from .multimodal_fusion_reporting import _audit_shared, _fold_table
from .multimodal_stacking import crossfit_modalities, source_manifest
from .preprocessing import validate_sensor_matrix
from .repository_layout import MAIN_OUTPUT
from .training import verify_predictions
from .valence_aware_optimisation import select_pipeline
from .valence_integration import PREDICTED_VALENCE
from ..plotting import MODEL_COMPARISON_COLORS, REFERENCE_LINE, new_figure, save_figure, use_plot_style

CONFIG = Path("configs/additional_sensor_features_experiments.yaml")
EXT_STEM = "T02-A_FS03_multimodal_fusion"
REP = "FS03"
CONTRASTS = (("E01-EXT", "E01"), ("E02-EXT", "E02"), ("E02-EXT", "E01-EXT"))


def prepare_extended_run(root: Path):
    """Validate dataset, original splits, references and frozen staged Valence before any fit."""
    output = root / OUTPUT
    validation_path = output / "dataset_validation.json"
    validation = read_json(validation_path)
    dataset_path = root / "data/state_empathy_extended_dataset.csv"
    if not validation["complete"] or not validation.get("reproduction", {}).get("passed"):
        raise ValueError("FS03 fitting requires full recording coverage and a passed reproduction gate.")
    if file_sha256(dataset_path) != validation["extended_data_sha256"]:
        raise ValueError("Extended CSV differs from the validated extraction.")
    if file_sha256(root / PREPARED) != validation["prepared_data_sha256"]:
        raise ValueError("The prepared cohort differs from the extraction input.")
    manifest_path = output / "fs03_feature_manifest.json"
    manifest = read_json(manifest_path)
    if manifest != fs03_manifest(root, signal_spec(root)):
        raise ValueError("FS03 manifest differs from its prespecified extraction definition.")
    config_path = root / CONFIG
    spec = yaml.safe_load(config_path.read_text())
    if (spec["representation"], spec["target"], spec["selection_metric"]) != (REP, "T02-A", "balanced_accuracy"):
        raise ValueError("This extension requires FS03, T02-A and balanced accuracy.")
    plan = yaml.safe_load((root / spec["reference_protocol"]).read_text())
    sources = {arm: prepare_joint_run(root, arm) for arm in NOTEBOOKS}
    original = sources["E01"]
    split = original.data.folds
    receipt = read_json(root / MAIN_OUTPUT / "validation/reproduction.json")
    if not receipt["reproduction_verified"]:
        raise ValueError("The reference Iteration 3 reproduction receipt is incomplete.")
    candidates = candidate_panel(plan, original.configuration["candidates"])
    references = {}
    reference_sha = {}
    for arm, source in sources.items():
        paths, frozen, record = _verified_record(root / MAIN_OUTPUT / "evaluation" / arm, STEM)
        receipt_sha = receipt["matched_arms"][arm]["prediction_sha256"]
        if (record["artifact_sha256"]["predictions"] != receipt_sha or source.data.folds != split
                or frozen["candidates"] != candidates or frozen["plan"] != plan):
            raise ValueError(f"{arm} lacks a matching nominated baseline.")
        for key in ("dataset_sha256", "split_sha256", "valence_artifact_sha256", "valence_prediction_sha256"):
            if source.configuration["data_provenance"].get(key) != frozen["data_provenance"].get(key):
                raise ValueError(f"{arm} provenance mismatch: {key}.")
        reference_sha[arm] = receipt_sha
        references[arm] = pd.read_csv(paths["predictions"], float_precision="round_trip")
        verify_predictions(source.data.frame, references[arm], split)
    if any(spec[key] != plan[key] for key in ("candidate_budget_per_arm", "random_seed", "bootstrap_draws",
                                              "balanced_accuracy_goal")):
        raise ValueError("The matched extension must retain the nominated budget, seed and goal.")
    plan = deepcopy(plan)
    for profile in plan["modality_profiles"].values():
        profile["representation"] = REP
    candidates = [{**candidate, "representation": REP} for candidate in candidates]
    frame = original.data.frame
    dataset = by_scene_key(pd.read_csv(dataset_path))
    indexed = frame.set_index(KEYS, verify_integrity=True)
    if not indexed.index.sort_values().equals(dataset.index):
        raise ValueError("Extended dataset and original training rows have different keys.")
    aligned = dataset.reindex(indexed.index)
    pd.testing.assert_frame_equal(aligned[indexed.columns], indexed, check_exact=True)
    np.testing.assert_array_equal(aligned["target_T02_A"], DEFINITION.encode(frame[TARGET]).cat.codes)
    sensor = aligned[manifest["columns"]].reset_index(drop=True)
    validate_sensor_matrix(sensor, tuple(manifest["columns"]), frame.index)
    matrix = sensor.to_numpy(dtype=float)
    groups = manifest["modalities"]
    by_modality = {name: sensor[group].to_numpy(dtype=float) for name, group in groups.items()}
    arms, configs = {}, {}
    for arm, source in sources.items():
        updated_config = {
            **source.configuration, "phase": spec["phase"], "plan": plan, "candidates": candidates,
            "candidate_space_sha256": fingerprint({"plan": plan, "candidates": candidates}),
            "sensor_columns": {REP: manifest["columns"]}, "modalities": {REP: groups},
            "threshold_search": source.configuration["plan"]["threshold_search"],
            "inner_fits_per_arm": len(candidates) * len(split) * 5,
            "early_candidate_inner_fits_reused_per_arm": 0,
            "arm_label": arm + "-EXT", "extended_plan_sha256": file_sha256(config_path),
            "extended_data_sha256": validation["extended_data_sha256"],
            "dataset_validation_sha256": file_sha256(validation_path),
            "fs03_manifest_sha256": file_sha256(manifest_path),
            "reference_predictions_sha256": reference_sha,
            "extension_fit_code_sha256": file_sha256(Path(__file__)),
            "shared_fusion_code_sha256": {name: file_sha256(Path(__file__).with_name(name + ".py"))
                                         for name in ("multimodal_fusion_optimisation", "multimodal_stacking")},
        }
        data = replace(source.data, features={REP: matrix})
        configs[arm] = replace(source, data=data)
        arms[arm] = replace(source, data=data, configuration=updated_config, arm=arm + "-EXT",
                            directory=output / "evaluation" / (arm + "-EXT"))
    return FusionRun(configs, arms, {}, {REP: by_modality}, output / "evaluation" / "metadata"), references


def _early_fit(run, arm, candidate, prepared, *, outer=False):
    part, columns = _selected_partition(prepared, candidate, arm == "E02")
    svm = candidate["model"] == "rbf_svm"
    scores, warnings = _fit_scores(part, candidate, run.arms[arm].configuration["random_seed"],
                                   training_reference=outer or svm)
    return part, scores, warnings, columns


def fit_extended_fold(run, fold):
    """Fit the same three candidate families, recomputing M01 inner scores for FS03."""
    started = perf_counter()
    config = run.arms["E01"].configuration
    plan = config["plan"]
    frame = run.arms["E01"].data.frame
    participants = frame[KEYS[0]].to_numpy()
    target = DEFINITION.encode(frame[TARGET]).cat.codes.to_numpy()
    inner, inner_provenance, outer, outer_provenance, cache = {}, {}, {}, {}, {}

    def crossfit(profile, splits):
        return crossfit_modalities(
            participants, fold, plan["modality_profiles"][profile], run.modality_inputs[REP],
            target, DEFINITION, config["random_seed"], plan["spearman_cutoff"], selected_splits=splits, cache=cache,
        )

    for profile in plan["modality_profiles"]:
        inner[profile], inner_provenance[profile] = crossfit(profile, tuple(s.name for s in fold.inner))
    sensor_cache, winners = {}, {}
    for arm in run.arms:
        prepared = {split.name: _prepare_fold(run.sources[arm], fold, split, REP) for split in fold.inner}
        trials = []
        for candidate in config["candidates"]:
            if candidate["architecture"] == "M01":
                fits = [_early_fit(run, arm, candidate, prepared[s.name]) for s in fold.inner]
            else:
                profile = inner[candidate["profile"]]
                fits = [_fit_stacked(run, arm, candidate, fold, s, profile[s.name], target, sensor_cache) for s in fold.inner]
            trial = _choose_stacked_threshold(fits, candidate, config)
            trials.append({**trial, "score_source": "FS03 grouped inner fits"})
        best = select_pipeline(trials)
        winners[arm] = (config["candidates"][best["candidate_id"] - 1], best, trials)

    results = {}
    for arm, (candidate, best, trials) in winners.items():
        name = candidate.get("profile")
        digest = None
        if name is None:
            prepared_outer = _prepare_fold(run.sources[arm], fold, fold.outer, REP)
            part, scores, warnings, columns = _early_fit(run, arm, candidate, prepared_outer, outer=True)
            features = [config["sensor_columns"][REP][i] for i in columns]
            if arm == "E02":
                features.append(PREDICTED_VALENCE)
        else:
            if name not in outer:
                outer[name], outer_provenance[name] = crossfit(name, (fold.outer.name,))
            part, scores, warnings, features = _fit_stacked(
                run, arm, candidate, fold, fold.outer, outer[name][fold.outer.name], target, sensor_cache,
            )
            digest = outer_provenance[name]["score_sha256"][fold.outer.name]
        results[arm] = _finish_fold(run, arm, fold, candidate, best, trials, part, scores, warnings, features, digest)
    trace = {"outer_fold": fold.outer.name, **source_manifest(fold), "inner_profiles": inner_provenance,
             "outer_profiles": outer_provenance, "duration_seconds": perf_counter() - started}
    for result in results.values():
        result["metadata"].update(duration_seconds=trace["duration_seconds"],
                                  shared_modality_provenance_sha256=fingerprint(trace))
    return {"arms": results, "stacking": trace}


def _init_worker(run):
    global _run
    _run = run


def _worker(fold):
    with threadpool_limits(limits=1):
        return fit_extended_fold(_run, fold)


def run_extended_fits(run: FusionRun, workers: int):
    """Write a fingerprinted checkpoint after each matched pair of outer results."""
    folders = run.shared_output
    folders.mkdir(parents=True, exist_ok=True)
    trace_path = folders / "stacking_provenance.json"
    paths = {arm: artifact_paths(item.directory, EXT_STEM) for arm, item in run.arms.items()}
    folds = run.arms["E01"].data.folds
    signatures = {arm: fingerprint(item.configuration) for arm, item in run.arms.items()}
    with (folders / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        cached = {arm: _cached_configuration(paths[arm], item.configuration) for arm, item in run.arms.items()}
        if all(cached.values()) and trace_path.exists():
            digest = file_sha256(trace_path)
            if all(record["shared_modality_provenance_sha256"] == digest for record in cached.values()):
                return cached
        for arm, source in run.arms.items():
            path = paths[arm]["configuration"]
            record = {**source.configuration, "configuration_fingerprint": signatures[arm]}
            if path.exists() and read_json(path) != record:
                raise ValueError("The saved FS03 configuration differs; use a new workspace for a reproduction.")
            write_json(path, record)
        checkpoint_dir = folders / "fold_checkpoints"
        records, pending = {}, []
        for fold in folds:
            path = checkpoint_dir / f"{fold.outer.name}.json"
            if path.exists():
                saved = read_json(path)
                if saved["signatures"] != signatures or saved["record"]["stacking"]["outer_fold"] != fold.outer.name:
                    raise ValueError(f"Invalid FS03 checkpoint for {fold.outer.name}.")
                records[fold.outer.name] = saved["record"]
            else:
                pending.append(fold)
        if pending:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(run,)) as pool:
                for future in as_completed([pool.submit(_worker, fold) for fold in pending]):
                    record = future.result()
                    name = record["stacking"]["outer_fold"]
                    write_json(checkpoint_dir / f"{name}.json", {"signatures": signatures, "record": record})
                    records[name] = record
                    if len(records) % 8 == 0 or len(records) == len(folds):
                        print(f"FS03 matched folds: {len(records)}/{len(folds)}", flush=True)
        write_json(trace_path, {"folds": [records[fold.outer.name]["stacking"] for fold in folds]})
        output = {}
        for arm, source in run.arms.items():
            result = _record_result(source, paths[arm], signatures[arm],
                                    {name: record["arms"][arm] for name, record in records.items()})
            result["shared_modality_provenance_sha256"] = file_sha256(trace_path)
            write_json(paths[arm]["metrics"], result)
            output[arm] = result
        if checkpoint_dir.exists():
            for name in records:
                (checkpoint_dir / f"{name}.json").unlink()
            checkpoint_dir.rmdir()
        return output


def _plot(directory: Path, performance: pd.DataFrame, intervals: pd.DataFrame, goal: float):
    use_plot_style()
    figure, axis = new_figure("Held-out balanced accuracy by representation", "horizontal")
    values = 100 * performance["balanced_accuracy"]
    for y, (arm, value) in enumerate(zip(performance["experiment"], values, strict=True)):
        axis.plot(value, y, marker="s" if arm.endswith("-EXT") else "o", markersize=9,
                  color=MODEL_COMPARISON_COLORS[arm[:3]])
        axis.annotate(f"{value:.2f}%", (value, y), xytext=(-9, 0), textcoords="offset points",
                      ha="right", va="center")
    axis.set_yticks(range(len(performance)), performance["experiment"])
    axis.set_ylim(len(performance) - 0.40, -0.55)
    axis.axvline(100 * goal, **REFERENCE_LINE)
    axis.annotate(f"{goal:.0%} goal", (100 * goal, len(performance) - 1), xytext=(7, 0),
                  textcoords="offset points", va="center")
    axis.set(xlabel="Balanced accuracy (%)",
             xlim=(min(48, values.min() - 6), max(64, values.max() + 5, 100 * goal + 4)))
    axis.grid(axis="x")
    save_figure(figure, directory, "figure_01_balanced_accuracy")
    plt.close(figure)

    subset = intervals[intervals["metric"].eq("balanced_accuracy")]
    figure, axis = new_figure("Paired differences in held-out balanced accuracy", "horizontal")
    y = np.arange(len(subset))
    axis.axvline(0, **REFERENCE_LINE)
    axis.hlines(y, subset["ci_lower_pp"], subset["ci_upper_pp"], color=MODEL_COMPARISON_COLORS["E01"], lw=2)
    axis.plot(subset["difference_pp"], y, "o", color=MODEL_COMPARISON_COLORS["E02"], ms=8)
    axis.set_yticks(y, subset["comparison"])
    axis.set_ylim(len(subset) - 0.5, -0.5)
    axis.set(xlabel="Difference (percentage points), with 95% participant-bootstrap CI")
    axis.grid(axis="x")
    save_figure(figure, directory, "figure_02_paired_balanced_accuracy")
    plt.close(figure)


def report_extended(root, run, references):
    """Audit each held-out arm on identical rows and compare three paired contrasts."""
    output = root / OUTPUT
    frame = run.arms["E01"].data.frame
    folds = run.arms["E01"].data.folds
    cohort = by_scene_key(frame)
    truth = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    groups, people = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)
    trace_path = run.shared_output / "stacking_provenance.json"
    trace = read_json(trace_path)["folds"]
    compute = _audit_shared(folds, trace)
    predictions = dict(references)
    stored = {}
    for arm, source in run.arms.items():
        paths, config, metrics = _verified_record(source.directory, EXT_STEM)
        if metrics["shared_modality_provenance_sha256"] != file_sha256(trace_path):
            raise ValueError("Predictions do not share the verified stacking trace.")
        fits = read_json(paths["training_metadata"])["folds"]
        _fold_table(source.directory, config, fits, trace)
        predictions[source.arm] = pd.read_csv(paths["predictions"], float_precision="round_trip")
        stored[source.arm] = metrics["metrics"]

    performance, confusion, aligned = [], [], {}
    for arm, prediction in predictions.items():
        verify_predictions(frame, prediction, folds)
        aligned[arm] = pred = by_scene_key(prediction)
        np.testing.assert_array_equal(pred["encoded_target"], truth)
        if not pred["roc_score"].between(0, 1).all() or not pred["target_boundary_1"].eq(2).all():
            raise ValueError(f"Invalid ranking scores or target boundary for {arm}.")
        metrics = evaluate("binary", truth, pred["prediction"].to_numpy(), DEFINITION.classes,
                           pred["roc_score"].to_numpy())
        if arm in stored and stored[arm] != metrics:
            raise ValueError(f"Recorded metrics differ from recomputed predictions for {arm}.")
        row = {key: metrics[key] for key in ("balanced_accuracy", "accuracy", "macro_f1", "weighted_f1", "roc_auc")}
        row.update({f"{label.lower()}_{key}": metrics["per_class"][label][key]
                    for label in DEFINITION.classes for key in ("precision", "recall", "f1", "support")})
        performance.append({"experiment": arm, "participants": len(people), "observations": len(truth), **row})
        confusion.extend({"experiment": arm, "actual": actual, "predicted": predicted,
                          "count": metrics["confusion_matrix"][i][j]}
                         for i, actual in enumerate(DEFINITION.classes) for j, predicted in enumerate(DEFINITION.classes))
    performance = pd.DataFrame(performance)
    indexed = performance.set_index("experiment")
    plan = run.arms["E01"].configuration["plan"]
    intervals = []
    for extended, reference in CONTRASTS:
        paired = _differences({"E01": aligned[reference], "E02": aligned[extended]}, truth, groups, len(people),
                              plan["bootstrap_draws"], plan["random_seed"])
        np.testing.assert_allclose(paired["difference_pp"],
                                   100 * (indexed.loc[extended, list(METRICS)] - indexed.loc[reference, list(METRICS)]),
                                   atol=1e-12, rtol=0)
        intervals.append(paired.assign(comparison=f"{extended} minus {reference}"))
    intervals = pd.concat(intervals, ignore_index=True)
    write_csv(output / "tables/performance.csv", performance)
    write_csv(output / "tables/confusion_matrices.csv", pd.DataFrame(confusion))
    write_csv(output / "tables/paired_participant_bootstrap.csv", intervals)
    write_json(output / "evaluation_summary.json",
               {"goal": plan["balanced_accuracy_goal"], "class_counts": np.bincount(truth).tolist(),
                "bootstrap": "Paired participant draws conditional on saved predictions; no refit or reselection.",
                "repeated_cohort": "Exploratory", "compute": compute})
    _plot(output / "figures", performance, intervals, plan["balanced_accuracy_goal"])
    return performance, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    plt.switch_backend("Agg")
    root = Path.cwd()
    run, references = prepare_extended_run(root)
    run_extended_fits(run, args.workers)
    performance, _ = report_extended(root, run, references)
    print(performance[["experiment", "balanced_accuracy", "accuracy", "macro_f1", "roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
