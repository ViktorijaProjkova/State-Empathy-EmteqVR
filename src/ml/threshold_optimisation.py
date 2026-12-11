"""Optimise T02-A decision thresholds with fixed archived estimators and nested splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from .data import KEYS, by_scene_key, file_sha256
from .evaluation import evaluate, primary_score
from .experiment_runner import DEFINITIONS, Experiment, RunData, prepare_run
from .io import artifact_paths, completed_metrics, fingerprint, read_json, write_csv, write_json
from .matched_comparison import verify_finished, verify_target_match
from .training import _fit_predict, _partition, verify_predictions

SCORE_COLUMNS = {False: "probability_class_1", True: "decision_score_class_1"}
BASE_THRESHOLDS = {False: 0.5, True: 0.0}
CLASSES = ("Low", "High")


@dataclass
class ThresholdRun:
    data: RunData
    plan: dict
    experiments: tuple[Experiment, ...]
    sources: dict
    output: Path

    @property
    def arm(self) -> str:
        return self.data.config["experiment"]


@dataclass
class Scores:
    truth: np.ndarray
    default: np.ndarray
    held: np.ndarray
    train: np.ndarray | None = None


def prepare_threshold_run(root: Path, path: Path, arm: str) -> ThresholdRun:
    """Verify completed model fits and expand the fixed threshold-only matrix."""
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    grids = (plan["probability_thresholds"], plan["svm_training_percentile_offsets"])
    if (
        plan["phase"] != "threshold_optimisation" or plan["target"] != "T02-A"
        or plan["selection_metric"] != "balanced_accuracy" or plan["checkpoint_every_outer_folds"] < 1
        or any(grid != sorted(set(grid)) for grid in grids)
        or 0.5 not in grids[0] or not all(0 < cut < 1 for cut in grids[0])
        or 0.0 not in grids[1] or not all(-1 < offset < 1 for offset in grids[1])
    ):
        raise ValueError("Invalid T02-A threshold optimisation plan.")
    run = prepare_run(root, root / plan["class_balancing_plan"], experiment=arm)
    completed = verify_finished(run, len(run.experiments))
    defaults = tuple(replace(item, balancing="none") for item in run.experiments if item.balancing == "class_weight")
    experiments = (*defaults, *run.experiments)
    if len(experiments) != plan["expected_configurations_per_arm"] or len(experiments) != 30:
        raise ValueError("Expected five algorithms, two feature sets and three strategies for each arm.")
    sources = {
        item.identifier: run.initial_results[item.identifier] if item.balancing == "none" else completed[item.identifier]
        for item in experiments
    }
    for item in experiments:
        folder = run.initial_output if item.balancing == "none" else run.output
        files = artifact_paths(folder, item.identifier)
        config = read_json(files["configuration"])
        if config["candidate_parameters"] != list(item.candidates) or config["balancing"] != item.balancing:
            raise ValueError(f"Archived fit settings differ for {item.identifier}.")
    return ThresholdRun(run, plan, experiments, sources, run.output.parents[1] / plan["phase"] / arm)


def _margin_threshold(train: np.ndarray, offset: float) -> tuple[float, float]:
    """Apply the quantile offset relative to the native zero boundary in this fitted model."""
    if not np.isfinite(train).all() or not len(train):
        raise ValueError("SVM margin references require finite original training scores.")
    zero_quantile = np.mean(train <= 0)
    target_quantile = float(np.clip(zero_quantile + offset, 0, 1))
    if offset == 0:
        return 0.0, float(zero_quantile)
    cut = float(np.quantile(train, target_quantile))
    # When zero lies outside the observed training margins, a clipped
    # quantile must not move the threshold in the opposite direction.
    return (min(cut, 0.0) if offset < 0 else max(cut, 0.0)), target_quantile


def _rule(scores: Scores, candidate: float, svm: bool) -> tuple[np.ndarray, float, float | None]:
    default = BASE_THRESHOLDS[svm]
    if svm:
        threshold, quantile = _margin_threshold(scores.train, candidate)
    else:
        threshold, quantile = candidate, None
    if candidate == default or (svm and threshold == 0):
        return scores.default, threshold, quantile
    return (scores.held > threshold).astype(int), threshold, quantile


def select_threshold(inner: list[Scores], grid: list[float], svm: bool) -> tuple[float, list[dict]]:
    """Pool inner validation decisions, using per-estimator cuts for SVM margins."""
    target = np.concatenate([scores.truth for scores in inner])
    scored = []
    for candidate in grid:
        predictions = np.concatenate([_rule(scores, candidate, svm)[0] for scores in inner])
        value = primary_score("binary", target, predictions, 2)
        if value is None:
            raise ValueError("The pooled inner validation predictions must contain both classes.")
        scored.append({"candidate": candidate, "pooled_inner_balanced_accuracy": value})
    best = max(row["pooled_inner_balanced_accuracy"] for row in scored)
    tied = [row["candidate"] for row in scored if abs(row["pooled_inner_balanced_accuracy"] - best) <= 1e-12]
    default = BASE_THRESHOLDS[svm]
    selection = min(tied, key=lambda value: (round(abs(value - default), 12), value))
    return selection, scored


def _parameters(experiment: Experiment, row: dict) -> dict:
    """Verify the frozen first-best inner candidate without retuning hyperparameters."""
    scores = row["candidate_scores"]
    if [candidate["parameters"] for candidate in scores] != list(experiment.candidates):
        raise ValueError("Archived candidate order or parameters changed.")
    selected = max(range(len(scores)), key=lambda i: scores[i]["pooled_inner_primary"])
    if row["selected_candidate_index"] != selected or row["selected_parameters"] != scores[selected]["parameters"]:
        raise ValueError("Archived selection differs from the documented inner model selection.")
    return row["selected_parameters"]


def _score_partition(run: ThresholdRun, experiment: Experiment, fold, split, parameters: dict):
    data = run.data
    definition = DEFINITIONS[experiment.target]
    svm = experiment.model == "rbf_svm"
    valence = data.valence[fold.outer.name][split.name] if data.valence is not None else None
    partition = _partition(
        split, data.frame[KEYS[0]].to_numpy(), data.features[experiment.representation],
        data.frame["state_empathy"], definition, valence,
    )
    if svm:
        # Scoring the original fit rows after fitting provides a scale reference.
        # They stay out of the validation labels used to choose the operating point.
        scoring_partition = replace(
            partition, held_x=np.concatenate([partition.held_x, partition.train_x]),
            held_y=np.concatenate([partition.held_y, partition.train_y]),
        )
    else:
        scoring_partition = partition
    labels, score_dict, warnings = _fit_predict(
        scoring_partition, definition, experiment.model, parameters, data.config["random_seed"],
        collect_scores=True, balancing=experiment.balancing,
    )
    values = score_dict[SCORE_COLUMNS[svm]]
    if not np.isfinite(values).all() or (not svm and (values.min() < 0 or values.max() > 1)):
        raise ValueError("The existing model did not produce valid threshold scores.")
    size = len(partition.held_y)
    train = values[size:] if svm else None
    return Scores(partition.held_y, labels[:size], values[:size], train), partition.held_rows, warnings


def _inner_provenance(frame: pd.DataFrame, rows: np.ndarray, scores: Scores, split, svm: bool, candidate: float):
    keys = frame.iloc[rows][KEYS].to_numpy().tolist()
    if len(keys) != len({tuple(key) for key in keys}) or set(frame.iloc[rows][KEYS[0]]) != set(split.held_out):
        raise ValueError("Inner score keys are incomplete or belong to the wrong split.")
    _, threshold, quantile = _rule(scores, candidate, svm)
    result = {
        "inner_fold": split.name, "fit_participants": len(split.train), "held_participants": len(split.held_out),
        "held_observations": len(rows), "applied_inner_threshold": threshold,
        "scores_sha256": fingerprint({"keys": keys, "truth": scores.truth.tolist(), "scores": scores.held.tolist(),
                                      "default_predictions": scores.default.tolist()}),
    }
    if svm:
        result.update({
            "training_quantile": quantile, "training_zero_quantile": float(np.mean(scores.train <= 0)),
            "training_margin_quantiles_10_50_90": np.quantile(scores.train, [.10, .50, .90]).tolist(),
            "held_margin_quantiles_10_50_90": np.quantile(scores.held, [.10, .50, .90]).tolist(),
        })
    return result


def _threshold_fold(run, experiment, fold, archived, source_predictions):
    svm = experiment.model == "rbf_svm"
    parameters = _parameters(experiment, archived)
    validation = []
    all_keys = []
    warnings = set()
    for split in fold.inner:
        if set(split.train) & (set(split.held_out) | set(fold.outer.held_out)):
            raise ValueError("Inner fitting overlaps its validation participants or the outer holdout.")
        scored, rows, messages = _score_partition(run, experiment, fold, split, parameters)
        validation.append((scored, rows, split))
        all_keys.extend(rows.tolist())
        warnings.update(messages)
    original_rows = np.flatnonzero(run.data.frame[KEYS[0]].isin(fold.outer.train))
    if len(all_keys) != len(set(all_keys)) or sorted(all_keys) != original_rows.tolist():
        raise ValueError("Pooled inner predictions must cover exactly the outer training partition.")
    inner = [scores for scores, _, _ in validation]
    grid = run.plan["svm_training_percentile_offsets" if svm else "probability_thresholds"]
    candidate, audit = select_threshold(inner, grid, svm)
    default_inner = next(row["pooled_inner_balanced_accuracy"] for row in audit
                         if row["candidate"] == BASE_THRESHOLDS[svm])
    if not np.isclose(default_inner, archived["pooled_inner_primary"], atol=1e-12, rtol=0):
        raise ValueError(f"Replayed default inner balanced accuracy differs in {fold.outer.name}.")

    outer = source_predictions.loc[source_predictions["outer_fold"].eq(fold.outer.name)].copy()
    train_margins = None
    if svm:
        fit, positions, messages = _score_partition(run, experiment, fold, fold.outer, parameters)
        warnings.update(messages)
        order = pd.MultiIndex.from_frame(run.data.frame.iloc[positions][KEYS])
        reference = by_scene_key(outer).loc[order]
        np.testing.assert_allclose(fit.held, reference[SCORE_COLUMNS[svm]], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(fit.default, reference["prediction"])
        train_margins = fit.train
    raw_score = outer[SCORE_COLUMNS[svm]].to_numpy()
    score = Scores(outer["encoded_target"].to_numpy(), outer["prediction"].to_numpy(), raw_score, train_margins)
    optimized, threshold, quantile = _rule(score, candidate, svm)
    outer["optimised_prediction"] = optimized
    outer["optimised_prediction_label"] = np.asarray(CLASSES)[optimized]
    outer["selected_threshold"] = threshold
    outer["selected_candidate"] = candidate
    # Ranking by within-estimator percentiles avoids interpreting raw SVM
    # margins from multiple fits as if they were on one shared scale.
    outer["roc_score"] = (
        np.searchsorted(np.sort(train_margins), raw_score, side="right") / len(train_margins) if svm else raw_score
    )
    inner_audit = [_inner_provenance(run.data.frame, rows, scores, split, svm, candidate)
                   for scores, rows, split in validation]
    metadata = {
        "outer_fold": fold.outer.name, "selected_parameters": parameters,
        "archived_selected_candidate_index": archived["selected_candidate_index"],
        "default_inner_balanced_accuracy": default_inner, "selected_candidate": candidate,
        "outer_native_threshold": BASE_THRESHOLDS[svm], "outer_applied_threshold": threshold,
        "outer_training_quantile": quantile, "candidate_results": audit, "inner_scores": inner_audit,
        "warnings": sorted(warnings), "outer_scores_reused": len(outer),
    }
    if svm:
        spreads = np.array([row["held_margin_quantiles_10_50_90"] for row in inner_audit])
        widths = spreads[:, 2] - spreads[:, 0]
        metadata.update({
            "outer_training_margin_quantiles_10_50_90": np.quantile(train_margins, [.10, .50, .90]).tolist(),
            "outer_training_margin_sha256": fingerprint({"margins": train_margins.tolist()}),
            "raw_inner_margin_width_ratio": float(max(widths) / min(widths)) if min(widths) > 0 else None,
            "raw_inner_margin_median_span": float(np.ptp(spreads[:, 1])),
        })
    return outer, metadata


def _load_source(run, experiment):
    directory = run.data.initial_output if experiment.balancing == "none" else run.data.output
    paths = artifact_paths(directory, experiment.identifier)
    source = run.sources[experiment.identifier]
    if completed_metrics(paths, source["configuration_fingerprint"]) != source:
        raise ValueError("Archived scores or their provenance changed after preparation.")
    predictions = pd.read_csv(paths["predictions"], float_precision="round_trip")
    metadata = read_json(paths["training_metadata"])["folds"]
    verify_predictions(run.data.frame, predictions, run.data.folds)
    return directory, source, predictions, metadata


def _configuration(run, experiment, source):
    svm = experiment.model == "rbf_svm"
    return {
        "experiment": run.arm, "phase": run.plan["phase"], "configuration_id": experiment.identifier,
        "target": experiment.target, "model": experiment.model, "representation": experiment.representation,
        "balancing": experiment.balancing, "source_configuration_fingerprint": source["configuration_fingerprint"],
        "source_artifacts": source["artifact_sha256"], "data_and_split_provenance": run.data.provenance,
        "threshold_plan": run.plan, "code_sha256": file_sha256(Path(__file__)),
        "score_method": "svm_within_fit_training_percentile_offset" if svm else "high_class_probability",
        "roc_score_method": "svm_original_training_empirical_percentile" if svm else "high_class_probability",
        "tie_break": "prefer default, then closest grid value to default, then lower value",
    }


def run_threshold_configuration(run: ThresholdRun, experiment: Experiment) -> dict:
    directory, source, predictions, archived = _load_source(run, experiment)
    config = _configuration(run, experiment, source)
    signature = fingerprint(config)
    paths = artifact_paths(run.output, experiment.identifier)
    cached = completed_metrics(paths, signature)
    if cached is not None:
        return cached

    state = {"configuration_fingerprint": signature, "completed_folds": {}}
    if paths["checkpoint"].is_file():
        saved = read_json(paths["checkpoint"])
        if saved.get("configuration_fingerprint") == signature:
            state = saved
    outputs = state["completed_folds"]
    archived_by_fold = {row["outer_fold"]: row for row in archived}
    interval = run.plan["checkpoint_every_outer_folds"]
    with threadpool_limits(limits=1):
        for index, fold in enumerate(run.data.folds, 1):
            name = fold.outer.name
            if name not in outputs:
                rows, info = _threshold_fold(run, experiment, fold, archived_by_fold[name], predictions)
                outputs[name] = {"rows": rows.to_dict(orient="records"), "threshold": info}
                if index % interval == 0:
                    write_json(paths["checkpoint"], state)
    write_json(paths["checkpoint"], state)
    rows = pd.DataFrame([row for block in outputs.values() for row in block["rows"]]).sort_values(KEYS)
    thresholds = [outputs[fold.outer.name]["threshold"] for fold in run.data.folds]
    verify_predictions(run.data.frame, rows, run.data.folds)
    verify_target_match(directory, experiment.identifier, rows, archived)
    pd.testing.assert_frame_equal(by_scene_key(rows)[by_scene_key(predictions).columns], by_scene_key(predictions))
    args = ("binary", rows["encoded_target"].to_numpy())
    scores = rows["roc_score"].to_numpy()
    before = evaluate(*args, rows["prediction"].to_numpy(), CLASSES, scores)
    after = evaluate(*args, rows["optimised_prediction"].to_numpy(), CLASSES, scores)
    if before["roc_auc"] != after["roc_auc"]:
        raise ValueError("A threshold-only change must preserve ROC AUC on unchanged scores.")
    raw_auc = evaluate(*args, rows["prediction"].to_numpy(), CLASSES,
                       rows[SCORE_COLUMNS[experiment.model == "rbf_svm"]].to_numpy())["roc_auc"]
    if not np.isclose(raw_auc, source["metrics"]["roc_auc"], atol=1e-12, rtol=0):
        raise ValueError("Archived outer scores do not reproduce the original ROC AUC.")
    for metric in ("balanced_accuracy", "accuracy", "macro_f1", "per_class", "confusion_matrix"):
        if before[metric] != source["metrics"][metric]:
            raise ValueError(f"Default outer predictions did not reproduce {metric}.")
    write_csv(paths["predictions"], rows)
    write_json(paths["configuration"], {**config, "configuration_fingerprint": signature})
    write_json(paths["training_metadata"], {"configuration_fingerprint": signature, "folds": thresholds})
    result = {
        "experiment": run.arm, "configuration_id": experiment.identifier, "configuration_fingerprint": signature,
        "target": experiment.target, "model": experiment.model, "model_label": source["model_label"],
        "representation": experiment.representation, "balancing": experiment.balancing,
        "observations": len(rows), "participants": rows[KEYS[0]].nunique(),
        "default_metrics": before, "optimised_metrics": after, "archived_raw_roc_auc": raw_auc,
        "folds_with_fit_warnings": sum(bool(row["warnings"]) for row in thresholds),
        "folds_keeping_default": sum(row["selected_candidate"] == BASE_THRESHOLDS[experiment.model == "rbf_svm"]
                                    for row in thresholds),
        "held_scores_reused": len(rows), "inner_model_fits": len(run.data.folds) * 5,
        "outer_model_refits": len(run.data.folds) if experiment.model == "rbf_svm" else 0,
        "artifact_sha256": {key: file_sha256(paths[key]) for key in ("predictions", "configuration", "training_metadata")},
    }
    write_json(paths["metrics"], result)
    paths["checkpoint"].unlink(missing_ok=True)
    return result


def _init_worker(run: ThresholdRun):
    global _worker_run
    _worker_run = run


def _execute(experiment: Experiment) -> dict:
    return run_threshold_configuration(_worker_run, experiment)


def run_thresholds(run: ThresholdRun, workers: int = 1, *, verbose: bool = False):
    """Execute or reuse the exact threshold matrix and record every failure."""
    if workers < 1:
        raise ValueError("At least one worker is required.")
    completed, failures, pending = [], [], []
    for experiment in run.experiments:
        signature = fingerprint(_configuration(run, experiment, run.sources[experiment.identifier]))
        cached = completed_metrics(artifact_paths(run.output, experiment.identifier), signature)
        if cached is None:
            pending.append(experiment)
        else:
            completed.append(cached)

    def collect(item, resolve):
        try:
            completed.append(resolve())
            status = "complete"
        except Exception as exc:
            failures.append({"configuration_id": item.identifier, "error": f"{type(exc).__name__}: {exc}"})
            status = "failed"
        if verbose:
            print(f"{len(completed) + len(failures)}/{len(run.experiments)} {item.identifier} {status}", flush=True)

    if pending and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(run,)) as pool:
            futures = {pool.submit(_execute, item): item for item in pending}
            for future in as_completed(futures):
                collect(futures[future], future.result)
    else:
        for item in pending:
            collect(item, lambda: run_threshold_configuration(run, item))
    completed.sort(key=lambda row: row["configuration_id"])
    failures.sort(key=lambda row: row["configuration_id"])
    write_json(run.output / "metrics" / "execution_summary.json",
               {"planned": len(run.experiments), "completed": len(completed), "failures": failures})
    return completed, failures


def smoke(run: ThresholdRun) -> dict:
    """Check inner replay and SVM scale handling for each family and training strategy."""
    checked = []
    warnings = []
    with threadpool_limits(limits=1):
        for experiment in run.experiments:
            if not experiment.representation.startswith("FS01"):
                continue
            _, _, predictions, metadata = _load_source(run, experiment)
            rows, details = _threshold_fold(run, experiment, run.data.folds[0], metadata[0], predictions)
            assert len(rows) == 4
            checked.append(experiment.identifier)
            warnings.extend(details["warnings"])
    return {"checked": checked, "fit_warnings": sorted(set(warnings)), "ready": len(checked) == 15}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=("E01", "E02"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/threshold_optimisation_experiments.yaml"))
    args = parser.parse_args()
    run = prepare_threshold_run(Path.cwd(), args.config, args.experiment)
    if args.smoke:
        summary = smoke(run)
        write_json(run.output / "training_metadata" / "smoke.json", summary)
        print(summary)
        return
    completed, failures = run_thresholds(run, args.workers, verbose=True)
    print(f"Completed {len(completed)} configurations. Failures: {failures}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
