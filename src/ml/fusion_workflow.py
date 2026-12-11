"""Run and verify the nominated Iteration 3 evaluation and full development refits."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .experiment_runner import _cached_configuration
from .feature_selection_stability import _valid_draws, _weighted_auc, participant_weights
from .fusion_deployment import export_deployment, load_empathy_model
from .io import artifact_paths, read_json, write_csv, write_json
from .joint_reporting import _performance_row
from .multimodal_fusion_optimisation import DEFINITION, STEM, prepare_fusion_run, run_fusion_experiment
from .multimodal_fusion_reporting import _audit_shared, _fold_table
from .repository_layout import MAIN_OUTPUT, restore_archive_paths
from .training import verify_predictions
from .valence_aware_reporting import _plot_report

METRICS = ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc", "low_precision", "low_recall", "low_f1",
           "high_precision", "high_recall", "high_f1")


@dataclass(frozen=True)
class FusionEvaluation:
    performance: pd.DataFrame
    confusion: pd.DataFrame
    intervals: pd.DataFrame
    predictions: dict
    fit_records: dict
    metrics: dict
    figures: list[Path]


def _differences(predictions, truth, groups, n_groups, draws, seed):
    weights = participant_weights(n_groups, draws, seed)
    valid = _valid_draws(truth, groups, weights)
    kept = weights[valid]
    estimates = {}
    for arm, pred in predictions.items():
        counts = np.zeros((n_groups, 4), dtype=int)
        np.add.at(counts, (groups, 2 * truth + pred["prediction"].to_numpy()), 1)
        tn, fp, fn, tp = (kept @ counts).T
        plow = np.divide(tn, tn + fn, out=np.zeros(len(tn)), where=(tn + fn) > 0)
        phigh = np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=(tp + fp) > 0)
        rlow, rhigh = tn / (tn + fp), tp / (tp + fn)
        f1low, f1high = 2 * tn / (2 * tn + fp + fn), 2 * tp / (2 * tp + fp + fn)
        auc = _weighted_auc(truth, pred["roc_score"].to_numpy(), kept[:, groups])
        estimates[arm] = np.column_stack(((rlow + rhigh) / 2, (tn + tp) / (tn + fp + fn + tp),
                                          (f1low + f1high) / 2, auc, plow, rlow, f1low, phigh, rhigh, f1high))
    delta = 100 * (estimates["E02"] - estimates["E01"])
    lower, upper = np.quantile(delta[1:], [.025, .975], axis=0)
    return pd.DataFrame({
        "metric": METRICS, "difference_pp": delta[0], "ci_lower_pp": lower, "ci_upper_pp": upper,
        "valid_participant_draws": len(delta) - 1, "seed": seed, "confidence_level": .95, "refit": False,
    })


def verify_evaluation(run, output: Path, *, figures=True) -> FusionEvaluation:
    """Validate the two saved arms and write a standalone matched evaluation."""
    frame = run.arms["E01"].data.frame
    folds = run.arms["E01"].data.folds
    cohort = by_scene_key(frame)
    groups, people = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)
    truth = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    if len(cohort) != 384 or len(people) != 96 or np.bincount(truth).tolist() != [100, 284]:
        raise ValueError("The nomination uses the complete 384-scene midpoint cohort.")
    provenance = run.shared_output / "stacking_provenance.json"
    digest = file_sha256(provenance)
    trace = read_json(provenance)["folds"]
    _audit_shared(folds, trace)

    rows, matrices, predictions, records, recorded_metrics = [], [], {}, {}, {}
    for arm, source in run.arms.items():
        paths = artifact_paths(source.directory, STEM)
        result = _cached_configuration(paths, source.configuration)
        if result is None or result["shared_modality_provenance_sha256"] != digest:
            raise ValueError(f"{arm} does not match the verified Iteration 3 evaluation protocol.")
        config = read_json(paths["configuration"])
        pred = pd.read_csv(paths["predictions"], float_precision="round_trip")
        verify_predictions(frame, pred, folds)
        ordered = by_scene_key(pred)
        np.testing.assert_array_equal(ordered["encoded_target"], truth)
        np.testing.assert_allclose(ordered["target_boundary_1"], 2.0, rtol=0, atol=0)
        if not ordered["roc_score"].between(0, 1).all():
            raise ValueError("A held-out score is outside its training-relative percentile range.")
        metrics = evaluate("binary", truth, ordered["prediction"].to_numpy(), DEFINITION.classes,
                           ordered["roc_score"].to_numpy())
        if metrics != result["metrics"]:
            raise ValueError("Pooled results do not reproduce from the held-out predictions.")
        fit = read_json(paths["training_metadata"])["folds"]
        _fold_table(source.directory, config, fit, trace, persist_tables=False)
        row = _performance_row(f"Multimodal fusion {arm}", arm, config["phase"], result, STEM)
        row.update({f"{label.lower()}_f1": metrics["per_class"][label]["f1"] for label in DEFINITION.classes})
        rows.append({"iteration": 3, **row})
        matrices.extend({"experiment": arm, "actual": actual, "predicted": predicted,
                         "count": metrics["confusion_matrix"][i][j]}
                        for i, actual in enumerate(DEFINITION.classes) for j, predicted in enumerate(DEFINITION.classes))
        predictions[arm], records[arm], recorded_metrics[arm] = ordered, fit, metrics

    performance, confusion = pd.DataFrame(rows), pd.DataFrame(matrices)
    plan = run.arms["E01"].configuration["plan"]
    intervals = _differences(predictions, truth, groups, len(people), plan["bootstrap_draws"], plan["random_seed"])
    by_arm = performance.set_index("experiment")
    np.testing.assert_allclose(intervals["difference_pp"],
                               100 * (by_arm.loc["E02", list(METRICS)] - by_arm.loc["E01", list(METRICS)]).astype(float),
                               rtol=0, atol=1e-12)
    tables = output / "tables"
    write_csv(tables / "performance.csv", performance)
    write_csv(tables / "confusion_matrices.csv", confusion)
    write_csv(tables / "paired_participant_bootstrap.csv", intervals)
    figures = _plot_report(output, performance, predictions, plan["balanced_accuracy_goal"], iteration=3,
                           current_label="Multimodal fusion", performance_title="Held-out balanced accuracy") if figures else []
    return FusionEvaluation(performance, confusion, intervals, predictions, records, recorded_metrics, figures)


def reproduce_evaluation(run, directory: Path, workers: int):
    """Recompute Iteration 3 fold fits in a separate tree using the sanctioned M01 inner cache."""
    for arm, source in run.arms.items():
        target = (directory / arm).resolve()
        archived = source.directory.resolve()
        if target == archived or target.is_relative_to(archived) or archived.is_relative_to(target):
            raise ValueError("Use a reproduction directory separate from the archived Iteration 3 fits.")
    independent = replace(run, arms={arm: replace(source, directory=directory / arm) for arm, source in run.arms.items()},
                          shared_output=directory / "E01/metadata")
    run_fusion_experiment(independent, workers=workers, verbose=True)
    return independent


def verify_reproduction(archive, reproduced, receipt: Path):
    """Compare all labels, training-relative scores, and selected pipelines and thresholds."""
    records = {}
    for arm in archive.arms:
        stored, fresh = (artifact_paths(run.arms[arm].directory, STEM) for run in (archive, reproduced))
        a = pd.read_csv(stored["predictions"], float_precision="round_trip")
        b = pd.read_csv(fresh["predictions"], float_precision="round_trip")
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        first, second = (read_json(files["training_metadata"])["folds"] for files in (stored, fresh))
        fields = ("outer_fold", "selected_pipeline", "selected_features", "threshold_candidate",
                  "outer_applied_threshold", "inner_boundaries", "trials")
        if any(a[key] != b[key] for a, b in zip(first, second, strict=True) for key in fields):
            raise ValueError("The fresh run uses different fitting decisions from the Iteration 3 archive.")
        records[arm] = {"rows": len(a), "folds": len(first), "prediction_sha256": file_sha256(stored["predictions"]),
                        "balanced_accuracy": read_json(fresh["metrics"])["metrics"]["balanced_accuracy"]}
    evidence = {"reproduction_verified": True, "matched_arms": records,
                "early_fusion_inner_summaries": "Verified against the original Iteration 1 artifact fingerprints"}
    write_json(receipt, evidence)
    return evidence


def ready_run(root: Path):
    restore_archive_paths(root, strict=False)
    return prepare_fusion_run(root)


def execute_workflow(root: Path, *, retrain=False, workers=1, reproduction_directory: Path | None = None):
    output = root / MAIN_OUTPUT
    run = ready_run(root)
    if retrain:
        reproduced = reproduce_evaluation(run, reproduction_directory or output / "reproduction", workers)
        verify_reproduction(run, reproduced, output / "validation/reproduction.json")
    evaluation = verify_evaluation(run, output)
    with threadpool_limits(limits=1):
        deployment = export_deployment(root, run, evaluation.fit_records, output / "models")
    return evaluation, deployment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="Reproduce the authorised Iteration 3 fits in a new tree.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reproduction-directory", type=Path)
    parser.add_argument("--predict", type=Path, help="Input CSV of extracted scene sensor features for future participants.")
    parser.add_argument("--arm", choices=("E01", "E02"), default="E02")
    parser.add_argument("--prediction-output", type=Path)
    args = parser.parse_args()
    if (args.predict is None) != (args.prediction_output is None):
        parser.error("Supply both --predict and --prediction-output for inference.")
    root = Path.cwd()
    if args.predict:
        model = load_empathy_model(root / MAIN_OUTPUT / "models" / f"{args.arm}.joblib")
        prediction = model.predict(pd.read_csv(args.predict))
        write_csv(args.prediction_output, prediction)
    else:
        evaluation, _ = execute_workflow(root, retrain=args.retrain, workers=args.workers,
                                         reproduction_directory=args.reproduction_directory)
        print(evaluation.performance[["experiment", *METRICS]].to_string(index=False))
        print(evaluation.intervals.to_string(index=False))


if __name__ == "__main__":
    main()
