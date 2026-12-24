"""Verify and summarise the matched selective stacking predictions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .feature_selection_stability import (_valid_draws, _verified_record, bootstrap_metrics, participant_weights)
from .io import fingerprint, read_json, write_csv, write_json
from .joint_optimisation import DEFINITION, NOTEBOOKS
from .joint_reporting import _performance_row
from .multimodal_stacking import source_manifest
from .selective_multimodal_optimisation import MODALITIES, PHASE, SCORE_TYPES, STEM
from .splits import load_split_manifest
from .training import verify_predictions
from .valence_aware_optimisation import select_pipeline
from .valence_integration import PREDICTED_VALENCE

METRICS = ("balanced_accuracy", "low_recall", "high_recall", "macro_f1", "accuracy", "roc_auc")
VALENCE_HASH_KEYS = ("artifact_sha256", "prediction_sha256")


@dataclass(frozen=True)
class SelectiveReport:
    performance: pd.DataFrame
    history: pd.DataFrame
    intervals: pd.DataFrame
    confusion: pd.DataFrame
    selections: pd.DataFrame
    base_estimators: pd.DataFrame
    summary: dict


def _intervals(predictions, truth, group, participants, plan):
    weights = participant_weights(participants, plan["bootstrap_draws"], plan["random_seed"])
    valid = _valid_draws(truth, group, weights)
    estimates = {}
    for arm, table in predictions.items():
        pred = table["prediction"].to_numpy()
        pooled = bootstrap_metrics(truth, pred, table["roc_score"].to_numpy(), group, weights, valid)[valid]
        counts = np.zeros((participants, 4), dtype=np.int64)
        np.add.at(counts, (group, 2 * truth + pred), 1)
        tn, fp, fn, tp = (weights[valid] @ counts).T
        estimates[arm] = np.column_stack((pooled[:, 0], tn / (tn + fp), tp / (tp + fn), pooled[:, 2],
                                         (tn + tp) / (tn + tp + fp + fn), pooled[:, 1]))
    difference = 100 * (estimates["E02"] - estimates["E01"])
    lower, upper = np.quantile(difference[1:], [.025, .975], axis=0)
    return pd.DataFrame({
        "metric": METRICS, "difference_pp": difference[0], "ci_lower_pp": lower, "ci_upper_pp": upper,
        "valid_bootstrap_draws": len(difference) - 1, "confidence_level": 0.95, "unit": "paired participant",
        "refit": False, "seed": plan["random_seed"],
    })


def _audit_producers(fold, trace, plan, needs_ridge):
    if trace["outer_fold"] != fold.outer.name or any(
        fingerprint(trace[key]) != fingerprint(value) for key, value in source_manifest(fold).items()
    ):
        raise ValueError("Saved modality producers differ from the verified Iteration 3 split construction.")
    for name, details in trace["base_selection"].items():
        producer = trace["producers"][name]
        training_blocks = [split for split in fold.inner if split.name in details["training_blocks"]]
        people = {person for split in training_blocks for person in split.held_out}
        if people != set(producer["train"]) or people & set(producer["held_out"]):
            raise ValueError("Base-model selection used an invalid set of saved participant blocks.")
        for held_block in training_blocks:
            local_fit = people - set(held_block.held_out)
            if local_fit & (set(held_block.held_out) | set(producer["held_out"]) | set(fold.outer.held_out)):
                raise ValueError("A base validation fit could use an excluded participant.")
        decisions = details.get("classification", {})
        if "classification" in details and set(decisions) != set(MODALITIES):
            raise ValueError("The base-model panel must cover all five modalities.")
        for decision in decisions.values():
            scores = decision["validation_balanced_accuracy"]
            if set(scores) != set(plan["base_candidates"]):
                raise ValueError("The modality estimator did not compare the full prespecified panel.")
            best = next(candidate for candidate in plan["base_candidates"] if max(scores.values()) - scores[candidate] <= 1e-12)
            if decision["selected"] != best:
                raise ValueError("The saved base-model choice does not reproduce from grouped validation.")
    if needs_ridge != any("ridge" in roles for roles in trace["sensor_score_sha256"].values()):
        raise ValueError("Ridge score provenance disagrees with the verified target availability.")
    for split in fold.inner:
        expected = {"classification", "ridge"} if needs_ridge else {"classification"}
        if set(trace["sensor_score_sha256"][split.name]) != expected:
            raise ValueError("Incomplete shared inner meta-features.")


def _audit_arm(arm, folds, fit, traces, candidates):
    selected, base = [], []
    for fold, row, trace in zip(folds, fit, traces, strict=True):
        if row["outer_fold"] != fold.outer.name or row["shared_modality_provenance_sha256"] != fingerprint(trace):
            raise ValueError("Arm metadata does not match the common fold provenance.")
        trials = row["trials"]
        if [trial["candidate_id"] for trial in trials] != [candidate["candidate_id"] for candidate in candidates]:
            raise ValueError("An arm did not evaluate the complete candidate panel.")
        for trial, candidate in zip(trials, candidates, strict=True):
            modes = SCORE_TYPES[candidate["score_mode"]]
            expected = {split.name: {mode: trace["sensor_score_sha256"][split.name][mode] for mode in modes}
                        for split in fold.inner}
            if trial["sensor_score_sha256"] != expected:
                raise ValueError("The arms did not receive identical inner modality-score banks.")
        best = select_pipeline(trials)
        winner = candidates[best["candidate_id"] - 1]
        if (winner != row["selected_pipeline"] or best["threshold_candidate"] != row["threshold_candidate"]
                or best["inner_balanced_accuracy"] != row["selected_inner_balanced_accuracy"]):
            raise ValueError("Saved selection does not reproduce using inner balanced accuracy.")
        modes = SCORE_TYPES[winner["score_mode"]]
        features = [f"{name}_{mode}_score" for mode in modes for name in winner["modalities"]]
        if arm == "E02":
            features.append(PREDICTED_VALENCE)
        expected = {mode: trace["sensor_score_sha256"][fold.outer.name][mode] for mode in modes}
        if row["selected_features"] != features or row["shared_outer_modality_scores_sha256"] != expected:
            raise ValueError("The selected outer classifier does not match the frozen input roles.")
        selected.append({
            "experiment": arm, "outer_fold": fold.outer.name, "candidate_id": winner["candidate_id"],
            "score_mode": winner["score_mode"], "subset": winner["subset"], "fusion_model": winner["model"],
            "fusion_parameters": winner["parameters"], "balancing": winner["balancing"],
            "threshold_candidate": row["threshold_candidate"], "native_threshold": row["native_threshold"],
            "inner_balanced_accuracy": row["selected_inner_balanced_accuracy"],
        })
        for modality in winner["modalities"]:
            for mode in modes:
                producer = trace["base_selection"][fold.outer.name][mode]
                base.append({"experiment": arm, "outer_fold": fold.outer.name, "modality": modality,
                             "score_mode": mode, "base_candidate": producer[modality]["selected"]
                             if mode == "classification" else "ridge"})
    return pd.DataFrame(selected), pd.DataFrame(base)


def save_selective_report(root: Path) -> SelectiveReport:
    output = root / "outputs"
    source = root / "data/state_empathy_dataset.csv"
    frame = pd.read_csv(source, usecols=[*KEYS, TARGET])
    keyed = by_scene_key(frame)
    digest = file_sha256(source)
    baseline = yaml.safe_load((root / "configs/baseline_experiments.yaml").read_text())
    splits_path = root / baseline["validation"]["split_manifest"]
    folds = load_split_manifest(splits_path, frame, digest)
    truth = DEFINITION.encode(keyed[TARGET]).cat.codes.to_numpy()
    groups, people = pd.factorize(keyed.index.get_level_values(KEYS[0]))
    trace_path = output / NOTEBOOKS["E01"] / PHASE / "metadata/stacking_provenance.json"
    traces = read_json(trace_path)["folds"]
    trace_hash = file_sha256(trace_path)
    predictions, configs, records, selections, bases, performance, matrices = {}, {}, {}, [], [], [], []
    audit = read_json(output / NOTEBOOKS["E02"] / "metadata/valence_integration/valence_audit.json")
    for arm, notebook in NOTEBOOKS.items():
        paths, config, record = _verified_record(output / notebook / PHASE, STEM)
        provenance = config["data_provenance"]
        if (config["experiment"], provenance["dataset_sha256"], provenance["split_sha256"],
            config["target_boundary"], record["shared_modality_provenance_sha256"]) != (
            arm, digest, file_sha256(splits_path), 2.0, trace_hash
        ):
            raise ValueError(f"Saved selective results have different input provenance for {arm}.")
        if arm == "E02" and any(provenance[f"valence_{key}"] != audit[key] for key in VALENCE_HASH_KEYS):
            raise ValueError("The saved Valence inputs differ from the audited binary export.")
        pred = pd.read_csv(paths["predictions"], float_precision="round_trip")
        verify_predictions(frame, pred, folds)
        pred = by_scene_key(pred)
        np.testing.assert_array_equal(pred["encoded_target"], truth)
        metrics = evaluate("binary", truth, pred["prediction"].to_numpy(), DEFINITION.classes, pred["roc_score"].to_numpy())
        if record["metrics"] != metrics:
            raise ValueError(f"Saved predictions do not reproduce {arm}'s metrics.")
        fit = read_json(paths["training_metadata"])["folds"]
        selected, base = _audit_arm(arm, folds, fit, traces, config["candidates"])
        selections.append(selected)
        bases.append(base)
        performance.append(_performance_row(f"Selective stacking {arm}", arm, PHASE, record, STEM))
        matrices.extend({"experiment": arm, "observed": actual, "predicted": predicted,
                         "count": metrics["confusion_matrix"][i][j]}
                        for i, actual in enumerate(DEFINITION.classes) for j, predicted in enumerate(DEFINITION.classes))
        predictions[arm], configs[arm], records[arm] = pred, config, record

    config = configs["E01"]
    if any(config[key] != configs["E02"][key] for key in ("candidates", "plan", "modalities", "exact_target")):
        raise ValueError("The arms must receive an identical panel and target representation.")
    plan = config["plan"]
    for fold, trace in zip(folds, traces, strict=True):
        _audit_producers(fold, trace, plan, config["exact_target"]["included"])

    point = pd.DataFrame(performance)
    intervals = _intervals(predictions, truth, groups, len(people), plan)
    np.testing.assert_allclose(intervals["difference_pp"].to_numpy(), 100 * (
        point.loc[1, list(METRICS)] - point.loc[0, list(METRICS)]).to_numpy(dtype=float), atol=1e-12, rtol=0)
    archive = output / "09_results_analysis/transformer_foundation_optimisation/tables/final_performance.csv"
    history = pd.read_csv(archive, float_precision="round_trip")
    selected = pd.concat(selections, ignore_index=True)
    selection_counts = (
        selected.groupby(["experiment", "score_mode", "subset", "candidate_id", "fusion_model", "balancing"],
                         sort=False, as_index=False).size().rename(columns={"size": "folds"})
    )
    base = pd.concat(bases, ignore_index=True)
    base_counts = (base.groupby(["experiment", "modality", "score_mode", "base_candidate"], sort=False, as_index=False)
                   .size().rename(columns={"size": "folds"}))
    confusion = pd.DataFrame(matrices)
    comparison = point.set_index("experiment")["balanced_accuracy"]
    historical_ba = history.dropna(subset=["iteration"]).pivot(index="experiment", columns="iteration",
                                                               values="balanced_accuracy")
    summary = {
        "observations_per_arm": len(keyed), "participants": len(people),
        "class_counts": dict(zip(DEFINITION.classes, np.bincount(truth).tolist())),
        "historical_comparison_sha256": file_sha256(archive),
        "shared_modality_provenance_sha256": trace_hash,
        "frozen_valence": {key: audit[key] for key in VALENCE_HASH_KEYS},
        "exact_target": config["exact_target"],
        "balanced_accuracy_goal": plan["balanced_accuracy_goal"],
        "goal_reached": comparison.ge(plan["balanced_accuracy_goal"]).to_dict(),
        "change_from_historical_ba_pp": {str(int(i)): (100 * (comparison - historical_ba[i])).to_dict()
                                         for i in historical_ba},
        "max_historical_ba": historical_ba.max(axis=1).to_dict(),
        "compute": {
            "shared_base_fits": {mode: sum(trace["base_fit_counts"][mode] for trace in traces)
                                 for mode in ("classification", "ridge")},
            "folds_with_base_warnings": sum(bool(trace["base_warnings"]) for trace in traces),
            "fusion_inner_fits_per_arm": config["inner_fits_per_arm"],
            "fusion_threshold_options_per_arm_per_outer_fold": config["threshold_options_per_arm_per_outer_fold"],
            "fusion_outer_refits_per_arm": config["outer_refits_per_arm"],
            "fusion_folds_with_warnings": {arm: record["folds_with_fit_warnings"] for arm, record in records.items()},
            "summed_fold_seconds": sum(trace["duration_seconds"] for trace in traces),
        },
        "scope": "Repeated exploratory optimisation on one cohort. Paired intervals condition on the saved predictions.",
    }
    directory = output / "09_results_analysis" / PHASE
    for name, table in {
        "performance": point, "historical_comparison": history, "paired_participant_bootstrap": intervals,
        "confusion_matrices": confusion, "fold_selections": selected, "fusion_frequencies": selection_counts,
        "outer_base_frequencies": base_counts,
    }.items():
        write_csv(directory / "tables" / f"{name}.csv", table)
    write_json(directory / "summary.json", summary)
    return SelectiveReport(point, history, intervals, confusion, selection_counts, base_counts, summary)
