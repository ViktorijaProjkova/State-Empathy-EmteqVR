"""Audit and report the two matched multimodal fusion results and historical comparisons."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .feature_selection_stability import _verified_record
from .io import fingerprint, read_json, write_csv, write_json
from .joint_reporting import _performance_row
from .matched_comparison import verify_target_match
from .multimodal_fusion_optimisation import ARCHITECTURES, DEFINITION, EARLY_PHASE, EARLY_STEM, NOTEBOOKS, PHASE, STEM
from .multimodal_stacking import source_manifest
from .splits import load_split_manifest
from .training import verify_predictions
from .valence_aware_optimisation import PHASE as AWARE_PHASE, STEM as AWARE_STEM, select_pipeline
from .valence_aware_reporting import AwareReport, _paired_bootstrap, _plot_report
from .valence_integration import PREDICTED_VALENCE


def _fold_table(directory: Path, config: dict, records: list[dict], shared: list[dict], *,
                architectures=ARCHITECTURES, persist_tables=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = {row["candidate_id"]: row for row in config["candidates"]}
    selected, scores = [], []
    for fold, producers in zip(records, shared, strict=True):
        if (fold["outer_fold"] != producers["outer_fold"] or
                fold["shared_modality_provenance_sha256"] != fingerprint(producers)):
            raise ValueError("The two arm results must refer to the same modality-score provenance.")
        planned = list(candidates)
        if [row["candidate_id"] for row in fold["trials"]] != planned:
            raise ValueError("Incomplete inner candidate panel.")
        best = select_pipeline(fold["trials"])
        choice = fold["selected_pipeline"]
        if choice != candidates[best["candidate_id"]] or fold["threshold_candidate"] != best["threshold_candidate"]:
            raise ValueError("The recorded winner differs from the grouped inner scores.")
        if (PREDICTED_VALENCE in fold["selected_features"]) != (config["experiment"] == "E02"):
            raise ValueError("The recorded input set disagrees with the arm.")
        if choice.get("meta_profile"):
            if producers["outer_combined_scores_sha256"][choice["meta_profile"]] != fold["shared_outer_modality_scores_sha256"]:
                raise ValueError("The selected combined scores differ from the verified shared scores.")
        elif choice["architecture"] != "M01":
            outer_scores = producers["outer_profiles"][choice["profile"]]["score_sha256"]
            if outer_scores[fold["outer_fold"]] != fold["shared_outer_modality_scores_sha256"]:
                raise ValueError("The selected modality scores do not match the shared outer fit.")
        selected.append({
            "outer_fold": fold["outer_fold"], "candidate_id": choice["candidate_id"], "architecture": choice["architecture"],
            "profile": choice.get("profile"), "model": choice["model"], "representation": choice["representation"],
            "balancing": choice["balancing"], "parameters": json.dumps(choice["parameters"]),
            "selected_features": json.dumps(fold["selected_features"]), "threshold_kind": fold["threshold_kind"],
            "native_threshold": fold["native_threshold"], "threshold_candidate": fold["threshold_candidate"],
            "outer_applied_threshold": fold["outer_applied_threshold"], "inner_balanced_accuracy": best["inner_balanced_accuracy"],
        })
        for trial in fold["trials"]:
            candidate = candidates[trial["candidate_id"]]
            cuts = config["threshold_search"]["svm_percentile_offset" if candidate["model"] == "rbf_svm" else "probability"]
            if [item["candidate"] for item in trial["threshold_scores"]] != cuts:
                raise ValueError("Incomplete decision-rule grid.")
            if persist_tables:
                scores.extend({
                    "outer_fold": fold["outer_fold"], "candidate_id": trial["candidate_id"],
                    "architecture": candidate["architecture"], "score_source": trial["score_source"],
                    "threshold_candidate": item["candidate"], "inner_balanced_accuracy": item["pooled_inner_balanced_accuracy"],
                    "chosen_trial_threshold": item["candidate"] == trial["threshold_candidate"],
                    "selected_pipeline": trial["candidate_id"] == best["candidate_id"],
                } for item in trial["threshold_scores"])
    table = pd.DataFrame(selected)
    counts = table["architecture"].value_counts().reindex(architectures, fill_value=0)
    freq = pd.DataFrame({"experiment": config["experiment"], "architecture": counts.index,
                         "label": [architectures[label] for label in counts.index], "folds": counts.to_numpy()})
    if persist_tables:
        write_csv(directory / "tables/selected_pipelines.csv", table)
        write_csv(directory / "tables/inner_trial_scores.csv", pd.DataFrame(scores))
        write_csv(directory / "tables/architecture_frequencies.csv", freq)
    return table, freq


def _audit_shared(folds, blocks) -> dict:
    if len(blocks) != len(folds):
        raise ValueError("Incomplete shared stacking provenance.")
    inner_total = outer_total = 0
    for fold, block in zip(folds, blocks, strict=True):
        expected = source_manifest(fold)
        for field, value in expected.items():
            if fingerprint(block[field]) != fingerprint(value):
                raise ValueError(f"Stored {field} differs from the verified participant assignments.")
        if block["outer_fold"] != fold.outer.name:
            raise ValueError("Unexpected stacking fold order.")
        for profile in block["inner_profiles"].values():
            if set(profile["score_sha256"]) != {inner.name for inner in fold.inner} or profile["fit_count"] != 75:
                raise ValueError("Expected 15 disjoint base producers for each of the five modalities.")
            inner_total += profile["fit_count"]
        for profile in block["outer_profiles"].values():
            if set(profile["score_sha256"]) != {fold.outer.name} or profile["fit_count"] != 5:
                raise ValueError("The outer fit must reuse the five single-block producers.")
            outer_total += profile["fit_count"]
    return {"shared_inner_modality_fits": inner_total, "shared_outer_modality_fits": outer_total,
            "summed_matched_fold_seconds": sum(block["duration_seconds"] for block in blocks),
            "folds_with_base_fit_warnings": sum(any(profile["warnings"] for key in ("inner_profiles", "outer_profiles")
                                                    for profile in block[key].values()) for block in blocks)}


def save_fusion_report(root: Path) -> AwareReport:
    dataset = root / "data/state_empathy_dataset.csv"
    frame = pd.read_csv(dataset, usecols=[*KEYS, TARGET])
    dataset_hash = file_sha256(dataset)
    baseline = yaml.safe_load((root / "configs/baseline_experiments.yaml").read_text(encoding="utf-8"))
    split_file = root / baseline["validation"]["split_manifest"]
    split_hash = file_sha256(split_file)
    folds = load_split_manifest(split_file, frame, dataset_hash)
    cohort = by_scene_key(frame)
    truth = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    groups, people = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)
    if len(cohort) != 384 or len(people) != 96 or np.bincount(truth).tolist() != [100, 284]:
        raise ValueError("Expected the intact 96-participant midpoint cohort.")
    shared_path = root / "outputs" / NOTEBOOKS["E01"] / PHASE / "metadata/stacking_provenance.json"
    shared_hash = file_sha256(shared_path)
    shared = read_json(shared_path)["folds"]
    compute = _audit_shared(folds, shared)
    configs, prediction_tables, lineage, modes = {}, {}, {}, {}
    performance_rows, frequency_tables = [], []
    for arm, notebook in NOTEBOOKS.items():
        output = root / "outputs" / notebook
        directory = output / PHASE
        paths, config, record = _verified_record(directory, STEM)
        if record["shared_modality_provenance_sha256"] != shared_hash:
            raise ValueError(f"The {arm} completion record does not match the shared modality scores.")
        ref = config["plan"].get("historical_reference", {"representation": "FS01", "model": "logistic"})
        initial_id = f"T02-A_{ref['representation']}{'-V' if arm == 'E02' else ''}_{ref['model']}"
        history = (
            (0, output / "experiments/initial_experiments" / arm, initial_id),
            (1, output / EARLY_PHASE, EARLY_STEM), (2, output / AWARE_PHASE, AWARE_STEM),
        )
        lineage[arm] = {}
        for iteration, archive, stem in history:
            _, historical, old = _verified_record(archive, stem)
            provenance = historical if iteration == 0 else historical["data_provenance"]
            if (provenance["dataset_sha256"], provenance["split_sha256"]) != (dataset_hash, split_hash):
                raise ValueError(f"Different historical cohort in Iteration {iteration} {arm}.")
            if arm == "E02" and any(config["data_provenance"][key] != provenance[key]
                                   for key in ("valence_artifact_sha256", "valence_prediction_sha256")):
                raise ValueError("The frozen Valence hashes differ across iterations.")
            if iteration == 1 and (old["configuration_fingerprint"] != config["iteration_1_configuration_fingerprint"] or
                                   old["artifact_sha256"]["training_metadata"] != config["iteration_1_training_metadata_sha256"]):
                raise ValueError("Iteration 1 reused summaries have a different fingerprint.")
            label = f"Iteration {iteration} {arm}" if iteration else f"Initial {arm}"
            performance_rows.append({"iteration": iteration, **_performance_row(label, arm, "historical", old, stem)})
            lineage[arm][str(iteration)] = old["configuration_fingerprint"]
        provenance = config["data_provenance"]
        if (config["experiment"], config["target_boundary"], provenance["dataset_sha256"], provenance["split_sha256"]) != (
            arm, 2.0, dataset_hash, split_hash,
        ):
            raise ValueError(f"Different cohort metadata for primary {arm}.")
        pred = pd.read_csv(paths["predictions"], float_precision="round_trip")
        verify_predictions(frame, pred, folds)
        fit = read_json(paths["training_metadata"])["folds"]
        verify_target_match(output / EARLY_PHASE, EARLY_STEM, pred, fit)
        ordered = by_scene_key(pred)
        np.testing.assert_array_equal(ordered["encoded_target"], truth)
        if evaluate("binary", truth, ordered["prediction"].to_numpy(), DEFINITION.classes,
                    ordered["roc_score"].to_numpy()) != record["metrics"]:
            raise ValueError(f"The verified {arm} held-out predictions do not reproduce its metrics.")
        selected, frequencies = _fold_table(directory, config, fit, shared)
        counts = selected["candidate_id"].value_counts()
        modes[arm] = {"folds": int(counts.max()), "pipelines": [
            row for row in config["candidates"] if row["candidate_id"] in counts[counts.eq(counts.max())].index]}
        frequency_tables.append(frequencies)
        configs[arm], prediction_tables[arm] = config, ordered
        performance_rows.append({"iteration": 3, **_performance_row(f"Iteration 3 {arm}", arm, PHASE, record, STEM)})
        lineage[arm]["3"] = record["configuration_fingerprint"]
        compute[arm] = {"new_inner_final_classifier_fits": record["inner_model_fits"],
                        "reused_early_fusion_inner_fits": config["early_candidate_inner_fits_reused_per_arm"],
                        "outer_refits": record["outer_refits"], "folds_with_fit_warnings": record["folds_with_fit_warnings"]}
    if configs["E01"]["candidates"] != configs["E02"]["candidates"]:
        raise ValueError("The two arms did not receive the same pipeline budget.")
    plan = configs["E01"]["plan"]
    performance = pd.DataFrame(performance_rows).sort_values(["iteration", "experiment"]).reset_index(drop=True)
    frequency = pd.concat(frequency_tables, ignore_index=True)
    directory = root / "outputs/09_results_analysis" / PHASE
    write_csv(directory / "tables/final_performance.csv", performance)
    write_csv(directory / "tables/architecture_frequencies.csv", frequency)
    ci = _paired_bootstrap(truth, groups, prediction_tables["E01"]["prediction"].to_numpy(),
                          prediction_tables["E02"]["prediction"].to_numpy(), len(people),
                          plan["bootstrap_draws"], plan["random_seed"])
    ci["contrast"] = "Iteration 3 E02 minus E01"
    write_csv(directory / "tables/paired_participant_bootstrap.csv", pd.DataFrame([ci]))
    bas = performance.pivot(index="experiment", columns="iteration", values="balanced_accuracy")
    np.testing.assert_allclose(ci["difference_pp"], 100 * (bas[3]["E02"] - bas[3]["E01"]), atol=1e-12, rtol=0)
    goal = plan["balanced_accuracy_goal"]
    summary = {
        "target": "T02-A", "target_boundary": 2.0, "observations": len(cohort), "participants": len(people),
        "class_counts": dict(zip(DEFINITION.classes, np.bincount(truth).tolist())),
        "dataset_sha256": dataset_hash, "split_sha256": split_hash, "shared_modality_provenance_sha256": shared_hash,
        "valence_artifact_sha256": configs["E02"]["data_provenance"]["valence_artifact_sha256"],
        "valence_prediction_sha256": configs["E02"]["data_provenance"]["valence_prediction_sha256"],
        "balanced_accuracy_change_from_prior_pp": {f"iteration_{i}": (100 * (bas[3] - bas[i])).to_dict() for i in (0, 1, 2)},
        "e02_minus_strongest_historical_e01_pp": 100 * (bas[3]["E02"] - bas.loc["E01", [0, 1, 2]].max()),
        "balanced_accuracy_goal": goal, "distance_from_goal_pp": (100 * (goal - bas[3])).to_dict(),
        "goal_reached": bas[3].ge(goal).to_dict(), "comparison": ci, "compute": compute, "lineage": lineage,
        "most_frequent_pipeline_by_arm": modes, "architecture_frequencies": frequency.to_dict(orient="records"),
        "scope": "Exploratory repeated cohort. Bootstrap conditions on the saved predictions without refitting.",
        "performance": performance.to_dict(orient="records"),
    }
    write_json(directory / "summary.json", summary)
    figures = _plot_report(directory, performance, prediction_tables, goal, iteration=3)
    return AwareReport(performance, summary, frequency, figures)
