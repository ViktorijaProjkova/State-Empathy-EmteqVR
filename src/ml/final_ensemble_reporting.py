"""Verify Iteration 4 and report the primary comparison with all historical estimates."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ..plotting import MODEL_COMPARISON_COLORS, REFERENCE_LINE, new_figure, save_figure
from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .feature_selection_stability import _verified_record
from .final_ensemble_optimisation import ARCHITECTURES, FUSION_PHASE, FUSION_STEM, GLOBAL_FEATURE, NOTEBOOKS, PHASE, STEM
from .io import fingerprint, read_json, write_csv, write_json
from .joint_optimisation import DEFINITION, PHASE as JOINT_PHASE, STEM as JOINT_STEM
from .joint_reporting import _performance_row
from .matched_comparison import verify_target_match
from .multimodal_fusion_reporting import _audit_shared, _fold_table
from .splits import load_split_manifest
from .training import verify_predictions
from .valence_aware_optimisation import PHASE as AWARE_PHASE, STEM as AWARE_STEM
from .valence_aware_reporting import AwareReport, _paired_bootstrap, _plot_report
from .valence_integration import PREDICTED_VALENCE


def _audit_trace(folds, trace, historical):
    """Audit the reused modality scores and check equivalent provenance for global scores."""
    split_profiles = ("inner_profiles", "outer_profiles")
    modality_trace = [{**block, **{key: {name: profile for name, profile in block[key].items()
                                       if name not in ("FS01", "FS02")} for key in split_profiles}} for block in trace]
    counts = _audit_shared(folds, modality_trace)
    counts.update({"shared_inner_global_fits": 0, "shared_outer_global_fits": 0})
    for fold, block, old in zip(folds, trace, historical, strict=True):
        if set(block["inner_profiles"]) != set(old["inner_profiles"]) | {"FS01", "FS02"}:
            raise ValueError("Incomplete inner profile set in the final ensemble.")
        if any(block["inner_profiles"][profile] != info for profile, info in old["inner_profiles"].items()):
            raise ValueError("Existing modality-score hashes differ from the reconstructed matrices.")
        for level, required, count in (("inner", {split.name for split in fold.inner}, 15),
                                       ("outer", {fold.outer.name}, 1)):
            for rep in ("FS01", "FS02"):
                profile = block[f"{level}_profiles"].get(rep)
                if profile is None and level == "outer":
                    continue
                if profile is None or profile["modalities"] != ["global"] or set(profile["score_sha256"]) != required:
                    raise ValueError("Invalid nested global score coverage.")
                if profile["fit_count"] != count:
                    raise ValueError("Invalid number of new global base fits.")
                counts[f"shared_{level}_global_fits"] += count
        for profile, combined_hash in block["outer_combined_scores_sha256"].items():
            modality = profile.removesuffix("_with_global")
            scores = block["outer_profiles"][modality]
            rep = scores["profile"]["representation"]
            expected = fingerprint({"global": block["outer_profiles"][rep]["score_sha256"][fold.outer.name],
                                    "modalities": scores["score_sha256"][fold.outer.name]})
            if combined_hash != expected:
                raise ValueError("Unmatched global and modality score provenance.")
    counts["folds_with_base_fit_warnings"] = sum(any(profile["warnings"] for key in split_profiles
                                                    for profile in block[key].values()) for block in trace)
    return counts


def _comparison_figure(directory: Path, interval: dict) -> Path:
    observed = interval["difference_pp"]
    low, high = interval["ci_lower_pp"], interval["ci_upper_pp"]
    figure, axis = new_figure("Paired difference in balanced accuracy", kind="horizontal")
    axis.axvline(0, **REFERENCE_LINE)
    axis.hlines(0, low, high, color=MODEL_COMPARISON_COLORS["E02"], linewidth=2)
    axis.vlines([low, high], -.055, .055, color=MODEL_COMPARISON_COLORS["E02"], linewidth=1.8)
    axis.scatter(observed, 0, color=MODEL_COMPARISON_COLORS["E02"], marker="D", s=62, zorder=3)
    axis.annotate(f"{observed:+.2f} pp (95% CI {low:+.2f} to {high:+.2f})", (observed, 0), xytext=(0, 18),
                  textcoords="offset points", ha="center", va="bottom")
    axis.set(xlabel="E02 minus E01 (percentage points)", yticks=[], ylim=(-.35, .35),
             xlim=(min(low, 0, observed) - 2.5, max(high, 0, observed) + 2.5))
    name = "figure_05_paired_balanced_accuracy_difference"
    save_figure(figure, directory / "figures", name)
    plt.close(figure)
    return directory / "figures" / f"{name}.png"


def save_ensemble_report(root: Path) -> AwareReport:
    dataset = root / "data/state_empathy_dataset.csv"
    dataset_hash = file_sha256(dataset)
    frame = pd.read_csv(dataset, usecols=[*KEYS, TARGET])
    plan = yaml.safe_load((root / "configs/baseline_experiments.yaml").read_text(encoding="utf-8"))
    splits = root / plan["validation"]["split_manifest"]
    split_hash = file_sha256(splits)
    folds = load_split_manifest(splits, frame, dataset_hash)
    cohort = by_scene_key(frame)
    target = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    people, identifiers = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)
    if (len(cohort), len(identifiers), np.bincount(target).tolist()) != (384, 96, [100, 284]):
        raise ValueError("Expected the intact midpoint cohort of 384 scenes.")
    e01 = root / "outputs" / NOTEBOOKS["E01"]
    trace_file = e01 / PHASE / "metadata/stacking_provenance.json"
    trace_hash = file_sha256(trace_file)
    trace = read_json(trace_file)["folds"]
    old_trace_file = e01 / FUSION_PHASE / "metadata/stacking_provenance.json"
    old_hash = file_sha256(old_trace_file)
    compute = _audit_trace(folds, trace, read_json(old_trace_file)["folds"])
    configs, predictions, lineage, modes = {}, {}, {}, {}
    results, frequencies, pipeline_counts = [], [], []
    for arm, notebook in NOTEBOOKS.items():
        output = root / "outputs" / notebook
        directory = output / PHASE
        paths, config, result = _verified_record(directory, STEM)
        if result["shared_modality_provenance_sha256"] != trace_hash or config["iteration_3_shared_provenance_sha256"] != old_hash:
            raise ValueError("Shared modality provenance does not match the fit records.")
        provenance = config["data_provenance"]
        if (config["experiment"], config["target_boundary"], provenance["dataset_sha256"], provenance["split_sha256"]) != (
            arm, 2.0, dataset_hash, split_hash,
        ):
            raise ValueError(f"Unexpected final evaluation inputs for {arm}.")
        first = f"T02-A_FS01{'-V' if arm == 'E02' else ''}_logistic"
        history = ((0, output / "experiments/initial_experiments" / arm, first),
                   (1, output / JOINT_PHASE, JOINT_STEM), (2, output / AWARE_PHASE, AWARE_STEM),
                   (3, output / FUSION_PHASE, FUSION_STEM))
        lineage[arm] = {}
        for iteration, archive, identifier in history:
            _, historical, old = _verified_record(archive, identifier)
            source = historical if iteration == 0 else historical["data_provenance"]
            if (source["dataset_sha256"], source["split_sha256"]) != (dataset_hash, split_hash):
                raise ValueError(f"The historical {arm} estimate uses a different cohort.")
            if arm == "E02" and any(source[key] != provenance[key] for key in (
                "valence_artifact_sha256", "valence_prediction_sha256",
            )):
                raise ValueError("The frozen Valence data differ across iterations.")
            if iteration == 3 and (old["configuration_fingerprint"], old["artifact_sha256"]["training_metadata"]) != (
                config["iteration_3_configuration_fingerprint"], config["iteration_3_training_metadata_sha256"],
            ):
                raise ValueError("The reused Iteration 3 summaries differ from their frozen fingerprints.")
            label = f"Iteration {iteration} {arm}" if iteration else f"Initial {arm}"
            results.append({"iteration": iteration, **_performance_row(label, arm, "historical", old, identifier)})
            lineage[arm][str(iteration)] = old["configuration_fingerprint"]
        pred = pd.read_csv(paths["predictions"], float_precision="round_trip")
        verify_predictions(frame, pred, folds)
        records = read_json(paths["training_metadata"])["folds"]
        verify_target_match(output / FUSION_PHASE, FUSION_STEM, pred, records)
        ordered = by_scene_key(pred)
        np.testing.assert_array_equal(ordered["encoded_target"], target)
        metrics = evaluate("binary", target, ordered["prediction"].to_numpy(), DEFINITION.classes, ordered["roc_score"].to_numpy())
        if metrics != result["metrics"]:
            raise ValueError(f"The two saved evaluation artifacts for {arm} disagree.")
        for row in records:
            if row["selected_pipeline"]["architecture"] == "M04":
                sensor_scores = [name for name in row["selected_features"] if name != PREDICTED_VALENCE]
                if len(sensor_scores) != 6 or sensor_scores[0] != GLOBAL_FEATURE or not all(
                    name.endswith("_empathy_score") for name in sensor_scores
                ):
                    raise ValueError("M04 must use exactly the six Empathy scores as sensor-derived inputs.")
        selected, frequency = _fold_table(directory, config, records, trace, architectures=ARCHITECTURES)
        frequencies.append(frequency)
        counts = selected["candidate_id"].value_counts()
        table = pd.DataFrame({"experiment": arm, "candidate_id": [row["candidate_id"] for row in config["candidates"]],
                              "architecture": [row["architecture"] for row in config["candidates"]],
                              "pipeline": [json.dumps(row) for row in config["candidates"]],
                              "folds": [int(counts.get(row["candidate_id"], 0)) for row in config["candidates"]]})
        write_csv(directory / "tables/pipeline_frequencies.csv", table)
        pipeline_counts.append(table)
        modes[arm] = {"folds": int(counts.max()), "pipelines": [row for row in config["candidates"]
                                                               if row["candidate_id"] in counts[counts.eq(counts.max())].index]}
        results.append({"iteration": 4, **_performance_row(f"Iteration 4 {arm}", arm, PHASE, result, STEM)})
        lineage[arm]["4"] = result["configuration_fingerprint"]
        configs[arm], predictions[arm] = config, ordered
        compute[arm] = {"new_inner_fusion_fits": result["inner_model_fits"], "outer_refits": result["outer_refits"],
                        "reused_inner_fit_summaries": config["archived_inner_fits_reused_per_arm"],
                        "folds_with_fit_warnings": result["folds_with_fit_warnings"]}
    if configs["E01"]["candidate_space_sha256"] != configs["E02"]["candidate_space_sha256"]:
        raise ValueError("Final candidate budgets differ between arms.")
    plan = configs["E01"]["plan"]
    directory = root / "outputs/09_results_analysis" / PHASE
    performance = pd.DataFrame(results).sort_values(["iteration", "experiment"]).reset_index(drop=True)
    frequency = pd.concat(frequencies, ignore_index=True)
    write_csv(directory / "tables/final_performance.csv", performance)
    write_csv(directory / "tables/architecture_frequencies.csv", frequency)
    write_csv(directory / "tables/pipeline_frequencies.csv", pd.concat(pipeline_counts, ignore_index=True))
    interval = _paired_bootstrap(target, people, predictions["E01"]["prediction"].to_numpy(),
                                 predictions["E02"]["prediction"].to_numpy(), len(identifiers),
                                 plan["bootstrap_draws"], plan["random_seed"])
    interval["contrast"] = "Iteration 4 E02 minus E01"
    write_csv(directory / "tables/paired_participant_bootstrap.csv", pd.DataFrame([interval]))
    balanced = performance.pivot(index="experiment", columns="iteration", values="balanced_accuracy")
    np.testing.assert_allclose(interval["difference_pp"], 100 * (balanced[4]["E02"] - balanced[4]["E01"]), atol=1e-12, rtol=0)
    goal = plan["balanced_accuracy_goal"]
    sensor_reference = balanced.loc["E01", [0, 1, 2, 3]].max()
    summary = {
        "target": "T02-A", "target_boundary": 2.0, "observations": len(cohort), "participants": len(identifiers),
        "class_counts": dict(zip(DEFINITION.classes, np.bincount(target).tolist())),
        "dataset_sha256": dataset_hash, "split_sha256": split_hash, "lineage": lineage,
        "shared_modality_provenance_sha256": trace_hash,
        "valence_artifact_sha256": configs["E02"]["data_provenance"]["valence_artifact_sha256"],
        "valence_prediction_sha256": configs["E02"]["data_provenance"]["valence_prediction_sha256"],
        "balanced_accuracy_goal": goal, "goal_reached": balanced[4].ge(goal).to_dict(),
        "distance_from_goal_pp": (100 * (goal - balanced[4])).to_dict(),
        "change_from_iteration_3_pp": (100 * (balanced[4] - balanced[3])).to_dict(),
        "strongest_historical_e01": float(sensor_reference),
        "difference_from_strongest_historical_e01_pp": (100 * (balanced[4] - sensor_reference)).to_dict(),
        "comparison": interval, "compute": compute, "most_frequent_pipeline_by_arm": modes,
        "architecture_frequencies": frequency.to_dict(orient="records"),
        "performance": performance.to_dict(orient="records"),
        "scope": "Exploratory repeated cohort. The paired interval conditions on the saved predictions without refitting.",
    }
    write_json(directory / "summary.json", summary)
    figures = _plot_report(directory, performance, predictions, goal, iteration=4, goal_legend_location="upper right")
    figures.append(_comparison_figure(directory, interval))
    return AwareReport(performance, summary, frequency, figures)
