"""Report nested-selected and exploratory family results with identical held-out scenes."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ..plotting import INK, MODEL_COMPARISON_COLORS, REFERENCE_LINE, new_figure, save_figure, use_plot_style
from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .feature_selection_stability import _verified_record
from .final_ensemble_optimisation import PHASE as ENSEMBLE_PHASE, STEM as ENSEMBLE_STEM
from .io import fingerprint, read_json, write_csv, write_json
from .joint_optimisation import DEFINITION, PHASE as JOINT_PHASE, STEM as JOINT_STEM
from .joint_reporting import _performance_row
from .matched_comparison import verify_target_match
from .multimodal_fusion_optimisation import PHASE as FUSION_PHASE, STEM as FUSION_STEM
from .multimodal_stacking import source_manifest
from .splits import load_split_manifest
from .training import verify_predictions
from .transformer_foundation_optimisation import FAMILIES, NOTEBOOKS, PHASE, PRIMARY
from .valence_aware_optimisation import PHASE as AWARE_PHASE, STEM as AWARE_STEM, select_pipeline
from .valence_aware_reporting import AwareReport, _paired_bootstrap, _plot_report
from .valence_integration import PREDICTED_VALENCE

PHASE_LABEL = "Transformer phase"


def _audit_selection(fit, candidates, folds, arm):
    """Confirm grouped epoch, pipeline, threshold and Valence provenance from the fit logs."""
    index = {candidate["candidate_id"]: candidate for candidate in candidates}
    rows, trials = [], []
    for outer, record in zip(folds, fit, strict=True):
        if record["outer_fold"] != outer.outer.name:
            raise ValueError("The recorded fold selection order does not match the split manifest.")
        if (PREDICTED_VALENCE in record["selected_features"]) != (arm == "E02"):
            raise ValueError("The saved classifier inputs disagree with the use of Valence.")
        if [row["candidate_id"] for row in record["trials"]] != list(index):
            raise ValueError("The complete predeclared trial panel must be evaluated in every fold.")
        selected = select_pipeline(record["trials"])
        candidate = index[selected["candidate_id"]]
        if candidate != record["selected_pipeline"] or selected["threshold_candidate"] != record["threshold_candidate"]:
            raise ValueError("The chosen pipeline and cut must reproduce the nested selection rule.")
        checks = [(candidate["family"], outer.outer, record["outer_fit"])]
        for trial in record["trials"]:
            checks.extend((trial["family"], part, detail) for part, detail in zip(outer.inner, trial["partitions"], strict=True))
            trials.extend({"outer_fold": outer.outer.name, "candidate_id": trial["candidate_id"], "family": trial["family"],
                           "threshold": point["candidate"], "inner_balanced_accuracy": point["pooled_inner_balanced_accuracy"],
                           "selected_threshold": point["candidate"] == trial["threshold_candidate"],
                           "selected_pipeline": trial["candidate_id"] == selected["candidate_id"]}
                          for point in trial["threshold_scores"])
        for family, part, detail in checks:
            if detail["split"] != part.name:
                raise ValueError("The score trace belongs to a different split.")
            if family in ("TFM03", "TFM04"):
                training = set(part.train)
                expected = next(block for block in outer.inner if set(block.held_out) < training)
                if detail["epoch_validation_block"] != expected.name or set(part.held_out).intersection(expected.held_out):
                    raise ValueError("Epoch selection used an invalid participant block.")
        rows.append({"outer_fold": outer.outer.name, "candidate_id": candidate["candidate_id"], "pipeline": candidate["id"],
                     "family": candidate["family"], "selected_parameters": json.dumps(candidate),
                     "selected_features": json.dumps(record["selected_features"]),
                     "inner_balanced_accuracy": selected["inner_balanced_accuracy"], "threshold": record["threshold_candidate"],
                     "native_threshold": record["native_threshold"],
                     "selected_epochs": record["outer_fit"].get("selected_epochs"),
                     "trainable_parameters": record["outer_fit"].get("trainable_parameters")})
    return pd.DataFrame(rows), pd.DataFrame(trials)


def _verify_shared_scores(fits, stacked, candidates, folds, trace, available):
    if "TFM02" not in available:
        return
    profiles = {row["candidate_id"]: row["profile"] for row in candidates if row["family"] == "TFM02"}
    for e01, e02, s01, s02, outer, audit in zip(fits["E01"], fits["E02"], stacked["E01"], stacked["E02"],
                                               folds, trace, strict=True):
        if any(fingerprint(audit[key]) != fingerprint(value) for key, value in source_manifest(outer).items()):
            raise ValueError("Stacked TabPFN producers differ from the nested participant assignments.")
        for a, b in zip(e01["trials"], e02["trials"], strict=True):
            if a["family"] != "TFM02":
                continue
            profile = profiles[a["candidate_id"]]
            score_trace = audit["profiles"][f"{profile}_inner"]["score_sha256"]
            for x, y in zip(a["partitions"], b["partitions"], strict=True):
                if not x["modality_scores_sha256"] == y["modality_scores_sha256"] == score_trace[x["split"]]:
                    raise ValueError("The two arms did not share the same modality scores.")
        for row in (s01, s02):
            profile = row["selected_pipeline"]["profile"]
            outer_digest = audit["profiles"][f"{profile}_outer"]["score_sha256"][outer.outer.name]
            if row["outer_fit"]["modality_scores_sha256"] != outer_digest:
                raise ValueError("A selected TFM02 model does not match the shared outer scores.")


def _family_figure(directory, family_table, availability, goal):
    use_plot_style()
    figure, axis = new_figure("Balanced accuracy by model family", kind="horizontal")
    axis.axvline(100 * goal, **REFERENCE_LINE, label=f"{goal:.0%} research goal")
    observed = family_table["balanced_accuracy"] * 100
    axis.set(yticks=np.arange(len(FAMILIES)), yticklabels=list(FAMILIES.values()), xlabel="Balanced accuracy (%)",
             xlim=(min(47, observed.min() - 3), max(100 * goal + 3, observed.max() + 4)), ylim=(len(FAMILIES) - .45, -.55))
    for i, family in enumerate(FAMILIES):
        if availability[family]["status"] != "ready":
            axis.text(.015, i, "Unavailable", transform=axis.get_yaxis_transform(), va="center", color=INK)
    for arm, marker, offset in (("E01", "o", -.12), ("E02", "D", .12)):
        subset = family_table.loc[family_table["experiment"].eq(arm)]
        values = 100 * subset["balanced_accuracy"]
        y = [list(FAMILIES).index(family) + offset for family in subset["family"]]
        axis.scatter(values, y, label=arm, marker=marker, s=45, color=MODEL_COMPARISON_COLORS[arm])
    axis.legend(loc="upper right")
    name = "figure_01_balanced_accuracy_by_family"
    save_figure(figure, directory / "figures", name)
    plt.close(figure)
    return directory / "figures" / f"{name}.png"


def save_tfm_report(root: Path) -> AwareReport:
    dataset = root / "data/state_empathy_dataset.csv"
    dataset_hash = file_sha256(dataset)
    frame = pd.read_csv(dataset, usecols=[*KEYS, TARGET])
    previous_plan = yaml.safe_load((root / "configs/baseline_experiments.yaml").read_text(encoding="utf-8"))
    split_file = root / previous_plan["validation"]["split_manifest"]
    split_hash = file_sha256(split_file)
    folds = load_split_manifest(split_file, frame, dataset_hash)
    cohort = by_scene_key(frame)
    truth = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    people, participants = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)
    if (len(cohort), len(participants), np.bincount(truth).tolist()) != (384, 96, [100, 284]):
        raise ValueError("The report requires all 384 scenes and both fixed classes.")
    shared = root / "outputs" / NOTEBOOKS["E01"] / PHASE / "metadata"
    smoke = read_json(shared / "smoke_test.json")
    available = [family for family in FAMILIES if smoke["families"][family]["status"] == "ready"]
    trace_hash = file_sha256(shared / "fold_provenance.json")
    trace = read_json(shared / "fold_provenance.json")["folds"]
    fit, stacked, predictions, lineage = {}, {}, {}, {}
    history_rows, family_rows, selections, frequency_rows = [], [], [], []
    comparison_sets, plan, valence_prov = {}, None, {}
    for arm, notebook in NOTEBOOKS.items():
        output = root / "outputs" / notebook
        directory = output / PHASE
        init_id = f"T02-A_FS01{'-V' if arm == 'E02' else ''}_logistic"
        historical = ((0, output / "experiments/initial_experiments" / arm, init_id),
                      (1, output / JOINT_PHASE, JOINT_STEM), (2, output / AWARE_PHASE, AWARE_STEM),
                      (3, output / FUSION_PHASE, FUSION_STEM), (4, output / ENSEMBLE_PHASE, ENSEMBLE_STEM))
        lineage[arm] = {}
        for iteration, archive, stem in historical:
            _, configuration, metrics = _verified_record(archive, stem)
            inputs = configuration if iteration == 0 else configuration["data_provenance"]
            if (inputs["dataset_sha256"], inputs["split_sha256"]) != (dataset_hash, split_hash):
                raise ValueError("A historical result belongs to another cohort.")
            if arm == "E02":
                hashes = {name: inputs[name] for name in ("valence_artifact_sha256", "valence_prediction_sha256")}
                if valence_prov and hashes != valence_prov:
                    raise ValueError("Historical Valence inputs are inconsistent.")
                valence_prov = hashes
            label = f"Initial {arm}" if iteration == 0 else f"Iteration {iteration} {arm}"
            history_rows.append({"iteration": iteration, **_performance_row(label, arm, "historical", metrics, stem)})
            lineage[arm][str(iteration)] = metrics["configuration_fingerprint"]
        family_predictions = {}
        for group in (*available, PRIMARY):
            paths, config, result = _verified_record(directory, group)
            inputs = config["data_provenance"]
            if (config["experiment"], config["families"], inputs["dataset_sha256"], inputs["split_sha256"]) != (
                arm, available, dataset_hash, split_hash,
            ) or result["shared_fold_provenance_sha256"] != trace_hash or config["smoke_sha256"] != fingerprint(smoke):
                raise ValueError("Completed fit fingerprint or frozen validation design differs.")
            if arm == "E02" and any(inputs[name] != value for name, value in valence_prov.items()):
                raise ValueError("Frozen Valence data differ from their historical checksums.")
            plan = config["plan"]
            pred = pd.read_csv(paths["predictions"], float_precision="round_trip")
            verify_predictions(frame, pred, folds)
            training = read_json(paths["training_metadata"])["folds"]
            verify_target_match(output / ENSEMBLE_PHASE, ENSEMBLE_STEM, pred, training)
            labels = by_scene_key(pred)
            np.testing.assert_array_equal(labels["encoded_target"], truth)
            metrics = evaluate("binary", truth, labels["prediction"].to_numpy(), DEFINITION.classes,
                               labels["roc_score"].to_numpy())
            if metrics != result["metrics"]:
                raise ValueError("The metrics do not reproduce the completed held-out predictions.")
            lineage[arm][group] = result["configuration_fingerprint"]
            if group != PRIMARY:
                if group == "TFM02":
                    stacked[arm] = training
                family_predictions[group] = labels
                family_rows.append({"family": group, "family_label": FAMILIES[group],
                                    **_performance_row(f"{group} {arm}", arm, "secondary", result, group)})
                continue
            fit[arm] = training
            predictions[arm] = labels
            rows, trials = _audit_selection(training, config["candidates"], folds, arm)
            for name, family_pred in family_predictions.items():
                selected_folds = rows.loc[rows["family"].eq(name), "outer_fold"]
                mask = labels["outer_fold"].isin(selected_folds)
                pd.testing.assert_frame_equal(labels[mask], family_pred[mask])
            write_csv(directory / "tables/selected_pipelines.csv", rows)
            write_csv(directory / "tables/inner_trial_scores.csv", trials)
            counts = rows["pipeline"].value_counts()
            selections.extend({"experiment": arm, "family": candidate["family"], "pipeline": candidate["id"],
                               "folds": int(counts.get(candidate["id"], 0))} for candidate in config["candidates"])
            frequencies = rows["family"].value_counts()
            frequency_rows.extend({"experiment": arm, "family": name, "family_label": title,
                                   "folds": int(frequencies.get(name, 0)), "status": smoke["families"][name]["status"]}
                                  for name, title in FAMILIES.items())
            comparison_sets[arm] = config["candidates"]
            history_rows.append({"iteration": 5, **_performance_row(f"{PHASE_LABEL} {arm}", arm, "primary", result, group)})
    if comparison_sets["E01"] != comparison_sets["E02"]:
        raise ValueError("The candidate budget must match across both primary arms.")
    _verify_shared_scores(fit, stacked, comparison_sets["E01"], folds, trace, available)
    history = pd.DataFrame(history_rows).sort_values(["iteration", "experiment"]).reset_index(drop=True)
    families = pd.DataFrame(family_rows).sort_values(["family", "experiment"]).reset_index(drop=True)
    frequencies = pd.DataFrame(frequency_rows)
    directory = root / "outputs/09_results_analysis" / PHASE
    historical_table = history.assign(family="", family_label="")
    write_csv(directory / "tables/final_performance.csv", pd.concat([historical_table, families], ignore_index=True))
    paired_families = families.pivot(index="family", columns="experiment", values="balanced_accuracy")
    paired_families["e02_minus_e01_pp"] = 100 * (paired_families["E02"] - paired_families["E01"])
    write_csv(directory / "tables/family_balanced_accuracy.csv", paired_families.reset_index())
    write_csv(directory / "tables/family_frequencies.csv", frequencies)
    write_csv(directory / "tables/pipeline_frequencies.csv", pd.DataFrame(selections))
    parameter_counts = [{"family": family, "experiment": row["arm"], "candidate": row["candidate"],
                         "trainable_parameters": row["trainable_parameters"]}
                        for family in ("TFM03", "TFM04") for row in smoke["families"][family].get("checks", [])]
    write_csv(directory / "tables/neural_parameter_counts.csv", pd.DataFrame(parameter_counts))
    ci = _paired_bootstrap(truth, people, predictions["E01"]["prediction"].to_numpy(), predictions["E02"]["prediction"].to_numpy(),
                          len(participants), plan["bootstrap_draws"], plan["random_seed"])
    ci["contrast"] = "Transformer phase E02 minus E01"
    write_csv(directory / "tables/paired_participant_bootstrap.csv", pd.DataFrame([ci]))
    values = history.pivot(index="experiment", columns="iteration", values="balanced_accuracy")
    max_e01 = values.loc["E01", [0, 1, 2, 3, 4]].max()
    max_e02 = values.loc["E02", [0, 1, 2, 3, 4]].max()
    np.testing.assert_allclose(ci["difference_pp"], 100 * (values[5]["E02"] - values[5]["E01"]), atol=1e-12, rtol=0)
    goal = plan["balanced_accuracy_goal"]
    summary = {"target": "T02-A", "target_boundary": 2.0, "participants": len(participants), "observations": len(cohort),
               "class_counts": dict(zip(DEFINITION.classes, np.bincount(truth).tolist())),
               "historical_e01": float(max_e01), "historical_e02": float(max_e02),
               "difference_from_historical_e01_pp": (100 * (values[5] - max_e01)).to_dict(),
               "difference_from_historical_e02_pp": (100 * (values[5] - max_e02)).to_dict(),
               "distance_from_goal_pp": (100 * (goal - values[5])).to_dict(), "comparison": ci,
               "candidate_count_per_arm": len(comparison_sets["E01"]), "completed_families": available,
               "smoke_test": smoke, "lineage": lineage, "fold_provenance_sha256": trace_hash,
               "summed_fold_seconds": sum(row["duration_seconds"] for row in trace),
               "dataset_sha256": dataset_hash, "split_sha256": split_hash, **valence_prov,
               "family_results": families.to_dict(orient="records"), "historical_and_primary": history.to_dict(orient="records")}
    write_json(directory / "summary.json", summary)
    first = _family_figure(directory, families, smoke["families"], goal)
    rest = _plot_report(directory, history, predictions, goal, iteration=5, first_figure_number=2, current_label=PHASE_LABEL,
                        goal_legend_location="upper right")
    return AwareReport(pd.concat([historical_table, families], ignore_index=True), summary, frequencies, [first, *rest])
