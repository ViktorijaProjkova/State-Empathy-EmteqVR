"""Retrospective diagnostics and paired evaluation for the Stage 3 refinement."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_curve

from ..plotting import INK, MODEL_COMPARISON_COLORS, new_figure, save_figure, use_plot_style
from ..scene_mapping import SCENE_MAPPING
from .data import KEYS, TARGET, by_scene_key, file_sha256
from .evaluation import evaluate
from .feature_selection_stability import _valid_draws, bootstrap_metrics, participant_weights
from .io import read_json, write_csv, write_json
from .joint_optimisation import DEFINITION
from .multimodal_fusion_refinement import ARMS
from .training import verify_predictions


def record_protected(root, output):
    """Snapshot local input, archive and deployment files on first execution."""
    path = output / "validation" / "protected_before.json"
    if path.is_file():
        return
    files = {candidate for folder in ("valence_model", "outputs", "notebooks")
             for candidate in (root / folder).rglob("*")
             if candidate.is_file() and not candidate.is_relative_to(output)
             and "__pycache__" not in candidate.parts
             and candidate.name not in {".DS_Store", ".fit.lock", "10_multimodal_fusion_refinement.ipynb"}}
    files.update((root / "data").glob("*.csv"))
    files.update((root / "data/data3").glob("final_data_questionnaires*.csv"))
    write_json(path, {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(files)})


def check_protected(root, output):
    validation = output / "validation"
    before = read_json(validation / "protected_before.json")
    changed = [path for path, digest in before.items()
               if not (root / path).is_file() or file_sha256(root / path) != digest]
    if changed:
        raise ValueError(f"Protected files differ from the before-run checksums: {changed}")
    result = {"unchanged": True, "verified_files": len(before),
              "state_empathy_dataset_sha256": before["data/state_empathy_dataset.csv"],
              "valence_files_verified": sum(p.startswith("valence_model/") for p in before),
              "archived_output_files_verified": sum(p.startswith("outputs/") for p in before)}
    write_json(validation / "protected_after.json", result)
    return result


def _threshold_table(selections):
    group = selections.groupby(["procedure", "arm", "threshold_kind"], sort=False)
    details = group.agg(folds=("candidate_key", "size"), native_fraction=("native_threshold", "mean"),
                     median_cut=("threshold_candidate", "median"), sd_cut=("threshold_candidate", "std"),
                     min_cut=("threshold_candidate", "min"), max_cut=("threshold_candidate", "max"))
    if selections["inner_block_sd"].notna().any():
        details = details.join(group.agg(median_rank_shift=("absolute_threshold_rank_shift", "median"),
                                         median_inner_block_sd=("inner_block_sd", "median")))
    return details.reset_index()


def _selection_row(procedure, arm, record):
    choice = record["selected_pipeline"]
    return {"procedure": procedure, "arm": arm, "outer_fold": record["outer_fold"],
            "candidate_key": record["candidate_key"] if "candidate_key" in record else f'{choice["candidate_id"]:02d}.percentile',
            "architecture": choice["architecture"], "representation": choice["representation"],
            "profile": choice.get("profile"), "model": choice["model"], "parameters": str(choice["parameters"]),
            "balancing": choice["balancing"], "producer": choice.get("producer"),
            "formulation": choice.get("formulation"), "score_representation": choice.get("score_representation", "percentile"),
            "threshold_kind": record["threshold_kind"], "threshold_candidate": record["threshold_candidate"],
            "applied_threshold": record["outer_applied_threshold"], "native_threshold": record["native_threshold"],
            "inner_ba": record["selected_inner_balanced_accuracy"], "inner_block_sd": record.get("inner_block_sd"),
            "absolute_threshold_rank_shift": abs(record["threshold_rank"] - record["native_rank"])
            if "threshold_rank" in record else None}


def _write_tables(output, tables):
    for name, table in tables.items():
        write_csv(output / "tables" / f"{name}.csv", table)


def _save(output, number, stem, figure):
    name = f"figure_{number:02d}_{stem}"
    save_figure(figure, output / "figures", name)
    plt.close(figure)
    return output / "figures" / f"{name}.png"


def reference_diagnostics(root, output, run, reference):
    """Describe established errors before fitting new procedures."""
    cohort = reference.predictions["E01"][[TARGET, "encoded_target"]].copy()
    cohort["scene"] = cohort.index.get_level_values("scene_index").map(SCENE_MAPPING)
    for arm in ARMS:
        cohort[arm] = cohort["encoded_target"].eq(reference.predictions[arm]["prediction"])
    pair_labels = ["Both incorrect", "E02 corrects E01", "E02 introduces error", "Both correct"]
    pair_codes = 2 * cohort["E01"].astype(int) + cohort["E02"].astype(int)
    cohort["outcome"] = pd.Categorical.from_codes(pair_codes, pair_labels)
    pair_counts = cohort["outcome"].value_counts(sort=False).rename("scenes").reset_index()
    participant = cohort.groupby(level="participant_id")[list(ARMS)].sum()
    participant["E02_minus_E01"] = participant["E02"] - participant["E01"]
    participant["both_misclassified_all_scenes"] = participant[list(ARMS)].eq(0).all(axis=1)
    distribution = pd.DataFrame({arm: participant[arm].value_counts().reindex(range(5), fill_value=0) for arm in ARMS})
    distribution.index.name = "correct_scenes"
    n_people = len(participant)
    concentration = pd.DataFrame([
        {"arm": arm, "all_errors": int((4 - participant[arm]).sum()), "top_quartile_participants": n_people // 4,
         "top_quartile_share": (4 - participant[arm]).nlargest(n_people // 4).sum() / (4 - participant[arm]).sum()}
        for arm in ARMS
    ])
    scene_rows = []
    for arm in ARMS:
        for scene in SCENE_MAPPING.values():
            pred = reference.predictions[arm].loc[cohort["scene"].eq(scene)]
            metrics = evaluate("binary", pred["encoded_target"].to_numpy(), pred["prediction"].to_numpy(), DEFINITION.classes)
            (tn, fp), (fn, tp) = metrics["confusion_matrix"]
            scene_rows.append({"arm": arm, "scene": scene, "low_support": tn + fp, "high_support": fn + tp,
                               "low_recall": metrics["per_class"]["Low"]["recall"], "high_recall": metrics["per_class"]["High"]["recall"],
                               "low_as_low": tn, "low_as_high": fp, "high_as_low": fn, "high_as_high": tp,
                               "balanced_accuracy": metrics["balanced_accuracy"]})
    errors = cohort.assign(E01_error=~cohort["E01"], E02_error=~cohort["E02"])
    by_score = errors.groupby(TARGET).agg(scenes=("encoded_target", "size"), e01_errors=("E01_error", "sum"),
                                         e02_errors=("E02_error", "sum")).reset_index()
    by_score["e01_error_rate"] = by_score["e01_errors"] / by_score["scenes"]
    by_score["e02_error_rate"] = by_score["e02_errors"] / by_score["scenes"]
    by_boundary = errors.assign(near_midpoint=errors[TARGET].between(1.7, 2.3)).groupby(
        ["near_midpoint", "encoded_target"], as_index=False).agg(
        scenes=("encoded_target", "size"), e01_error_rate=("E01_error", "mean"), e02_error_rate=("E02_error", "mean"))
    frozen = run.fusion.arms["E02"].data
    participants = frozen.frame[KEYS[0]].to_numpy()
    bit = np.full(len(frozen.frame), -1)
    for fold in frozen.folds:
        values = frozen.valence[fold.outer.name][fold.outer.name][1]
        bit[np.isin(participants, fold.outer.held_out)] = np.asarray(values).reshape(-1)
    if not np.isin(bit, [0, 1]).all():
        raise ValueError("Retrospective Valence diagnostic requires the complete verified outer feature.")
    exported = by_scene_key(frozen.frame[KEYS].assign(fold_bit=bit))
    source = by_scene_key(pd.read_csv(root / "data/video_level_valence_arousal_minmax.csv", usecols=[*KEYS, "target_valence"]))
    rating = source["target_valence"].reindex(cohort.index)
    valid = rating.isin([0, 1, 3, 4])
    status = np.where(rating.eq(2), "Medium", "Out of scale or missing").astype(object)
    status[valid] = np.where(exported.loc[valid, "fold_bit"].eq(rating.loc[valid].ge(3)), "Correct binary Valence", "Incorrect binary Valence")
    valence = errors.assign(valence_status=status).groupby("valence_status", sort=False, as_index=False).agg(
        scenes=("encoded_target", "size"), e01_error_rate=("E01_error", "mean"), e02_error_rate=("E02_error", "mean"))
    groups, people = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)
    weights = participant_weights(len(people), run.plan["bootstrap_draws"], run.plan["random_seed"])[:, groups]
    correct = status == "Correct binary Valence"
    incorrect = status == "Incorrect binary Valence"
    draws = (weights[:, correct].sum(axis=1) > 0) & (weights[:, incorrect].sum(axis=1) > 0)
    association = []
    for arm in ARMS:
        error = (~cohort[arm]).to_numpy()
        a, b = weights[draws][:, correct], weights[draws][:, incorrect]
        difference = 100 * (b @ error[incorrect] / b.sum(axis=1) - a @ error[correct] / a.sum(axis=1))
        lower, upper = np.quantile(difference[1:], [.025, .975])
        association.append({"arm": arm, "incorrect_minus_correct_pp": difference[0],
                            "ci_lower_pp": lower, "ci_upper_pp": upper, "valid_draws": len(difference) - 1})
    selections = pd.DataFrame([_selection_row("Reference", arm, record)
                               for arm, records in reference.fit_records.items() for record in records])
    reference_stability = selections.groupby("arm", as_index=False).agg(
        mean_inner_ba=("inner_ba", "mean"), sd_inner_ba=("inner_ba", "std"), native_fraction=("native_threshold", "mean"))
    outer_ba = reference.performance.set_index("experiment")["balanced_accuracy"]
    reference_stability["pooled_outer_ba"] = reference_stability["arm"].map(outer_ba)
    reference_stability["mean_inner_minus_pooled_outer"] = reference_stability["mean_inner_ba"] - reference_stability["pooled_outer_ba"]
    counts = participant["E02_minus_E01"].value_counts().sort_index().rename("participants").reset_index()
    tables = {"reference_participant_correct_counts": distribution.reset_index(),
              "reference_participants": participant.reset_index(), "reference_participant_change": counts,
              "reference_concentration": concentration, "reference_scene_errors": pd.DataFrame(scene_rows),
              "reference_score_errors": by_score, "reference_midpoint_errors": by_boundary,
              "reference_paired_outcomes": pair_counts, "reference_valence_correctness": valence,
              "reference_valence_error_difference": pd.DataFrame(association), "reference_selections": selections,
              "reference_selection_frequency": selections.groupby(["arm", "architecture", "representation", "candidate_key",
                                                                     "model", "parameters"], as_index=False).size(),
              "reference_thresholds": _threshold_table(selections), "reference_inner_outer": reference_stability}
    _write_tables(output, tables)
    use_plot_style()
    fig, ax = new_figure("Correct scenes per participant in Iteration 3")
    for i, arm in enumerate(ARMS):
        bars = ax.bar(distribution.index + (i - 0.5) * .36, distribution[arm], .36, label=arm, color=MODEL_COMPARISON_COLORS[arm])
        ax.bar_label(bars, padding=3)
    ax.set(xticks=distribution.index, xlabel="Correctly classified scenes out of four", ylabel="Participants",
           ylim=(0, distribution.to_numpy().max() * 1.18))
    ax.legend()
    ax.grid(axis="y")
    return tables, _save(output, 1, "reference_participant_errors", fig)


def _probability_row(procedure, arm, source, truth, probability):
    return {"procedure": procedure, "arm": arm, "probability_source": source, "scenes": len(truth),
            "brier": brier_score_loss(truth, probability), "log_loss": log_loss(truth, probability, labels=[0, 1])}


def _balanced_intervals(predictions, truth, groups, draws, seed):
    weights = participant_weights(len(np.unique(groups)), draws, seed)
    valid = _valid_draws(truth, groups, weights)
    metrics = {key: bootstrap_metrics(truth, pred["prediction"].to_numpy(), pred["roc_score"].to_numpy(),
                                      groups, weights, valid)[valid] for key, pred in predictions.items()}
    rows = []
    procedures = list(dict.fromkeys(procedure for procedure, _ in metrics))
    for procedure in procedures:
        pairs = [("E02 − E01", (procedure, "E02"), (procedure, "E01"))]
        if procedure != "Reference":
            pairs.extend((f"{arm} − reference", (procedure, arm), ("Reference", arm)) for arm in ARMS)
        for comparison, left, right in pairs:
            delta = 100 * (metrics[left] - metrics[right])
            lower, upper = np.quantile(delta[1:], [.025, .975], axis=0)
            rows.extend({"procedure": procedure, "comparison": comparison, "metric": metric,
                         "difference_pp": delta[0, i], "ci_lower_pp": lower[i], "ci_upper_pp": upper[i],
                         "valid_draws": int(valid.sum()) - 1, "seed": seed}
                        for i, metric in enumerate(("balanced_accuracy", "roc_auc", "macro_f1")))
    return pd.DataFrame(rows)


def evaluate_refinement(output, run, reference, records):
    frame = run.fusion.arms["E01"].data.frame
    folds = run.fusion.arms["E01"].data.folds
    if [record["fold"] for record in records] != [fold.outer.name for fold in folds]:
        raise ValueError("Every expected outer fold must appear once, in manifest order.")
    cohort = by_scene_key(frame)
    truth = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    group_codes = pd.factorize(cohort.index.get_level_values(KEYS[0]), sort=True)[0]
    predictions = {("Reference", arm): pred for arm, pred in reference.predictions.items()}
    selections, probabilities = [], []
    for procedure in run.panels:
        for arm in ARMS:
            values = [record["arms"][arm][procedure] for record in records]
            pred = pd.DataFrame([row for value in values for row in value["predictions"]])
            verify_predictions(frame, pred, folds)
            ordered = by_scene_key(pred)
            np.testing.assert_array_equal(ordered["encoded_target"], truth)
            if procedure == "Replay":
                saved = predictions["Reference", arm]
                np.testing.assert_array_equal(ordered["prediction"], saved["prediction"])
                np.testing.assert_allclose(ordered[["roc_score", "native_score"]], saved[["roc_score", "native_score"]],
                                           rtol=0, atol=1e-12)
                selections.extend(_selection_row("Reference", arm, value["metadata"]) for value in values)
                continue
            predictions[procedure, arm] = ordered
            write_csv(output / "predictions" / f'{procedure.lower().replace(" ", "_")}_{arm}.csv', ordered.reset_index())
            selections.extend(_selection_row(procedure, arm, value["metadata"]) for value in values)
            if procedure.startswith("R03"):
                probabilities.append(_probability_row(procedure, arm, "late logistic output", truth, ordered["native_score"]))
            sigmoid_rows = [{"modality": modality, "truth": pred_row["encoded_target"], "probability": p}
                            for value in values for modality, scores in value.get("modality_probabilities", {}).items()
                            for pred_row, p in zip(value["predictions"], scores, strict=True)]
            if sigmoid_rows:
                for modality, group in pd.DataFrame(sigmoid_rows).groupby("modality"):
                    probabilities.append(_probability_row(procedure, arm, modality, group["truth"], group["probability"]))
    perf, confusion, roc = [], [], []
    for (procedure, arm), pred in predictions.items():
        metrics = evaluate("binary", truth, pred["prediction"].to_numpy(), DEFINITION.classes, pred["roc_score"].to_numpy())
        perf.append({"procedure": procedure, "arm": arm, "scenes": len(pred),
                     **{metric: metrics[metric] for metric in ("balanced_accuracy", "macro_f1", "accuracy", "roc_auc", "weighted_f1")},
                     **{f"{label.lower()}_{metric}": value for label, table in metrics["per_class"].items()
                        for metric, value in table.items()}})
        confusion.extend({"procedure": procedure, "arm": arm, "actual": actual, "predicted": predicted,
                          "count": metrics["confusion_matrix"][i][j]} for i, actual in enumerate(DEFINITION.classes)
                         for j, predicted in enumerate(DEFINITION.classes))
        fpr, tpr, _ = roc_curve(truth, pred["roc_score"])
        roc.extend({"procedure": procedure, "arm": arm, "fpr": x, "tpr": y} for x, y in zip(fpr, tpr, strict=True))
    performance = pd.DataFrame(perf)
    intervals = _balanced_intervals(predictions, truth, group_codes, run.plan["bootstrap_draws"], run.plan["random_seed"])
    selected = pd.DataFrame(selections)
    thresholds = _threshold_table(selected)
    frequency = selected.groupby(["procedure", "arm", "architecture", "representation", "candidate_key",
                                  "model", "parameters", "score_representation"], as_index=False).size()
    modal = frequency.groupby(["procedure", "arm"])["size"].max() / len(folds)
    stability = selected.groupby(["procedure", "arm"], sort=False).agg(
        native_fraction=("native_threshold", "mean"), median_absolute_rank_shift=("absolute_threshold_rank_shift", "median"),
        mean_inner_block_sd=("inner_block_sd", "mean"), mean_inner_ba=("inner_ba", "mean"),
        sd_selected_inner_ba=("inner_ba", "std"), distinct_winners=("candidate_key", "nunique")).reset_index()
    stability["most_frequent_candidate_share"] = stability.set_index(["procedure", "arm"]).index.map(modal)
    stability = stability.merge(performance[["procedure", "arm", "balanced_accuracy"]], on=["procedure", "arm"])
    stability["mean_inner_minus_pooled_outer"] = stability["mean_inner_ba"] - stability["balanced_accuracy"]
    tables = {"performance": performance, "paired_participant_bootstrap": intervals, "confusion": pd.DataFrame(confusion),
              "roc_coordinates": pd.DataFrame(roc), "selections": selected, "selection_frequency": frequency,
              "thresholds": thresholds, "stability": stability, "probability_diagnostics": pd.DataFrame(probabilities)}
    _write_tables(output, tables)
    figures = refinement_figures(output, tables, run.plan)
    write_json(output / "validation" / "evaluation.json",
               {"exact_reference_labels": True, "reference_scores_atol": 1e-12, "reference_threshold_grids_atol": 1e-12,
                "valid_held_out_scenes_per_procedure_and_arm": len(truth), "participant_count": len(np.unique(group_codes)),
                "outer_folds_with_sensor_fit_warnings": sum(bool(record["sensor_fit_warnings"]) for record in records),
                "selected_outer_fit_warnings": sorted({warning for record in records for arm in ARMS
                    for value in record["arms"][arm].values() for warning in value["metadata"]["outer_fit_warnings"]})})
    return tables, figures


def refinement_figures(output, tables, plan):
    use_plot_style()
    figures = []
    performance = tables["performance"]
    wide = performance.pivot(index="procedure", columns="arm", values="balanced_accuracy").reindex(performance["procedure"].unique())
    fig, ax = new_figure("Held-out balanced accuracy", "horizontal")
    fig.set_size_inches(8.5, 6.0)
    y = np.arange(len(wide))
    for i, arm in enumerate(ARMS):
        ax.scatter(100 * wide[arm], y + (i - 0.5) * .25, label=arm, marker=["o", "D"][i], color=MODEL_COMPARISON_COLORS[arm])
    ax.axvline(100 * plan["balanced_accuracy_goal"], color=INK, linestyle="--", linewidth=1, label="60% goal")
    ax.axvline(100 * plan["historical_e01"], color=INK, linestyle=":", linewidth=1, label="Historical E01 best")
    ax.set(yticks=y, yticklabels=wide.index, xlabel="Balanced accuracy (%)")
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.legend()
    figures.append(_save(output, 2, "balanced_accuracy", fig))

    paired = tables["paired_participant_bootstrap"]
    paired = paired.loc[paired["metric"].eq("balanced_accuracy") & paired["procedure"].ne("Reference")]
    fig, ax = new_figure("Paired balanced accuracy differences", "horizontal")
    fig.set_size_inches(8.5, 6.0)
    names = paired["procedure"].unique()
    for i, comparison in enumerate(("E01 − reference", "E02 − reference", "E02 − E01")):
        group = paired.loc[paired["comparison"].eq(comparison)].set_index("procedure").reindex(names)
        x = group["difference_pp"]
        err = np.vstack((x - group["ci_lower_pp"], group["ci_upper_pp"] - x))
        ax.errorbar(x, np.arange(len(names)) + (i - 1) * .23, xerr=err, capsize=2, fmt=["o", "D", "^"][i],
                    color=[MODEL_COMPARISON_COLORS["E01"], MODEL_COMPARISON_COLORS["E02"], INK][i],
                    label=comparison, markersize=4)
    ax.axvline(0, color=INK, linestyle=":", linewidth=1)
    ax.set(yticks=np.arange(len(names)), yticklabels=names, xlabel="Difference (percentage points), paired 95% CI")
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    figures.append(_save(output, 3, "paired_balanced_accuracy", fig))

    matrices = tables["confusion"]
    combined = matrices.loc[matrices["procedure"].eq("Combined")]
    for i, arm in enumerate(ARMS, 4):
        matrix = combined.loc[combined["arm"].eq(arm)]["count"].to_numpy().reshape(2, 2)
        fig, ax = new_figure(f"Combined {arm} confusion matrix", "correlation")
        image = ax.imshow(matrix, cmap="cividis", vmin=0, vmax=combined["count"].max())
        for row, col in np.ndindex(matrix.shape):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] < combined["count"].max() / 2 else INK)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=DEFINITION.classes, yticklabels=DEFINITION.classes,
               xlabel="Predicted Empathy", ylabel="Observed Empathy")
        fig.colorbar(image, ax=ax, label="Held-out scenes", shrink=.8)
        figures.append(_save(output, i, f"combined_confusion_{arm.lower()}", fig))

    fig, ax = new_figure("ROC curves for reference and combined models", "scatter")
    coordinates = tables["roc_coordinates"]
    for procedure in ("Reference", "Combined"):
        for arm in ARMS:
            group = coordinates.loc[coordinates["arm"].eq(arm) & coordinates["procedure"].eq(procedure)]
            auc = performance.loc[performance["arm"].eq(arm) & performance["procedure"].eq(procedure), "roc_auc"].item()
            ax.plot(group["fpr"], group["tpr"], color=MODEL_COMPARISON_COLORS[arm],
                    linestyle="--" if procedure == "Reference" else "-", label=f"{procedure} {arm}  {auc:.3f}")
    ax.plot([0, 1], [0, 1], color=INK, alpha=.35, linestyle=":")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate")
    ax.legend(loc="lower right")
    figures.append(_save(output, 6, "comparative_roc", fig))

    fig, ax = new_figure("Native decision threshold selection", "horizontal")
    stable = tables["stability"].pivot(index="procedure", columns="arm", values="native_fraction").reindex(wide.index)
    for i, arm in enumerate(ARMS):
        ax.scatter(100 * stable[arm], y + (i - 0.5) * .25, label=arm, marker=["o", "D"][i], color=MODEL_COMPARISON_COLORS[arm])
    ax.set(yticks=y, yticklabels=wide.index, xlim=(-2, 102), xlabel="Outer folds using the native threshold (%)")
    ax.invert_yaxis()
    ax.legend()
    ax.grid(axis="x")
    figures.append(_save(output, 7, "native_threshold_frequency", fig))
    return figures


def write_conclusion(output, diagnostics, results, plan):
    """Summarise the realised held-out comparison and its decision implications."""
    performance = results["performance"].set_index(["procedure", "arm"])
    comparisons = results["paired_participant_bootstrap"]
    comparisons = comparisons.loc[comparisons["metric"].eq("balanced_accuracy")].set_index(["procedure", "comparison"])
    stability = results["stability"].set_index(["procedure", "arm"])
    e02 = performance.xs("E02", level="arm")["balanced_accuracy"].drop("Reference")
    e01 = performance.xs("E01", level="arm")["balanced_accuracy"].drop("Reference")
    ref = performance.loc[("Reference", "E02"), "balanced_accuracy"]
    combined = performance.loc["Combined"]
    goal = plan["balanced_accuracy_goal"]

    def contrast(name):
        row = comparisons.loc[("Combined", name)]
        return f"{row.difference_pp:+.2f} pp (95% CI {row.ci_lower_pp:+.2f} to {row.ci_upper_pp:+.2f})"

    def improved(series, baseline):
        better = series[series > baseline + 1e-12].sort_values(ascending=False)
        return ", ".join(f"{name} ({value:.2%})" for name, value in better.items()) or "None"

    assoc = diagnostics["reference_valence_error_difference"].set_index("arm").loc["E02"]
    best_e02 = e02.idxmax()
    best_comparison = comparisons.loc[(best_e02, "E02 − reference")]
    reference_e02 = stability.loc[("Reference", "E02")]
    combined_e02 = stability.loc[("Combined", "E02")]
    pairs = diagnostics["reference_paired_outcomes"].set_index("outcome")["scenes"]
    participant_errors = diagnostics["reference_participants"]
    shifts = participant_errors["E02_minus_E01"]
    joint_misses = participant_errors["both_misclassified_all_scenes"].sum()
    concentration = diagnostics["reference_concentration"].set_index("arm")["top_quartile_share"]
    scene = diagnostics["reference_scene_errors"].pivot(index="scene", columns="arm", values="balanced_accuracy")
    scene_difference = 100 * (scene["E02"] - scene["E01"])
    largest_scene_gain, worst_scene = scene_difference.idxmax(), scene_difference.idxmin()
    boundary = diagnostics["reference_midpoint_errors"].set_index(["near_midpoint", "encoded_target"])
    near_high, far_high = boundary.loc[(True, 1)], boundary.loc[(False, 1)]
    near_low, far_low = boundary.loc[(True, 0)], boundary.loc[(False, 0)]
    pointwise = comparisons.reset_index().query("comparison == 'E02 − reference' and ci_lower_pp > 0")
    evidence_sentence = (
        "Pointwise intervals above zero for E02 versus reference occurred in "
        + ", ".join(pointwise["procedure"]) + "."
        if len(pointwise) else "All E02 versus reference intervals include zero or favour the reference."
    )
    meets_goal = e02[e02 >= goal]
    goal_sentence = (
        "Matched E02 reached 60% in " + ", ".join(f"{name} ({value:.2%})" for name, value in meets_goal.items()) + "."
        if len(meets_goal) else f"The strongest refined E02 reached {e02.max():.2%} and fell short of the {goal:.0%} goal."
    )
    supported = all(comparisons.loc[("Combined", name), "ci_lower_pp"] > 0 for name in ("E02 − reference", "E02 − E01"))
    recommendation = (
        "Review the combined procedure as a candidate for independent validation and retain Iteration 3 during review."
        if supported else "Retain Iteration 3. The combined refinement provides insufficient evidence for a replacement."
    )
    text = f"""# Multimodal fusion refinement

**{recommendation}**

The fixed cohort contains 96 participants and 384 scenes (100 Low Empathy, 284 High Empathy). Every arm uses the original nested participant splits. Each interval resamples participants with all four scenes together and conditions on the available held-out predictions. The intervals are pointwise and omit variation from refitting. All comparisons remain exploratory on this repeatedly analysed cohort.

## Held-out performance

| Procedure | E01 balanced accuracy | E02 balanced accuracy |
|---|---:|---:|
"""
    for procedure in performance.index.get_level_values("procedure").unique():
        text += (f"| {procedure} | {performance.loc[(procedure, 'E01'), 'balanced_accuracy']:.2%}"
                 f" | {performance.loc[(procedure, 'E02'), 'balanced_accuracy']:.2%} |\n")
    text += f"""
- **Absolute E02 gains over Iteration 3 ({ref:.2%}).** {improved(e02, ref)}. The strongest E02 change was {best_comparison.difference_pp:+.2f} pp (95% CI {best_comparison.ci_lower_pp:+.2f} to {best_comparison.ci_upper_pp:+.2f}). {evidence_sentence}
- **Absolute E01 gains over Iteration 3.** {improved(e01, performance.loc[('Reference', 'E01'), 'balanced_accuracy'])}. The strongest historical E01 was {plan['historical_e01']:.2%} and serves as a descriptive comparator.
- **Combined change from Iteration 3.** E01 {contrast('E01 − reference')}. E02 {contrast('E02 − reference')}. The combined E02 change versus its matched E01 was {contrast('E02 − E01')}.
- **Combined recalls.** E01 {combined.loc['E01', 'low_recall']:.2%} Low and {combined.loc['E01', 'high_recall']:.2%} High. E02 {combined.loc['E02', 'low_recall']:.2%} Low and {combined.loc['E02', 'high_recall']:.2%} High.
- **60% objective.** {goal_sentence}

## Stability

| E02 procedure | Mean inner-block BA SD | Distinct winners | Native threshold | Median absolute threshold rank shift |
|---|---:|---:|---:|---:|
"""
    for procedure in stability.index.get_level_values("procedure").unique():
        row = stability.loc[(procedure, "E02")]
        text += (f"| {procedure} | {row.mean_inner_block_sd:.2%} | {int(row.distinct_winners)}"
                 f" | {row.native_fraction:.2%} | {row.median_absolute_rank_shift:.2%} |\n")
    text += f"""
Inner-block BA dispersion summarises the selected candidate's validation stability. Winner counts and native-threshold frequency describe variation across the 96 outer splits. Rank shift measures how far the final cut moves from its estimator's native decision in its own outer-training score distribution. Combined E02 lowered mean inner-block SD from {reference_e02.mean_inner_block_sd:.2%} to {combined_e02.mean_inner_block_sd:.2%} and increased native-threshold use from {reference_e02.native_fraction:.2%} to {combined_e02.native_fraction:.2%}. It also selected {int(combined_e02.distinct_winners)} distinct winners across the larger panel, compared with {int(reference_e02.distinct_winners)} in the reference. Its median rank shift was similar.

## Reference error diagnostics

E02 corrected {pairs["E02 corrects E01"]} scenes and introduced {pairs["E02 introduces error"]} errors. Both arms correctly classified {pairs["Both correct"]} scenes and missed {pairs["Both incorrect"]}. E02 improved the number of correctly classified scenes for {shifts.gt(0).sum()} participants and worsened it for {shifts.lt(0).sum()}. Both arms missed every scene for {joint_misses} participants. Each arm's 24 highest-error participants accounted for {concentration["E01"]:.1%} of E01 errors and {concentration["E02"]:.1%} of E02 errors.

{largest_scene_gain} had the largest reference E02 gain ({scene_difference[largest_scene_gain]:+.2f} pp), and {worst_scene} had the smallest ({scene_difference[worst_scene]:+.2f} pp). Each scene has a distinct Low/High distribution. Happiness contained only seven Low scenes.

Among E02 High scenes, the error rate was {near_high.e02_error_rate:.1%} for scores near 2.0 and {far_high.e02_error_rate:.1%} farther from the midpoint. Low-scene error rates were {near_low.e02_error_rate:.1%} near the midpoint and {far_low.e02_error_rate:.1%} farther away. E01 showed the same direction within each class. The class-specific results suggest that difficulty around the midpoint was concentrated on the High side.

On eligible binary self-reported Valence, the E02 Empathy error-rate difference for incorrect versus correct Valence was {assoc.incorrect_minus_correct_pp:+.2f} pp (paired participant-bootstrap 95% CI {assoc.ci_lower_pp:+.2f} to {assoc.ci_upper_pp:+.2f}). The 82 Medium responses and one out-of-scale response were excluded from this association only. Scene, target-score and participant diagnostics are in the accompanying tables.

## Decision

{recommendation} Any procedure advanced from this cohort requires independent validation.
"""
    (output / "summary.md").write_text(text, encoding="utf-8")
    return text
