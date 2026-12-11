"""Publication figures backed by the frozen R02 interpretation source tables."""

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from ..plotting import INK, MODEL_COMPARISON_COLORS, SCORE_HEATMAP, new_figure, save_figure, use_plot_style
from ..scene_mapping import SCENE_MAPPING
from .final_r02_diagnostics import MODALITIES
from .io import write_csv

ARMS = ("E01", "E02")
MARKERS = {"E01": "o", "E02": "D", "E02 end-to-end": "^"}


def _diagram():
    return pd.DataFrame([
        ("raw", "Scene sensor extrema\n36 raw inputs", .121, .54, .18, .16, "", ""),
        ("stage1", "Stage 1 · Frozen\nmodality Valence models", .358, .78, .188, .15, "", ""),
        ("stage2", "Stage 2 · Frozen\nValence meta-classifier", .608, .78, .195, .15, "", ""),
        ("bit", "Binary Valence\nE02 input", .852, .78, .17, .15, "", ""),
        ("sensors", "Stage 3 sensor preparation\nFS01 or FS02", .425, .45, .27, .16, "", ""),
        ("evaluation", "Evaluated R02 Empathy classifier\nEarly, stacked or hybrid fusion\n42 candidates per arm · nested LOPO", .772, .45, .29, .20, "", ""),
        ("inference", "Full-development refits\n23 FS01 sensors · early-fusion RBF SVM\nE02 also receives binary Valence", .772, .145, .32, .20, "", ""),
        ("edge", "", 0, 0, 0, 0, "raw", "stage1"),
        ("edge", "", 0, 0, 0, 0, "stage1", "stage2"),
        ("edge", "", 0, 0, 0, 0, "stage2", "bit"),
        ("edge", "", 0, 0, 0, 0, "bit", "evaluation"),
        ("edge", "", 0, 0, 0, 0, "raw", "sensors"),
        ("edge", "", 0, 0, 0, 0, "sensors", "evaluation"),
        ("refit_edge", "", 0, 0, 0, 0, "evaluation", "inference"),
    ], columns=["id", "label", "x", "y", "width", "height", "from", "to"])


def _diagram_figure(source):
    figure, axis = new_figure("Three-stage State Empathy workflow")
    figure.set_size_inches(10.0, 5.0)
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    nodes = source.loc[source["label"].ne("")].set_index("id")
    for node in nodes.itertuples():
        x, y, w, h = node.x, node.y, node.width, node.height
        tint = MODEL_COMPARISON_COLORS["E02"] if node.Index in {"stage1", "stage2", "bit"} else INK
        box = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=.016", facecolor="white",
                             edgecolor=tint, linewidth=1.1, zorder=3)
        axis.add_patch(box)
        axis.text(x, y, node.label, ha="center", va="center", fontsize=10, zorder=4)
    for _, row in source.loc[source["label"].eq("")].iterrows():
        left, right = nodes.loc[row["from"]], nodes.loc[row["to"]]
        vertical = row["from"] in {"bit", "evaluation"}
        start = (left.x, left.y - left.height / 2 - .018) if vertical else (left.x + left.width / 2 + .018, left.y)
        end = (right.x if row["from"] != "bit" else left.x,
               right.y + right.height / 2 + .018) if vertical else (right.x - right.width / 2 - .018, right.y)
        axis.annotate("", xy=end, xytext=start, arrowprops={
            "arrowstyle": "-|>", "color": INK, "linewidth": 1.2,
            "linestyle": "--" if row["id"] == "refit_edge" else "-"})
    return figure


def _main_results(source):
    figure, axis = new_figure("Held-out classification performance", "horizontal")
    labels = {"balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro F1",
              "low_recall": "Low recall", "high_recall": "High recall"}
    y = np.arange(len(labels))
    for i, arm in enumerate(ARMS):
        subset = source.loc[source["comparison"].eq(arm)].set_index("metric").reindex(labels)
        positions = y + (i - .5) * .18
        color = MODEL_COMPARISON_COLORS[arm]
        axis.hlines(positions, subset["ci_lower"], subset["ci_upper"], color=color, linewidth=1.4)
        axis.scatter(subset["estimate"], positions, label=arm, color=color, marker=MARKERS[arm], zorder=3)
    axis.set(yticks=y, yticklabels=labels.values(), xlim=(0, 1), xlabel="Estimate (95% participant-bootstrap CI)")
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.invert_yaxis()
    axis.grid(axis="x")
    axis.legend()
    return figure


def _confusion(source):
    figure, axes = plt.subplots(1, 2, figsize=(8.1, 4.1), layout="constrained", sharey=True)
    figure.suptitle("Held-out confusion matrices", fontweight="semibold", fontsize=14)
    for axis, arm in zip(axes, ARMS, strict=True):
        subset = source.loc[source.arm.eq(arm)]
        proportions = subset["row_fraction"].to_numpy().reshape(2, 2)
        counts = subset["count"].to_numpy().reshape(2, 2)
        edges = np.arange(3) - .5
        axis.pcolormesh(edges, edges, proportions, cmap=SCORE_HEATMAP, vmin=0, vmax=1, shading="flat")
        axis.set(xlim=(-.5, 1.5), ylim=(1.5, -.5), aspect="equal")
        for row, col in np.ndindex(2, 2):
            axis.text(col, row, f"{counts[row, col]}\n{proportions[row, col]:.1%}",
                      color="white" if proportions[row, col] < .53 else "#111827", ha="center", va="center", fontsize=11)
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Low", "High"], yticklabels=["Low", "High"],
                 xlabel="Predicted Empathy", title=arm)
    axes[0].set_ylabel("Observed Empathy")
    shade = plt.cm.ScalarMappable(norm=Normalize(vmin=0, vmax=1), cmap=SCORE_HEATMAP)
    colorbar = figure.colorbar(shade, ax=axes, format=PercentFormatter(1, decimals=0),
                               label="Share of observed class", shrink=.84)
    colorbar.solids.set_rasterized(False)
    return figure


def _roc(source):
    figure, axis = new_figure("Held-out ROC curves", "scatter")
    for i, arm in enumerate(ARMS):
        subset = source.loc[source.arm.eq(arm)]
        axis.step(subset.fpr, subset.tpr, where="post", label=f"{arm} (AUC {subset.auc.iloc[0]:.3f})",
                  color=MODEL_COMPARISON_COLORS[arm], linestyle=("--", "-")[i], linewidth=1.6)
    axis.plot([0, 1], [0, 1], color=INK, linestyle=":", linewidth=1, alpha=.55)
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate")
    axis.legend(loc="lower right")
    return figure


def _importance(source):
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 6.8), gridspec_kw={"width_ratios": [1.2, 1]},
                                layout="constrained")
    figure.suptitle("Held-out permutation importance", fontweight="semibold", fontsize=14)
    minimum, maximum = source["perm_lower_pp"].min(), source["perm_upper_pp"].max()
    margin = (maximum - minimum) * .05
    for axis, panel, series in zip(axes, ("feature", "modality"),
                                   (ARMS, (*ARMS, "E02 end-to-end")), strict=True):
        values = source.loc[source.panel.eq(panel)]
        labels = values.sort_values("position")["display_name"].unique()
        for i, name in enumerate(series):
            part = values.loc[values["series"].eq(name)].sort_values("position")
            y = part["position"] + (i - (len(series) - 1) / 2) * .22
            color = MODEL_COMPARISON_COLORS.get(name, INK)
            axis.hlines(y, part["perm_lower_pp"], part["perm_upper_pp"], color=color, lw=1.2)
            caption = f"{name} direct" if panel == "modality" and name in ARMS else name
            axis.scatter(part["mean_decrease_pp"], y, color=color, marker=MARKERS[name], s=19, label=caption, zorder=3)
        axis.set(yticks=np.arange(len(labels)), yticklabels=labels, xlabel="Balanced accuracy decrease (pp)",
                 xlim=(minimum - margin, maximum + margin))
        axis.tick_params(axis="y", labelsize=9.5)
        axis.grid(axis="x")
        axis.axvline(0, color=INK, linestyle=":", linewidth=1)
        axis.invert_yaxis()
        axis.set_title("Individual raw features" if panel == "feature" else "Grouped sensor modalities", loc="left", fontsize=12)
        axis.legend(loc="lower center", bbox_to_anchor=(.5, -0.17), ncol=2, fontsize=9)
    return figure


def _valence(source):
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), gridspec_kw={"width_ratios": [1, .85]},
                                layout="constrained")
    figure.suptitle("Incremental contribution of predicted Valence", fontweight="semibold", fontsize=14)
    outcomes = source.loc[source.panel.eq("outcomes")]
    left, right = axes
    bars = left.barh(outcomes.display_name, outcomes.estimate,
                     color=[MODEL_COMPARISON_COLORS["E02"], MODEL_COMPARISON_COLORS["E01"], INK, INK], alpha=.86)
    left.bar_label(bars, padding=4, fontsize=10)
    left.invert_yaxis()
    left.set(xlabel="Held-out scenes", xlim=(0, outcomes.estimate.max() * 1.17))
    left.grid(axis="x")
    interval = source.loc[source.panel.eq("interval")].iloc[0]
    right.hlines(0, interval.ci_lower, interval.ci_upper, color=MODEL_COMPARISON_COLORS["E02"], lw=1.7)
    right.scatter(interval.estimate, 0, color=MODEL_COMPARISON_COLORS["E02"], zorder=3, marker="D")
    right.text(.5, .72, f"{interval.estimate:+.2f} pp\n95% CI {interval.ci_lower:+.2f} to {interval.ci_upper:+.2f}",
               ha="center", va="center", transform=right.transAxes)
    right.axvline(0, color=INK, linestyle=":", lw=1)
    right.set(xlabel="E02 − E01 balanced accuracy (pp)", yticks=[], ylim=(-.7, .7),
              xlim=(min(-2, interval.ci_lower - 1.5), max(2, interval.ci_upper + 1.5)))
    right.spines["left"].set_visible(False)
    return figure


def _comparison_points(source, *, x, name, xlabel, title, upper, height=4.5, percentage=False):
    figure, axis = new_figure(title, "horizontal")
    figure.set_size_inches(8, height)
    labels = source[name].unique()
    positions = dict(zip(labels, np.arange(len(labels)), strict=True))
    for i, arm in enumerate(ARMS):
        subset = source.loc[source.arm.eq(arm)]
        axis.scatter(subset[x], subset[name].map(positions) + (i - .5) * .20, label=arm, color=MODEL_COMPARISON_COLORS[arm],
                     marker=MARKERS[arm], s=27, zorder=3)
    axis.set(yticks=np.arange(len(labels)), yticklabels=labels, xlim=(0, upper), xlabel=xlabel)
    if percentage:
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.invert_yaxis()
    axis.grid(axis="x")
    axis.legend()
    return figure


def _errors(source):
    figure, axis = new_figure("Error rates across State Empathy score levels")
    axis.axvspan(1.7, 2.3, color=INK, alpha=.06, label="Near-midpoint band")
    axis.axvline(2, color=INK, lw=1, linestyle=":", label="T02-A cut")
    for arm in ARMS:
        axis.plot(source["score"], source[f"{arm}_error_rate"], color=MODEL_COMPARISON_COLORS[arm],
                  marker=MARKERS[arm], markersize=4, label=arm)
    axis.set(xlim=(-.1, 4.1), ylim=(0, 1), xlabel="Original State Empathy score", ylabel="Held-out error rate")
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.legend(ncol=2, fontsize=9)
    return figure


def export_figures(root, output, tables, predictions, importance):
    """Write every plotted data source and its paired PNG/PDF exports."""
    use_plot_style()
    inventory = []
    directory = output / "figures"

    def save(key, title, source, figure, role="Main"):
        table_path = output / "tables" / f"{key}_source.csv"
        write_csv(table_path, source)
        save_figure(figure, directory, key)
        plt.close(figure)
        paths = (directory / (key + ".png"), directory / (key + ".pdf"), table_path)
        inventory.append({"role": role, "title": title,
                          **dict(zip(("png", "pdf", "source"), (p.relative_to(root).as_posix() for p in paths), strict=True))})

    diagram = _diagram()
    save("figure_01_methodology", "Three-stage methodology", diagram, _diagram_figure(diagram))
    interval = tables["participant_bootstrap"]
    principal = interval.loc[interval.comparison.isin(ARMS) & interval.metric.isin(("balanced_accuracy", "macro_f1", "low_recall", "high_recall"))]
    save("figure_02_main_results", "Performance with participant-bootstrap intervals", principal, _main_results(principal))
    confusion = tables["confusion"]
    save("figure_03_confusion", "Matched confusion matrices", confusion, _confusion(confusion))
    roc_parts = []
    for arm, pred in predictions.items():
        fpr, tpr, _ = roc_curve(pred["encoded_target"], pred["roc_score"])
        auc = tables["performance"].set_index("arm").at[arm, "roc_auc"]
        roc_parts.append(pd.DataFrame({"arm": arm, "fpr": fpr, "tpr": tpr, "auc": auc}))
    roc = pd.concat(roc_parts, ignore_index=True)
    save("figure_04_roc", "Held-out ROC curves", roc, _roc(roc))
    features = importance.loc[importance.perturbation.eq("Raw sensor feature")].copy()
    strongest = features.assign(magnitude=features["mean_decrease_pp"].abs()).groupby("input")["magnitude"].max()
    order = {key: i for i, key in enumerate(strongest.nlargest(12).index)}
    top = features.loc[features["input"].isin(order)].assign(panel="feature", position=lambda x: x["input"].map(order),
                                                               series=lambda x: x["arm"])
    grouped = importance.loc[importance.perturbation.isin(("Direct modality", "End-to-end modality"))].copy()
    grouped["panel"] = "modality"
    grouped["position"] = grouped["input"].map(dict(zip(MODALITIES, range(len(MODALITIES)), strict=True)))
    grouped["series"] = np.where(grouped.perturbation.eq("End-to-end modality"), "E02 end-to-end", grouped["arm"])
    sensitivity = pd.concat((top, grouped), ignore_index=True)
    save("figure_05_importance", "Raw sensor and grouped modality importance", sensitivity, _importance(sensitivity))
    names = {"corrected": "E01 error corrected", "introduced": "E02 error introduced",
             "both_correct": "Both correct", "both_incorrect": "Both incorrect"}
    outcomes = tables["valence_paired_outcomes"].rename(columns={"scenes": "estimate"}).assign(
        panel="outcomes", display_name=lambda x: x["outcome"].map(names))
    difference = interval.query("comparison == 'E02 − E01' and metric == 'balanced_accuracy'").copy()
    difference[["estimate", "ci_lower", "ci_upper"]] *= 100
    valence = pd.concat([outcomes, difference.assign(panel="interval")], ignore_index=True)
    save("figure_06_valence", "Incremental Valence contribution", valence, _valence(valence))

    retained = tables["retained_deployment_sensors"].set_index("feature")["display_name"].drop_duplicates()
    retention = tables["outer_feature_retention"].loc[lambda x: x.feature.isin(retained.index)].assign(
        display_name=lambda x: x.feature.map(retained))
    save("figure_s01_feature_retention", "Outer-fold retention of deployment sensors", retention,
         _comparison_points(retention, x="used_selected_architecture_folds", name="display_name",
                            xlabel="Outer folds using the feature", title="Outer-fold feature retention",
                            upper=100, height=8), "Supplementary")
    architecture = tables["outer_selection_frequencies"].query("category == 'architecture'").assign(
        display_name=lambda x: x["value"].map({"M01": "Early fusion", "M02": "Modality stacking", "M03": "Hybrid fusion"}))
    save("figure_s02_architecture_selection", "Outer-fold architecture selection", architecture,
         _comparison_points(architecture, x="size", name="display_name", xlabel="Outer folds",
                            title="Outer-fold architecture selection", upper=100), "Supplementary")
    scene = tables["scene_performance"].assign(display_name=lambda x: x["scene"] + " (" + x["low_support"].astype(str) + " Low)")
    save("figure_s03_scene_performance", "Scene-level balanced accuracy", scene,
         _comparison_points(scene, x="balanced_accuracy", name="display_name", xlabel="Balanced accuracy",
                            title="Scene-level balanced accuracy", upper=1, percentage=True), "Supplementary")
    levels = tables["score_level_errors"]
    save("figure_s04_target_errors", "Error rates by original score", levels, _errors(levels), "Supplementary")
    history = "outputs/experiments/10_multimodal_fusion_refinement"
    inventory.append({"role": "Archived supplementary", "title": "Historical refinement results",
                      "png": f"{history}/figures/figure_02_balanced_accuracy.png",
                      "pdf": f"{history}/figures/figure_02_balanced_accuracy.pdf",
                      "source": f"{history}/tables/performance.csv"})
    index = pd.DataFrame(inventory)
    write_csv(output / "figure_inventory.csv", index)
    return index
