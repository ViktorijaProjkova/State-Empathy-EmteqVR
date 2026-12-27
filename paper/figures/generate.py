"""Render the publication figures from the frozen research data and results."""
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
import numpy as np
import pandas as pd

DESTINATION = Path(__file__).resolve().parent
ROOT = DESTINATION.parents[1]
sys.path.insert(0, str(ROOT))

from src.plotting import (  # noqa: E402
    GRID, INDIVIDUAL, INK, MODEL_COMPARISON_COLORS, PRIMARY, SCENE_COLORS,
    SCENE_ORDER, use_plot_style,
)

E01, E02 = (MODEL_COMPARISON_COLORS[arm] for arm in ("E01", "E02"))
ML_OUTPUTS = ROOT / "outputs/07_ml_multimodal_fusion"
KEYS = ["participant_id", "scene_index"]
EXPERIMENTS = ROOT / "outputs/experiments"


def export(figure, name):
    figure.savefig(DESTINATION / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(DESTINATION / f"{name}.png", dpi=600)
    plt.close(figure)


def column_plot(height=2.3):
    figure, axis = plt.subplots(figsize=(3.62, height), layout="constrained")
    axis.tick_params(length=2.5, pad=3, labelsize=10)
    axis.set_axisbelow(True)
    return figure, axis


def score_boxes(samples, labels, colors, name, xlabel=None):
    figure, axis = column_plot(1.96 if xlabel is None else 2.1)
    boxes = axis.boxplot(
        samples, patch_artist=True, widths=0.53, whis=(0, 100),
        medianprops={"color": INK, "linewidth": 1.65},
        whiskerprops={"color": INK, "linewidth": 0.82},
        capprops={"color": INK, "linewidth": 0.82},
    )
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set(facecolor=to_rgba(color, 0.23), edgecolor=color, linewidth=1.3)
    axis.set(
        xticks=np.arange(1, len(samples) + 1), xticklabels=labels,
        ylim=(-0.06, 4.08), yticks=range(5), ylabel="State Empathy score",
    )
    if xlabel:
        axis.set_xlabel(xlabel)
    else:
        axis.tick_params(axis="x", labelsize=9.0)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    export(figure, name)


def empathy_distributions():
    matrix = pd.read_csv(
        ROOT / "outputs/02_exploratory_analysis/tables/participant_scene_matrix.csv",
        usecols=list(SCENE_ORDER),
    )
    score_boxes(
        [matrix[scene].dropna() for scene in SCENE_ORDER], SCENE_ORDER,
        [SCENE_COLORS[scene] for scene in SCENE_ORDER], "figure_01_empathy_by_scene",
    )

    scores = pd.read_csv(ROOT / "data/state_empathy_dataset.csv", usecols=KEYS + ["state_empathy", "target_arousal"])
    ratings = pd.read_csv(
        ROOT / "data/video_level_valence_arousal_minmax.csv", usecols=KEYS + ["target_valence"],
    )
    matched = scores.merge(ratings, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not matched["_merge"].eq("both").all():
        raise ValueError("The archived state empathy and valence rows do not align.")
    valid = matched.loc[matched["target_valence"].isin(range(5))]
    groups = [valid.loc[valid["target_valence"].eq(rating), "state_empathy"] for rating in range(5)]
    labels = [f"{rating}\n({len(group)})" for rating, group in enumerate(groups)]
    score_boxes(
        groups, labels, [PRIMARY, PRIMARY, INDIVIDUAL, PRIMARY, PRIMARY],
        "figure_02_empathy_by_valence", "Self-reported Valence (n scenes)",
    )



    arousal_groups = [matched.loc[matched["target_arousal"].eq(rating), "state_empathy"]
                      for rating in range(5)]
    arousal_labels = [f"{rating}\n({len(group)})" for rating, group in enumerate(arousal_groups)]
    score_boxes(arousal_groups, arousal_labels, [E02] * 5,
                "figure_03_empathy_by_arousal", "Self-reported Arousal (n scenes)")


def modelling_comparison():
    joint = pd.read_csv(EXPERIMENTS / (
        "05_joint_and_valence_aware_optimisation/"
        "joint_optimisation/comparison/tables/final_performance.csv"
    )).set_index("pipeline")["balanced_accuracy"]
    ensemble = pd.read_csv(EXPERIMENTS / (
        "06_multimodal_fusion_and_ensembles/"
        "final_ensemble_optimisation/comparison/tables/final_performance.csv"
    )).set_index("pipeline")["balanced_accuracy"]
    transformers = pd.read_csv(EXPERIMENTS / (
        "07_transformer_foundation_models/"
        "transformer_foundation_optimisation/comparison/tables/final_performance.csv"
    )).set_index("pipeline")["balanced_accuracy"]
    selective = pd.read_csv(EXPERIMENTS / (
        "08_selective_multimodal_stacking/"
        "selective_multimodal_optimisation/comparison/tables/performance.csv"
    )).set_index("pipeline")["balanced_accuracy"]
    extended = pd.read_csv(EXPERIMENTS / "09_additional_sensor_features/tables/performance.csv")
    extended = extended.set_index("experiment")["balanced_accuracy"]
    final = pd.read_csv(ML_OUTPUTS / "final_r02/tables/performance.csv")
    final = final.set_index("arm")["balanced_accuracy"]
    dummy = pd.read_csv(EXPERIMENTS / (
        "01_initial_models_and_targets/initial_experiments/E01/tables/"
        "initial_experiments/e01_t02-a_performance.csv"
    ))
    chance = dummy.loc[dummy["model_label"].eq("Dummy majority"), "balanced_accuracy"].iloc[0]
    methods = [
        ("Majority dummy", [chance, chance]),
        ("Logistic reference", joint[["Initial E01", "Initial E02"]]),
        ("Joint optimisation", joint[["Optimised E01", "Optimised E02"]]),
        ("Valence-aware", ensemble[["Iteration 2 E01", "Iteration 2 E02"]]),
        ("Multimodal fusion", ensemble[["Iteration 3 E01", "Iteration 3 E02"]]),
        ("Score ensemble", ensemble[["Iteration 4 E01", "Iteration 4 E02"]]),
        ("Transformers / TabPFN", transformers[["Transformer phase E01", "Transformer phase E02"]]),
        ("Selective stacking", selective[["Selective stacking E01", "Selective stacking E02"]]),
        ("Extended features", extended[["E01-EXT", "E02-EXT"]]),
        ("Standardised fusion", final[["E01", "E02"]]),
    ]
    scores = 100 * np.array([values for _, values in methods])
    reference = 100 * chance
    positions = np.arange(len(methods))
    figure, axis = column_plot(3.25)
    axis.axhspan(len(methods) - 1.44, len(methods) - 0.56, color="#E9F2F1")
    for column, color, label, offset in [(0, E01, "Sensors", -.16),
                                          (1, E02, "Sensors + Valence", .16)]:
        axis.barh(positions + offset, scores[:, column] - reference, left=reference,
                  color=color, height=.28, label=label)
    axis.axvline(reference, color=INK, linewidth=.9, linestyle="--")
    axis.text(reference + .35, 0, "50 for both", va="center", fontsize=8.7, color=INK)
    axis.set(yticks=positions, yticklabels=[name for name, _ in methods],
             xticks=[46, 50, 54, 58, 60], xlim=(46, 60.3),
             ylim=(-.52, len(methods) - .48), xlabel="Balanced accuracy (%)")
    axis.tick_params(axis="y", labelsize=9.3)
    axis.invert_yaxis()
    axis.grid(axis="x", color=GRID, linewidth=.6)
    axis.legend(loc="lower right", bbox_to_anchor=(1, 1.012), ncols=2,
                fontsize=9.2, frameon=False, borderaxespad=0, columnspacing=.9)
    export(figure, "figure_05_modelling_comparison")


def held_out_confusion():
    figure, axes = plt.subplots(ncols=2, figsize=(3.62, 1.95), layout="constrained")
    shade = LinearSegmentedColormap.from_list("confusion", ["#F7FBFF", "#285174"])
    saved = pd.read_csv(ML_OUTPUTS / "interpretation_r02/tables/confusion.csv")
    for ax, arm, title, color in zip(
        axes, ["E01", "E02"], ["(a) E01", "(b) E02"], [E01, E02], strict=True
    ):
        prediction = pd.read_csv(ML_OUTPUTS / f"final_r02/predictions/{arm}.csv")
        counts = pd.crosstab(prediction["encoded_target"], prediction["prediction"]).to_numpy()
        fraction = counts / counts.sum(axis=1, keepdims=True)
        reference = saved[saved["arm"].eq(arm)]
        if (not np.array_equal(counts.ravel(), reference["count"])
                or not np.allclose(fraction.ravel(), reference["row_fraction"])):
            raise ValueError(f"The {arm} prediction counts differ from the frozen summary.")
        ax.imshow(fraction, cmap=shade, vmin=0, vmax=1)
        ax.set(xticks=[0, 1], xticklabels=["Low", "High"],
               yticks=[0, 1], yticklabels=["Low", "High"])
        ax.tick_params(length=0, pad=2, labelsize=10)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_title(title, fontsize=10, color=color, weight="semibold", pad=3)
        for (row, column), count in np.ndenumerate(counts):
            rate = fraction[row, column]
            ax.text(column, row, f"{count}\n{rate:.1%}", ha="center", va="center",
                    fontsize=10.2, linespacing=1.23, color="white" if rate >= .61 else INK)
    axes[0].set_ylabel("Observed", fontsize=10)
    figure.supxlabel("Predicted State Empathy", fontsize=10)
    export(figure, "figure_06_confusion")


def archived_scene_descriptives():
    """Read Notebook 06's saved table without executing the analysis."""
    path = ROOT / "notebooks/06_statistical_analysis.ipynb"
    notebook = json.loads(path.read_text())
    cell = next(cell for cell in notebook["cells"]
                if "C_scene_descriptives.csv" in "".join(cell["source"]))
    for output in cell["outputs"]:
        html = "".join(output["data"]["text/html"])
        table = ElementTree.fromstring(html[html.index("<table"):html.index("</table>") + 8])
        columns = [column.text for column in table.findall("thead/tr/th")[1:]]
        if columns[:4] == ["outcome", "scene", "n", "median"]:
            return pd.DataFrame(
                [[value.text for value in row.findall("td")] for row in table.findall("tbody/tr")],
                columns=columns,
            )
    raise ValueError("Notebook 06's saved scene descriptives table was not found.")


def high_empathy_by_scene():
    archived = archived_scene_descriptives()
    archived = archived[archived["outcome"].isin(["actual_empathy", "E02"])].copy()
    # Recover exact integer counts from the display rounded to four decimal places.
    archived["high"] = (archived["mean"].astype(float) * archived["n"].astype(int)).round().astype(int)
    archived["rate"] = archived["high"] / archived["n"].astype(int)
    rates = archived.pivot(index="scene", columns="outcome", values="rate").reindex(SCENE_ORDER)

    held_out = pd.read_csv(ML_OUTPUTS / "final_r02/predictions/E02.csv")
    labels = (held_out["encoded_target"].sum(), held_out["prediction"].sum())
    expected = held_out.groupby("scene_index")[["encoded_target", "prediction"]].agg(["sum", "count"])
    for index, scene in enumerate(SCENE_ORDER, 1):
        for outcome, field in [("actual_empathy", "encoded_target"), ("E02", "prediction")]:
            if not np.isclose(rates.loc[scene, outcome], expected.loc[index, (field, "sum")] /
                              expected.loc[index, (field, "count")]):
                raise ValueError(f"Frozen predictions do not match the Notebook 06 table for {scene}.")
    if tuple(archived.groupby("outcome")["high"].sum().loc[["actual_empathy", "E02"]]) != labels:
        raise ValueError("Notebook 06 High counts do not match the frozen predictions.")

    figure, axis = column_plot(2.15)
    positions = np.arange(len(SCENE_ORDER))
    axis.bar(positions - 0.18, rates["actual_empathy"] * 100, width=0.33, label="Self-report",
             facecolor="#F2F4F6", edgecolor=INK, hatch="///", linewidth=0.75)
    axis.bar(positions + 0.18, rates["E02"] * 100, width=0.33, label="E02 prediction",
             color=E02, edgecolor=E02, linewidth=0.75)
    axis.set(
        xticks=positions, xticklabels=SCENE_ORDER, xlim=(-0.45, 3.45), ylim=(0, 100),
        yticks=range(0, 101, 25), ylabel="High State Empathy (%)",
    )
    axis.tick_params(axis="x", labelsize=8.3)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2,
                frameon=False, fontsize=10, borderaxespad=0, columnspacing=1.15)
    export(figure, "figure_07_high_empathy_by_scene")


def modality_importance():
    values = pd.read_csv(ML_OUTPUTS / "interpretation_r02/modality_importance/grouped_modality_importance.csv")
    values = values.loc[values["arm"].eq("E02") & values["perturbation"].eq("Direct modality")]
    values = values.sort_values("mean_decrease_pp", ascending=False)
    figure, axis = column_plot(1.98)
    bars = axis.barh(values["display_name"], values["mean_decrease_pp"], color=E02, height=0.58)
    axis.bar_label(bars, labels=[f"{value:.2f}" for value in values["mean_decrease_pp"]],
                   padding=3, fontsize=9.8, color=INK)
    axis.invert_yaxis()
    axis.set(xlabel="Balanced accuracy loss (pp)", xticks=range(0, 9, 2), xlim=(0, 8.1))
    axis.grid(axis="x", color=GRID, linewidth=0.6)
    export(figure, "figure_08_modality_importance")


def main():
    use_plot_style()
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "pdf.fonttype": 42})
    empathy_distributions()
    modelling_comparison()
    held_out_confusion()
    high_empathy_by_scene()
    modality_importance()


if __name__ == "__main__":
    main()
