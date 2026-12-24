"""Matched held-out metrics, participant bootstrap and figures for the Arousal extension."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from ..plotting import (
    MODEL_COMPARISON_COLORS, PRIMARY, REFERENCE_LINE, SCORE_HEATMAP,
    new_figure, save_figure, use_plot_style,
)
from .data import KEYS
from .evaluation import evaluate
from .feature_selection_stability import _valid_draws, participant_weights
from .fusion_workflow import METRICS, _differences
from .io import _atomic_write, write_csv
from .joint_optimisation import DEFINITION

ARM_NAMES = {
    "E01": "Sensors",
    "E02": "Sensors + predicted Valence",
    "E03": "Sensors + Arousal",
    "E04": "Sensors + predicted Valence + Arousal",
}
COLORS = {**MODEL_COMPARISON_COLORS, "E03": "#8C79AA", "E04": "#CA9B43"}
PAIRS = (("E03", "E01"), ("E04", "E02"), ("E04", "E03"), ("E02", "E01"))


def evaluate_extension(output, predictions, plan):
    """Use common participant-bootstrap draws for absolute BA and all paired differences."""
    observed = predictions["E01"]
    truth = observed["encoded_target"].to_numpy()
    groups, people = pd.factorize(observed.index.get_level_values(KEYS[0]), sort=True)
    draws, seed = plan["bootstrap_draws"], plan["random_seed"]
    weights = participant_weights(len(people), draws, seed)
    weights = weights[_valid_draws(truth, groups, weights)]
    counts = np.zeros((len(people), 2), dtype=int)
    np.add.at(counts, (groups, truth), 1)
    totals = weights @ counts

    performance, confusion = [], []
    for arm, table in predictions.items():
        pd.testing.assert_index_equal(table.index, observed.index)
        np.testing.assert_array_equal(table["encoded_target"], truth)
        np.testing.assert_array_equal(table["outer_fold"], observed["outer_fold"])
        decisions = table["prediction"].to_numpy()
        values = evaluate("binary", truth, decisions, DEFINITION.classes, table["roc_score"].to_numpy())
        correct = np.zeros_like(counts)
        np.add.at(correct, (groups, truth), truth == decisions)
        estimates = ((weights @ correct) / totals).mean(axis=1)
        lower, upper = np.quantile(estimates[1:], [.025, .975])
        row = {"arm": arm, "inputs": ARM_NAMES[arm], "balanced_accuracy_ci_lower": lower,
               "balanced_accuracy_ci_upper": upper, "dummy_balanced_accuracy": plan["dummy_balanced_accuracy"],
               "valid_participant_draws": len(weights) - 1, "seed": seed}
        row.update({key: values[key] for key in ("balanced_accuracy", "accuracy", "macro_f1", "weighted_f1", "roc_auc")})
        row.update({f"{label.lower()}_{metric}": value for label, metrics in values["per_class"].items()
                    for metric, value in metrics.items()})
        performance.append(row)
        for i, actual in enumerate(DEFINITION.classes):
            for j, predicted in enumerate(DEFINITION.classes):
                count = values["confusion_matrix"][i][j]
                confusion.append({"arm": arm, "actual": actual, "predicted": predicted, "count": count,
                                  "row_fraction": count / values["per_class"][actual]["support"]})

    performance = pd.DataFrame(performance).set_index("arm")
    contrasts = []
    for added, base in PAIRS:
        result = _differences({"E01": predictions[base], "E02": predictions[added]},
                              truth, groups, len(people), draws, seed)
        expected = 100 * (performance.loc[added, list(METRICS)] - performance.loc[base, list(METRICS)])
        np.testing.assert_allclose(result["difference_pp"], expected.to_numpy(dtype=float), rtol=0, atol=1e-12)
        contrasts.append(result.assign(comparison=f"{added} − {base}", augmented_arm=added, reference_arm=base))
    paired = pd.concat(contrasts, ignore_index=True)
    performance, confusion = performance.reset_index(), pd.DataFrame(confusion)
    for name, table in (("performance", performance), ("confusion_matrices", confusion), ("paired_comparisons", paired)):
        write_csv(output / "tables" / f"{name}.csv", table)
    return performance, confusion, paired


def export_figures(output, performance, confusion, paired):
    """Save four standalone figures with participant-based intervals and class counts."""
    use_plot_style()
    figures = []
    fig, axis = new_figure("Held-out balanced accuracy", kind="horizontal")
    axis.axvline(performance["dummy_balanced_accuracy"].iat[0], **REFERENCE_LINE, label="50% dummy")
    for i, row in enumerate(performance.itertuples(index=False)):
        color = COLORS[row.arm]
        axis.hlines(i, row.balanced_accuracy_ci_lower, row.balanced_accuracy_ci_upper, color=color, linewidth=1.8)
        axis.scatter(row.balanced_accuracy, i, color=color, zorder=3)
    axis.set(yticks=range(len(performance)), yticklabels=[f"{r.arm}  {r.inputs}" for r in performance.itertuples()],
             xlabel="Balanced accuracy (95% CI)")
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.margins(y=.18)
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x")
    axis.legend(loc="upper right")
    figures.append(("figure_01_balanced_accuracy", fig))

    for number, arm in enumerate(("E03", "E04"), 2):
        table = confusion.loc[confusion["arm"].eq(arm)]
        matrix = table["row_fraction"].to_numpy().reshape(2, 2)
        counts = table["count"].to_numpy().reshape(2, 2)
        fig, axis = new_figure(f"{arm} held-out confusion matrix", kind="correlation")
        edges = np.arange(3) - .5
        shade = axis.pcolormesh(edges, edges, matrix, cmap=SCORE_HEATMAP, vmin=0, vmax=1)
        for i, j in np.ndindex(2, 2):
            axis.text(j, i, f"{counts[i, j]}\n{matrix[i, j]:.1%}", color="white" if matrix[i, j] < .53 else "#111827",
                      ha="center", va="center")
        axis.grid(False)
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=DEFINITION.classes, yticklabels=DEFINITION.classes,
                 xlabel="Predicted Empathy", ylabel="Observed Empathy", aspect="equal", ylim=(1.5, -.5))
        colorbar = fig.colorbar(shade, ax=axis, format=PercentFormatter(1, decimals=0),
                                label="Share of observed class", shrink=.84)
        colorbar.solids.set_rasterized(False)
        figures.append((f"figure_{number:02d}_{arm.lower()}_confusion", fig))

    differences = paired.loc[paired["metric"].eq("balanced_accuracy")]
    y = np.arange(len(differences))
    fig, axis = new_figure("Paired changes in balanced accuracy", kind="horizontal")
    axis.axvline(0, **REFERENCE_LINE)
    axis.hlines(y, differences["ci_lower_pp"], differences["ci_upper_pp"], color=PRIMARY, linewidth=1.8)
    axis.scatter(differences["difference_pp"], y, color=PRIMARY, zorder=3)
    axis.set(yticks=y, yticklabels=differences["comparison"],
             xlabel="Difference (percentage points, paired 95% CI)")
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x")
    figures.append(("figure_04_paired_balanced_accuracy", fig))

    for name, figure in figures:
        save_figure(figure, output / "figures", name)
        plt.close(figure)
    return [output / "figures" / f"{name}.png" for name, _ in figures]


def write_interpretation(output, performance, paired):
    """Tie the four primary contrasts to the archived Notebook 06 findings."""
    rates = performance.set_index("arm")["balanced_accuracy"].mul(100)
    differences = paired.loc[paired["metric"].eq("balanced_accuracy")]
    summary = ["# Arousal extension of frozen R02", "",
               "Held-out balanced accuracy was " + ", ".join(f"{arm} {value:.2f}%" for arm, value in rates.items()) + ".",
               "", "The paired comparisons below use 5,000 participant-block draws with seed 42.", ""]
    labels = ["Arousal with sensors", "Arousal with sensors and predicted Valence",
              "Predicted Valence with sensors and Arousal", "Predicted Valence with sensors"]
    for label, row in zip(labels, differences.itertuples(index=False), strict=True):
        if row.ci_lower_pp > 0:
            conclusion = "The interval supports a positive increment on this cohort."
        elif row.ci_upper_pp < 0:
            conclusion = "The interval supports a decrease on this cohort."
        else:
            conclusion = "The interval includes zero, so the increment is inconclusive."
        summary.append(f"- **{label} ({row.comparison})**. {row.difference_pp:+.2f} pp "
                       f"(95% CI {row.ci_lower_pp:+.2f} to {row.ci_upper_pp:+.2f}). {conclusion}")
    if (differences["ci_lower_pp"].le(0) & differences["ci_upper_pp"].ge(0)).all():
        summary.extend(["", "The matched intervals leave the added value of Arousal unresolved in both settings. "
                        "They also leave the added value of predicted Valence unresolved when Arousal is available."])
    summary.extend(["",
        "Notebook 06 found that adding self-reported Arousal improved the explanatory mixed model for the continuous "
        "empathy score after adjustment for scene, video version and self-reported Valence (M4 versus M3, "
        "likelihood-ratio χ²(1) = 62.04, 383 scenes). In its supplementary full-cohort model with predicted Valence "
        "(A3, 384 scenes), a one-step within-participant increase in Arousal was associated with +0.299 empathy "
        "points (95% CI +0.210 to +0.388). The exploratory predicted Valence × Arousal coefficient was +0.221 "
        "empathy points per Arousal step (95% CI +0.082 to +0.359, A5, 383 scenes). These associations motivated "
        "the held-out comparison. The comparison estimates incremental classification performance on the fixed "
        "T02-A target and does not estimate the mixed-model interaction or impose an explicit interaction feature.", "",
        "E03 and E04 are questionnaire-assisted reference models. They use the participant's own post-scene Arousal "
        "rating. Automatically predicted Arousal was outside this comparison. Empathy and Arousal were both "
        "self-reported, so shared-method variance may contribute. The bootstrap conditions on the fixed nested "
        "held-out predictions and omits refitting and model reselection. All findings are exploratory on the "
        "original cohort. Independent participants would be needed to confirm transfer.", "",
        "This completes the focused Arousal extension. Retain E03 and E04 as questionnaire-assisted references and "
        "keep the frozen R02 sensor-based evaluation as the deployment reference.", ""])
    text = "\n".join(summary)
    _atomic_write(output / "interpretation.md", text)
    return text
