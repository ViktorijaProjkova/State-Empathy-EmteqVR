"""Shared styles and export settings for state empathy figures."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .scene_mapping import SCENE_MAPPING


SCENE_COLORS = {
    "Anger": "#B96D64",
    "Sadness": "#527DA8",
    "Happiness": "#CA9B43",
    "Anxiousness": "#8C79AA",
}
SCENE_MARKERS = {"Anger": "^", "Sadness": "s", "Happiness": "o", "Anxiousness": "D"}
SCENE_ORDER = tuple(SCENE_MAPPING.values())
PRIMARY = "#527DA8"
SECONDARY = "#287B80"
INDIVIDUAL = "#94A3B8"
INK = "#374151"
GRID = "#E5E7EB"
MISSING = "#D1D5DB"
EMPATHY_CLASS_COLORS = {"Low": "#4878A8", "Medium": "#9CA3AF", "High": "#D2A044"}
CLASS_COUNT_COLORS = {1: "#7A8594", 2: "#527DA8", 3: "#287B80"}
VALENCE_CLASS_COLORS = {0: "#4878A8", 1: "#D2A044"}
MODEL_COMPARISON_COLORS = {"E01": "#7A8594", "E02": "#287B80"}
BALANCING_COLORS = {"none": "#7A8594", "class_weight": "#527DA8", "random_oversampling": "#A37A29"}

SCORE_LIMITS = (-0.18, 4.18)
SCORE_TICKS = (0, 1, 2, 3, 4)
SCORE_HEATMAP = "cividis"
CORRELATION_HEATMAP = "RdBu_r"
CORRELATION_LIMITS = (-1, 1)
REFERENCE_LINE = {"color": INK, "linestyle": "--", "linewidth": 1.2}

FIGURE_SIZES = {
    "standard": (7, 4.5),
    "boxplot": (7, 5),
    "scatter": (6, 5),
    "correlation": (6, 5),
    "participant_heatmap": (7, 8),
    "horizontal": (8, 5),
}


def use_plot_style():
    """Apply the project style before creating figures."""
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": "white",
        "figure.constrained_layout.h_pad": 0.08,
        "figure.constrained_layout.w_pad": 0.08,
        "figure.figsize": FIGURE_SIZES["standard"],
        "figure.labelsize": 10,
        "axes.facecolor": "white",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titleweight": "semibold",
        "axes.titlesize": 14,
        "axes.titlepad": 10,
        "axes.labelsize": 12,
        "axes.edgecolor": INDIVIDUAL,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def new_figure(title, kind="standard", note=None):
    """Create one figure with a single plotting axis."""
    figure = plt.figure(figsize=FIGURE_SIZES[kind], layout="constrained")
    axis = figure.add_subplot()
    axis.set_title(title, loc="left")
    if note:
        figure.supxlabel(note)
    return figure, axis


def save_figure(figure, directory, filename):
    """Save a figure as a 300 DPI PNG and a vector PDF."""
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{filename}.png", dpi=300)
    figure.savefig(directory / f"{filename}.pdf", metadata={"CreationDate": None})


def count_bars(
    counts: pd.Series, title: str, xlabel: str, colors=PRIMARY, *,
    percentages: bool = False, y_max: float | None = None,
) -> mpl.figure.Figure:
    """Plot a single count distribution with direct count labels."""
    figure, axis = new_figure(title)
    bars = axis.bar([str(value) for value in counts.index], counts, color=colors, width=0.65)
    labels = [f"{value} ({value / counts.sum():.1%})" if percentages else str(value) for value in counts]
    axis.bar_label(bars, labels=labels, padding=3)
    axis.set(xlabel=xlabel, ylabel="Observations", ylim=(0, y_max or max(counts.max(), 1) * 1.18))
    axis.grid(axis="y")
    return figure


def grouped_count_bars(
    counts: pd.DataFrame, title: str, xlabel: str, ylabel: str, colors: dict,
    *, categories_label: str | None = None, y_max: float | None = None,
) -> mpl.figure.Figure:
    """Compare groups with directly labelled bars and a shared axis."""
    figure, axis = new_figure(title, kind="horizontal")
    center = np.arange(len(counts))
    width = 0.76 / len(counts.columns)
    for i, (label, values) in enumerate(counts.items()):
        offset = (i - (len(counts.columns) - 1) / 2) * width
        bars = axis.bar(center + offset, values, width=width, label=label, color=colors[label])
        axis.bar_label(bars, padding=3)
    axis.set_xticks(center, counts.index)
    axis.set(xlabel=xlabel, ylabel=ylabel, ylim=(0, y_max or max(counts.to_numpy().max(), 1) * 1.24))
    axis.legend(title=categories_label, loc="upper right", ncols=len(counts.columns))
    axis.grid(axis="y")
    return figure


def feature_correlation_heatmap(
    correlation: pd.DataFrame, groups: pd.Series, title: str,
) -> mpl.figure.Figure:
    """Draw an annotated Spearman matrix ordered by modality and numbered by feature."""
    size = len(groups)
    figure, axis = new_figure(title, kind="correlation")
    width = max(7, size * 0.27 + 2)
    figure.set_size_inches(width, width * 0.95)
    values = correlation.loc[groups.index, groups.index].to_numpy()
    palette = mpl.colormaps[CORRELATION_HEATMAP].with_extremes(bad=MISSING)
    mesh = axis.pcolormesh(values, cmap=palette, vmin=CORRELATION_LIMITS[0], vmax=CORRELATION_LIMITS[1])
    figure.colorbar(mesh, ax=axis, shrink=0.79, label="Spearman ρ")
    axis.set(aspect="equal", xlabel="Feature ID", ylabel="Feature ID")
    axis.invert_yaxis()
    centers = np.arange(size) + 0.5
    labels = np.arange(1, size + 1)
    axis.set_xticks(centers, labels, fontsize=8)
    axis.set_yticks(centers, labels, fontsize=8)
    axis.tick_params(length=0)
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            axis.text(j + 0.5, i + 0.5, f"{value:.2f}", ha="center", va="center",
                      color="white" if abs(value) >= 0.65 else INK, fontsize=5.7)
    ends = np.cumsum(groups.value_counts(sort=False))
    for edge in ends.iloc[:-1]:
        axis.axhline(edge, color=INK, linewidth=0.55)
        axis.axvline(edge, color=INK, linewidth=0.55)
    return figure


def baseline_algorithm_plot(
    scores: pd.DataFrame, title: str, xlabel: str, x_limits: tuple[float, float],
) -> mpl.figure.Figure:
    """Compare FS01 and FS02 within each algorithm for a single target."""
    figure, axis = new_figure(title, kind="horizontal")
    rows = np.arange(len(scores))
    for i, (original, extended) in enumerate(scores[["FS01", "FS02"]].to_numpy()):
        axis.plot([original, extended], [i, i], color=INDIVIDUAL, zorder=1)
    for representation, marker, color in (("FS01", "o", PRIMARY), ("FS02", "D", SECONDARY)):
        axis.scatter(scores[representation], rows, label=representation, marker=marker, color=color, zorder=2)
    axis.set_yticks(rows, scores.index)
    axis.set(xlabel=xlabel, xlim=x_limits, ylim=(len(rows) + 0.45, -0.65))
    axis.legend(loc="lower right", ncols=2)
    axis.grid(axis="x")
    return figure


def baseline_feature_difference_plot(
    differences: pd.Series, title: str, xlabel: str, x_limit: float,
) -> mpl.figure.Figure:
    """Show the paired performance gain from extending the sensor representation."""
    figure, axis = new_figure(title, kind="horizontal")
    rows = np.arange(len(differences))
    axis.axvline(0, **REFERENCE_LINE)
    axis.hlines(rows, 0, differences, colors=INDIVIDUAL)
    axis.scatter(differences, rows, color=SECONDARY)
    axis.set_yticks(rows, differences.index)
    axis.set(xlabel=xlabel, xlim=(-x_limit, x_limit))
    axis.invert_yaxis()
    axis.grid(axis="x")
    return figure


def observed_empathy_plot(
    observed: pd.Series, predicted: pd.Series, title: str, limits: tuple[float, float],
    *, color=PRIMARY,
) -> mpl.figure.Figure:
    """Show held-out numeric predictions against the original empathy scores."""
    figure, axis = new_figure(title, kind="scatter")
    axis.plot(limits, limits, **REFERENCE_LINE)
    axis.scatter(observed, predicted, color=color, alpha=0.32, s=20, edgecolors="none")
    axis.set(xlabel="Observed empathy score", ylabel="Predicted empathy score",
             xlim=limits, ylim=limits, aspect="equal")
    axis.grid()
    return figure


def baseline_confusion_plot(counts: pd.DataFrame, title: str, *, maximum: int | None = None) -> mpl.figure.Figure:
    """Display observed-class by predicted-class counts in the configured order."""
    figure, axis = new_figure(title, kind="correlation")
    maximum = maximum if maximum is not None else max(counts.to_numpy().max(), 1)
    cells = axis.pcolormesh(counts, cmap="Blues", vmin=0, vmax=maximum)
    figure.colorbar(cells, ax=axis, label="Observations", shrink=0.85)
    for (i, j), value in np.ndenumerate(counts.to_numpy()):
        axis.text(j + 0.5, i + 0.5, f"{value:d}", ha="center", va="center",
                  color="white" if value > maximum * 0.58 else INK)
    axis.set_xticks(np.arange(len(counts.columns)) + 0.5, counts.columns)
    axis.set_yticks(np.arange(len(counts)) + 0.5, counts.index)
    axis.set(xlabel="Predicted class", ylabel="Observed class", aspect="equal")
    axis.invert_yaxis()
    return figure
