"""Shared styles and export settings for state empathy figures."""

import matplotlib as mpl
import matplotlib.pyplot as plt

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
