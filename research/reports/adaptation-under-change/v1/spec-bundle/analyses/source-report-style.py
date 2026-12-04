"""Shared visual conventions for report figures; values and intervals stay caller-owned."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

COLOURS = ("#275d82", "#b45b35", "#487c60", "#80649b")


@contextmanager
def chart_style() -> Iterator[None]:
    """Use locally scoped, reproducible Matplotlib styling for report charts."""
    import matplotlib
    from cycler import cycler

    with matplotlib.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": "#292929",
            "axes.labelcolor": "#454545",
            "axes.edgecolor": "#b9b9b5",
            "axes.titleweight": "normal",
            "axes.titlesize": 11,
            "axes.titlepad": 13,
            "axes.labelpad": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(color=COLOURS),
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "grid.color": "#deded9",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 180,
        }
    ):
        yield


def style_axis(axis: Any) -> None:
    """Keep visual guides behind data and emphasise the outcome axis."""
    axis.set_axisbelow(True)
    axis.grid(axis="y")
    axis.tick_params(which="both", length=3)
    axis.spines[["top", "right"]].set_visible(False)


def plot_interval(
    axis: Any, x: Any, values: Any, *, colour: str, label: str = "", marker: str = "o"
) -> None:
    """Plot means and supplied interval endpoints without smoothing or clipping."""
    data = np.asarray([[np.nan if v is None else v for v in row] for row in values])
    axis.fill_between(x, data[:, 1], data[:, 2], color=colour, alpha=0.10, linewidth=0)
    axis.vlines(x, data[:, 1], data[:, 2], color=colour, alpha=0.45, linewidth=0.8)
    axis.plot(x, data[:, 0], color=colour, marker=marker, markersize=4, linewidth=1.5, label=label)
