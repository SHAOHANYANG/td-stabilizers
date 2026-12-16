"""Shared plotting style."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

LOSS_COLORS = {
    "mse": "#257de0",
    "two_hot": "#f47230",
    "hl_gauss": "#00b894",
    "mse_tanh": "#f2a600",
}
LOSS_LABELS = {
    "mse": "MSE",
    "two_hot": "Two-Hot",
    "hl_gauss": "HL-Gauss",
    "mse_tanh": "MSE (tanh-bounded)",
}
NORM_LABELS = {"layer_norm": "LayerNorm", "none": "no norm"}
NORM_STYLES = {"layer_norm": "-", "none": (0, (4, 2))}
GAME_LABELS = {
    "Asterix-MinAtar": "Asterix",
    "Breakout-MinAtar": "Breakout",
    "Freeway-MinAtar": "Freeway",
    "SpaceInvaders-MinAtar": "Space Invaders",
}


def use_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "lines.linewidth": 1.5,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def save(fig: plt.Figure, path) -> None:
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.png")
    plt.close(fig)


def millions(x, _pos=None) -> str:
    return f"{x / 1e6:g}M"
