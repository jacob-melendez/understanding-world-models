"""Shared matplotlib style (owner: S1).

Usage::

    from spectral_forensics.plotting import setup_style, savefig, COLORS, COL_W, FULL_W
    setup_style()
    fig, ax = plt.subplots(figsize=(COL_W, 0.7 * COL_W))
    ...
    savefig(fig, "fig1_drift_vs_horizon")   # → figures/fig1_drift_vs_horizon.pdf + .png

Colours are the Okabe–Ito colour-blind-safe palette. Sizes are for an 11pt article with 1in margins
(text width 6.5in): ``FULL_W`` for a full-width figure, ``COL_W`` for a single panel at ~half width.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless; harmless if a backend is already set interactively
import matplotlib.pyplot as plt  # noqa: E402

from .spectra import BANDS  # noqa: E402

# Okabe–Ito
OI = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}

COLORS: dict[str, str] = {
    # real vs generated
    "real": OI["black"],
    "gen": OI["vermillion"],
    # spatial-frequency bands
    "low": OI["blue"],
    "mid": OI["green"],
    "high": OI["orange"],
    # RQ2 metrics (one colour each)
    "mse": OI["black"],
    "ssim": OI["grey"],
    "drift": OI["vermillion"],
    "corr_low": OI["blue"],
    "corr_mid": OI["green"],
    "corr_high": OI["orange"],
    "share_high_gen": OI["purple"],
    "flicker_gen": OI["skyblue"],
    # correction conditions (RQ3)
    "none": OI["vermillion"],
    "spectral": OI["blue"],
    # theory curves / annotations
    "theory": OI["grey"],
}

# games
GAME_COLORS: dict[str, str] = {"Breakout": OI["blue"], "Pong": OI["vermillion"], "Boxing": OI["green"], "Freeway": "#882255"}  # Tol wine: distinct from the metric colours

METRIC_LABELS: dict[str, str] = {
    "mse": "pixel MSE", "ssim": "SSIM", "drift": r"spectral drift $D(t)$",
    "corr_low": r"$\rho_\mathrm{low}$", "corr_mid": r"$\rho_\mathrm{mid}$", "corr_high": r"$\rho_\mathrm{high}$",
    "share_high_gen": "high-band share (gen)", "flicker_gen": "flicker index (gen)",
}

TEXT_W = 6.5  # inches, 11pt article with 1in margins
FULL_W = TEXT_W
COL_W = 3.2

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"


def setup_style() -> None:
    """Clean, readable style sized for an 11pt LaTeX article (8–9pt fonts at the final print size)."""
    plt.rcParams.update({
        "figure.figsize": (COL_W, 0.75 * COL_W),
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "lines.linewidth": 1.2,
        "lines.markersize": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "image.cmap": "viridis",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.prop_cycle": matplotlib.cycler(color=[OI[c] for c in
                                                    ("blue", "vermillion", "green", "orange", "purple",
                                                     "skyblue", "black", "yellow")]),
    })


def shade_bands(ax, alpha: float = 0.08, labels: bool = True, y: float = 0.97) -> None:
    """Shade the low/mid/high radial bands (half-open [lo, hi) in r) on an axis whose x is r."""
    for name, (lo, hi) in BANDS.items():
        ax.axvspan(lo - 0.5 if lo > 1 else lo, hi - 0.5, color=COLORS[name], alpha=alpha, lw=0)
        if labels:
            xm = (lo * (hi - 1)) ** 0.5 if ax.get_xscale() == "log" else 0.5 * (lo + hi - 1)
            ax.text(xm, y, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    color=COLORS[name], fontsize=6.5)


def savefig(fig, name: str, fig_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Write figures/<name>.pdf and figures/<name>.png (dpi 200). Returns both paths."""
    d = Path(fig_dir) if fig_dir is not None else FIG_DIR
    d.mkdir(parents=True, exist_ok=True)
    pdf = d / f"{name}.pdf"
    png = d / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    return pdf, png
