#!/usr/bin/env python
"""README key figure: which spatial-frequency band departs from the real game first?

Left: fraction of rollouts whose band-limited correlation has departed by each step (Pong and Boxing).
Right: median departure step of each band in all four games, including the two where the high band is not first.

A band departs at the first step t >= 4 where its correlation error stays above half its chance level for 5 steps
(the RQ1 rule of scripts/04_figures_core.py, which this script reuses). Needs only the committed results/.
Output: figures/fig_readme_band_order.png and .pdf
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("core04", ROOT / "scripts" / "04_figures_core.py")
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

BANDS = ["low", "mid", "high"]
BAND_TEXT = {"low": "low band (coarse layout)", "mid": "mid band", "high": "high band (fine detail)"}
STYLE = {"low": "-", "mid": (0, (4, 1.5)), "high": "-"}
MARK = {"low": "s", "mid": "D", "high": "o"}
CURVES = ["Pong", "Boxing"]
T_MAX = 60
INK, MUTED = "#222222", "#666666"


def departure_steps(games) -> dict[str, dict[str, np.ndarray]]:
    """{game: {band: departure step per rollout, NaN if the band never departs}}"""
    metrics, _, _, chance = core.load(games)
    cols = [f"corr_{b}" for b in BANDS]
    out = {}
    for g in games:
        u = core.normalised(core.error_frame(metrics[g]), core.chance_curves(chance[g], cols))
        c = core.crossings_chance(u, cols, core.THETA)
        out[g] = {b: c[c.metric == f"corr_{b}"].sort_values("seq")["cross_step"].to_numpy(float) for b in BANDS}
    return out


def check_against_summary(steps) -> None:
    """The figure must show the numbers the report quotes."""
    rq1 = json.loads((core.RES / "summary_core.json").read_text())["rq1"]
    for g, by_band in steps.items():
        for b, x in by_band.items():
            ref = rq1[g]["band_departure_step"]["corr"][b]
            assert np.isfinite(x).sum() == ref["n_cross"], (g, b)
            assert np.isclose(np.nanmedian(x), ref["median"]), (g, b)


def main() -> None:
    games = core.GAMES_ORDER
    steps = departure_steps(games)
    check_against_summary(steps)

    core.setup_style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
                         "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "legend.fontsize": 9, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#BBBBBB"})
    fig = plt.figure(figsize=(10, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.28, left=0.065, right=0.985, top=0.75, bottom=0.14)
    fig.text(0.065, 0.955, "In Pong and Boxing, fine detail fails before coarse layout", fontsize=13, weight="bold",
             va="center")

    t = np.arange(0, T_MAX + 1)
    handles = {}
    for i, g in enumerate(CURVES):
        ax = fig.add_subplot(gs[0, i])
        for b in BANDS:
            frac = [100 * np.mean(np.nan_to_num(steps[g][b], nan=np.inf) <= k) for k in t]
            handles[b], = ax.step(t, frac, where="post", color=core.COLORS[b], lw=2, ls=STYLE[b])
        ax.set(xlim=(0, T_MAX), ylim=(0, 103), title=g, xlabel="step (1/15 s of play)", yticks=[0, 25, 50, 75, 100])
        if i == 0:
            ax.set_ylabel("rollouts departed (%)")
        else:
            ax.tick_params(labelleft=False)

    ax = fig.add_subplot(gs[0, 2])
    order = ["Pong", "Boxing", "Breakout", "Freeway"]
    n = len(next(iter(steps["Pong"].values())))
    for i, g in enumerate(order):
        y0 = len(order) - 1 - i
        for j, b in enumerate(["high", "mid", "low"]):
            x = steps[g][b]
            k = int(np.isfinite(x).sum())
            y = y0 + 0.24 * (1 - j)
            med = np.nanmedian(x)
            # a median over a handful of rollouts is drawn hollow and annotated
            ax.plot(med, y, MARK[b], ms=7, mfc=core.COLORS[b] if k > n / 2 else "white", mec=core.COLORS[b], mew=1.4,
                    zorder=3, clip_on=False)
            if k <= n / 2:
                ax.annotate(f"{k} of {n}", (med, y), xytext=(8, 0), textcoords="offset points", va="center",
                            fontsize=7.5, color=MUTED)
        hi, lo = steps[g]["high"], steps[g]["low"]
        ties = int(np.sum(hi == lo))  # NaN (never departs) is not a tie
        if ties > n / 2:
            ax.annotate(f"{ties} of {n} rollouts lose\nall bands at once", (70, y0), xytext=(14, 4), textcoords="offset points",
                        va="center", fontsize=7.5, color=MUTED)
    ax.set_xscale("log")
    ax.set(xlim=(6, 1000), ylim=(-0.5, len(order) - 0.5), yticks=range(len(order)), yticklabels=order[::-1],
           title="All four games", xlabel="median departure step (log scale)", xticks=[10, 30, 100, 300],
           xticklabels=["10", "30", "100", "300"])
    ax.minorticks_off()
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)

    markers = [plt.Line2D([], [], color=core.COLORS[b], ls=STYLE[b], lw=2, marker=MARK[b], ms=6.5) for b in BANDS[::-1]]
    fig.legend(markers, [BAND_TEXT[b] for b in BANDS[::-1]], loc="center left", bbox_to_anchor=(0.055, 0.875), ncol=3,
               handlelength=2.6, columnspacing=2.2)
    core.savefig(fig, "fig_readme_band_order")
    plt.close(fig)


if __name__ == "__main__":
    main()
