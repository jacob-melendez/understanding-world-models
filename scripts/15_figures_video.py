#!/usr/bin/env python
"""The two video figures, from the small files that scripts/14_video_metrics.py writes.

  python scripts/15_figures_video.py                      results/video → figures/
  python scripts/15_figures_video.py --root /tmp/blur     synthetic clips: stamped, and written to /tmp/blur/figures

fig_video_band_order  when each band departs: DIAMOND, then Cosmos next to its controls
fig_video_power       high-frequency power over time: real video, Cosmos and Mochi, each relative to its codec control
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("readme08", ROOT / "scripts" / "08_readme_figure.py")
r08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r08)
core = r08.core

FPS = 24
ROWS = [("cosmos_continue", "Cosmos continuation"), ("seed:cosmos_continue", "Control: two seeds"),
        ("speed", "Control: real clip\nplayed 25% faster"), ("codec", "Control: codec only")]
KINDS = {"real": ("Real video", "#000000", "-"), "cosmos_continue": ("Cosmos, continuing a clip", "#D55E00", "-"),
         "cosmos_text": ("Cosmos, from text", "#0072B2", (0, (4, 1.5))), "mochi_text": ("Mochi, from text", "#009E73", (0, (1, 1.2)))}


def style() -> None:
    core.setup_style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
                         "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "legend.fontsize": 9, "savefig.pad_inches": 0.08, "text.color": r08.INK, "axes.labelcolor": r08.INK,
                         "xtick.color": r08.MUTED, "ytick.color": r08.MUTED, "axes.edgecolor": "#BBBBBB"})


def stamp(fig, synthetic: bool) -> None:
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC", fontsize=64, color="#BB0000", alpha=0.18, ha="center", va="center", rotation=18, zorder=10)


def dots(ax, y0: float, steps: dict[str, np.ndarray], never_at: float | None, unit: str) -> None:
    """One row: the median departure of each band; hollow if at most half of the sample departs."""
    for j, b in enumerate(["high", "mid", "low"]):
        x, y = steps[b], y0 + 0.24 * (1 - j)
        n, k = len(x), int(np.isfinite(x).sum())
        if k == 0 and never_at is None:
            continue
        med = np.nanmedian(x) if k else never_at
        ax.plot(med, y, r08.MARK[b], ms=7, mfc=core.COLORS[b] if k > n / 2 else "white", mec=core.COLORS[b], mew=1.4,
                zorder=3, clip_on=False)
        if k <= n / 2:
            ax.annotate(f"{k} of {n} {unit}", (med, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.5,
                        color=r08.MUTED)


def scene_steps(dep: pd.DataFrame, comparison: str) -> dict[str, np.ndarray]:
    """Per scene and band: mean departure over pairs in seconds after the last real frame; NaN if most pairs never depart."""
    d = dep[(dep.set == "cosmos_continue") & (dep.comparison == comparison) & (dep.scale == "small")]
    out = {}
    for b in r08.BANDS:
        g = d[d.band == b].groupby("scene")["step"]
        out[b] = ((g.mean() - 5) / FPS).where(g.apply(lambda s: s.notna().mean() > 0.5)).to_numpy(float)
    return out


def band_order(dep: pd.DataFrame, summary: dict, out: Path) -> None:
    res = summary["sets"]["cosmos_continue"]
    n_frames = int(dep[(dep.set == "cosmos_continue") & (dep.comparison == "cosmos_continue")].n_frames.max())
    end = (n_frames - 5) / FPS
    fig = plt.figure(figsize=(10, 4.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.42, left=0.085, right=0.985, top=0.75, bottom=0.14)
    d = res["diagnosis"]
    title = ("Most Cosmos continuations stay with the real clip" if not d["departs"] else
             "Cosmos continuations move differently but keep their detail" if d["verdict"] == "displacement" else
             "Fine detail departs first in Cosmos continuations" if d["high_first"] else
             "In Cosmos continuations, fine detail does not depart first")
    fig.text(0.085, 0.955, title, fontsize=13, weight="bold", va="center")

    ax = fig.add_subplot(gs[0, 0])
    games = ["Pong", "Boxing", "Breakout", "Freeway"]
    steps = r08.departure_steps(core.GAMES_ORDER)
    for i, g in enumerate(games):
        dots(ax, 3 - i, steps[g], None, "")
    ax.set_xscale("log")
    ax.set(xlim=(6, 1000), ylim=(-0.5, 3.5), yticks=range(4), yticklabels=games[::-1], title="DIAMOND (Atari)",
           xlabel="median departure step (log scale)", xticks=[10, 30, 100, 300], xticklabels=["10", "30", "100", "300"])
    ax2 = fig.add_subplot(gs[0, 1])
    rows = [(k, t) for k, t in ROWS if (dep.comparison == k).any()]
    for i, (k, _) in enumerate(rows):
        dots(ax2, len(rows) - 1 - i, scene_steps(dep, k), end, "scenes")
    ax2.axvline(end, color="#BBBBBB", lw=0.8, zorder=0)
    ax2.set(xlim=(-0.03 * end, 1.22 * end), ylim=(-0.5, len(rows) - 0.5), yticks=range(len(rows)),
            yticklabels=[t for _, t in rows][::-1], title="Cosmos 3 Nano and controls (vertical line: clip ends)",
            xlabel="median departure, seconds after the last real frame")
    for a in (ax, ax2):
        a.minorticks_off()
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0, labelcolor=r08.INK)
    marks = [plt.Line2D([], [], color=core.COLORS[b], ls="", marker=r08.MARK[b], ms=7) for b in r08.BANDS[::-1]]
    fig.legend(marks, [r08.BAND_TEXT[b] for b in r08.BANDS[::-1]], loc="center left", bbox_to_anchor=(0.075, 0.875), ncol=3,
               columnspacing=2.2)
    stamp(fig, summary["synthetic"])
    core.savefig(fig, "fig_video_band_order", out)
    plt.close(fig)


def power(curves: pd.DataFrame, summary: dict, out: Path) -> None:
    kinds = [k for k in KINDS if (curves.kind == k).any()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.75, bottom=0.14, wspace=0.08)
    losing = [KINDS[k][0].split(",")[0] for k in kinds if summary["sets"].get(k, {}).get("loses_detail")]
    tested = [k for k in kinds if k in summary["sets"]]
    title = (f"{' and '.join(dict.fromkeys(losing))} {'lose' if len(set(losing)) > 1 else 'loses'} fine detail over time" if losing
             else "No loss of fine detail over time" if tested else "High-frequency power over time")
    fig.text(0.075, 0.955, title, fontsize=13, weight="bold", va="center")
    for ax, b, name in zip(axes, ("high", "fine"), ("High band (16–32 cycles per crop)", "Fine band (33–224 cycles per crop)")):
        ax.axhline(0, color="#999999", lw=0.8, zorder=1)
        for k in kinds:
            d = curves[(curves.kind == k) & (curves.band == b)].sort_values("seconds")
            _, col, ls = KINDS[k]
            ax.fill_between(d.seconds, d.q25, d.q75, color=col, alpha=0.10, lw=0)
            ax.plot(d.seconds, d["median"], color=col, ls=ls, lw=2, zorder=3)
        ax.set(title=name, xlabel="seconds")
    seen = curves[curves.kind.isin([k for k in kinds if k != "real"])]
    axes[0].set(xlim=(0, seen.seconds.max() if len(seen) else None),
                ylabel="power relative to the codec control\n(log2; 0 = codec control)")
    fig.legend([plt.Line2D([], [], color=KINDS[k][1], ls=KINDS[k][2], lw=2) for k in kinds], [KINDS[k][0] for k in kinds],
               loc="center left", bbox_to_anchor=(0.065, 0.875), ncol=4, handlelength=2.6, columnspacing=2.2)
    stamp(fig, summary["synthetic"])
    core.savefig(fig, "fig_video_power", out)
    plt.close(fig)


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="folder of synthetic clips; leave out for the real results")
    a = ap.parse_args(argv)
    res = a.root / "results" if a.root else ROOT / "results" / "video"
    summary = json.loads((res / "summary.json").read_text())
    if summary["synthetic"] and a.root is None:
        ap.error("results/video holds synthetic results")
    out = a.root / "figures" if a.root else ROOT / "figures"
    style()
    made = []
    if "cosmos_continue" in summary["sets"] and "diagnosis" in summary["sets"]["cosmos_continue"]:
        band_order(pd.read_csv(res / "departures.csv"), summary, out)
        made.append("fig_video_band_order")
    if (res / "curves.csv").exists():
        power(pd.read_csv(res / "curves.csv"), summary, out)
        made.append("fig_video_power")
    print(f"wrote {', '.join(made) or 'nothing'} to {out}")
    return made


if __name__ == "__main__":
    main()
