"""Pairing / alignment check for the DIAMOND pipeline (owner: S2).

Writes results/pairing_check.json and figures/figS0_alignment.png (real vs gen, first 50 steps of seq 0 per game).

    .venv/bin/python scripts/00_pairing_check.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_forensics import diamond_io  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=diamond_io.GAMES)
    ap.add_argument("--n-rep", type=int, default=3)
    ap.add_argument("--json", type=Path, default=ROOT / "results" / "pairing_check.json")
    ap.add_argument("--fig", type=Path, default=ROOT / "figures" / "figS0_alignment.png")
    args = ap.parse_args()

    results, strips = [], []
    for game in args.games:
        # seeds 1000, 1001: identical to the first 200 steps of seq_00 / seq_01 of the main dataset
        real, acts, seeds = diamond_io.collect_real(game, 2, T=200)
        res = diamond_io.pairing_check(game, real, acts, n_rep=args.n_rep)
        res["seeds"] = seeds
        print(json.dumps(res), flush=True)
        results.append(res)
        gen50 = diamond_io.rollout_world_model(game, real[0, :50], acts[0, :50], seed=1000)
        strips.append((game, real[0, :50], gen50))

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2))

    ts = list(range(0, 50, 5)) + [49]
    fig, axes = plt.subplots(2 * len(strips), len(ts), figsize=(len(ts) * 0.9, 2 * len(strips) * 0.95))
    for gi, (game, r, g) in enumerate(strips):
        for row, (lab, v) in enumerate((("real", r), ("gen", g))):
            for j, t in enumerate(ts):
                ax = axes[2 * gi + row, j]
                ax.imshow(v[t], interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if gi == 0 and row == 0:
                    ax.set_title(f"t={t}", fontsize=7)
                if j == 0:
                    ax.set_ylabel(f"{game}\n{lab}", fontsize=7)
                if t < 4:
                    for s in ax.spines.values():
                        s.set_edgecolor("tab:green"), s.set_linewidth(1.5)
    fig.suptitle("Paired rollouts: real emulator vs DIAMOND (open loop, same actions); green = context frames",
                 fontsize=8)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.965))
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=150)
    print("wrote", args.fig, args.json)


if __name__ == "__main__":
    main()
