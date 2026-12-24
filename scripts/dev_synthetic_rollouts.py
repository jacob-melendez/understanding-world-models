#!/usr/bin/env python
"""DEV ONLY: write fake paired rollouts in the docs/data_format.md layout, to test the analysis pipeline before DIAMOND
data exists. "real" = moving bars/ball on a dark background; "gen" = the same scene degrading after a random onset
(growing blur, then position drift and noise). Output: data/rollouts_synth/{game}/seq_XX.npz (gitignored)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]


def scene(t: int, rng_off: float, drift: float = 0.0) -> np.ndarray:
    img = np.zeros((64, 64, 3), np.float32)
    img[4:8, :] = (0.8, 0.3, 0.3)                                  # top wall
    for row, col in ((12, (0.9, 0.6, 0.2)), (16, (0.3, 0.8, 0.3)), (20, (0.3, 0.4, 0.9))):
        img[row:row + 3, 2:62] = col                               # brick rows
        img[row:row + 3, ::8] = 0                                  # brick gaps (high frequency)
    px = int(28 + 20 * np.sin(0.05 * t + rng_off) + drift) % 56
    img[58:60, px:px + 8] = (0.9, 0.9, 0.9)                        # paddle
    bx = int(32 + 28 * np.sin(0.11 * t + 2 * rng_off) + 2 * drift) % 62
    by = int(36 + 18 * np.cos(0.13 * t + rng_off)) % 62
    img[by:by + 2, bx:bx + 2] = 1.0                                # ball
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=["Breakout", "Pong"])
    ap.add_argument("--n-seq", type=int, default=6)
    ap.add_argument("--T", type=int, default=300)
    a = ap.parse_args()
    for gi, game in enumerate(a.games):
        out = ROOT / "data" / "rollouts_synth" / game
        out.mkdir(parents=True, exist_ok=True)
        for i in range(a.n_seq):
            rng = np.random.default_rng(1000 + i + 100 * gi)
            off = rng.uniform(0, 6.28)
            onset = int(rng.integers(40, 160))
            real, gen = [], []
            for t in range(a.T):
                r = scene(t, off)
                tau = max(0, t - onset)
                g = scene(t, off, drift=0.05 * tau ** 1.3)
                if tau:
                    g = gaussian_filter(g, sigma=(min(2.5, 0.02 * tau), min(2.5, 0.02 * tau), 0))
                    g = g + rng.normal(0, min(0.15, 0.001 * tau), g.shape)
                real.append(r)
                gen.append(g if t >= 4 else r)
            to8 = lambda v: (np.clip(np.stack(v), 0, 1) * 255).round().astype(np.uint8)
            np.savez_compressed(out / f"seq_{i:02d}.npz", real=to8(real), gen=to8(gen),
                                actions=rng.integers(0, 4, a.T), game=np.array(game),
                                seed=np.array(1000 + i), ctx=np.array(4))
        print("wrote", out)


if __name__ == "__main__":
    main()
