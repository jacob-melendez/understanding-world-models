"""Paired per-step metrics and mean spectra from data/rollouts (contract §2.2).

Writes results/metrics_{game}.csv (metrics.paired_metrics) and results/mean_spectra_{game}.npz (metrics.mean_spectra).
Needs only numpy/scipy/pandas/scikit-image (no torch).

    python scripts/02_compute_metrics.py --games Breakout Pong Boxing
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_forensics.metrics import METRIC_COLUMNS, mean_spectra, paired_metrics  # noqa: E402

GAMES = ["Breakout", "Pong", "Boxing"]


def load_game(rollouts: Path, game: str):
    files = sorted((rollouts / game).glob("seq_*.npz"))
    for f in files:
        z = np.load(f)
        assert str(z["game"]) == game, f
        real, gen = z["real"], z["gen"]
        ctx = int(z["ctx"])
        assert real.shape == gen.shape and real.dtype == gen.dtype == np.uint8, f
        assert (gen[:ctx] == real[:ctx]).all(), f"{f}: gen[:ctx] != real[:ctx]"
        yield int(f.stem.split("_")[1]), real, gen, ctx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=GAMES)
    ap.add_argument("--rollouts", type=Path, default=ROOT / "data" / "rollouts")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for game in args.games:
        dfs, pairs, ctxs = [], [], set()
        for seq, real, gen, ctx in load_game(args.rollouts, game):
            dfs.append(paired_metrics(real, gen, game, seq))
            pairs.append((real, gen))
            ctxs.add(ctx)
        if not dfs:
            print(f"[{game}] no rollouts found, skipping", flush=True)
            continue
        assert len(ctxs) == 1
        Ts = {len(r) for r, _ in pairs}
        assert len(Ts) == 1, f"{game}: mixed sequence lengths {Ts}"
        df = pd.concat(dfs, ignore_index=True)[METRIC_COLUMNS]
        df.to_csv(args.out / f"metrics_{game}.csv", index=False, float_format="%.6g")
        ms = mean_spectra(pairs, ctx=ctxs.pop())
        np.savez_compressed(args.out / f"mean_spectra_{game}.npz", **ms)
        late = df[df.t >= 4]
        print(f"[{game}] {len(dfs)} seqs x T={Ts.pop()}: mean mse(t>=4)={late.mse.mean():.4g} "
              f"ssim={late.ssim.mean():.3f} drift={late.drift.median():.3f}", flush=True)


if __name__ == "__main__":
    main()
