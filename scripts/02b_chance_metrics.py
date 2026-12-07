"""Chance-level calibration of every metric (owner: S2): real-vs-real pairs of *different* episodes.

For each game and pair (i, j) with j = (i+1) mod n and j = (i+7) mod n (the same pairs as the SSIM chance threshold in
03_label_breaks.py; 40 pairs for n = 20), computes metrics.paired_metrics(real_i, real_j) with real_i in the "real" slot and
real_j in the "gen" slot, for every t. Writes results/chance_metrics_{game}.csv with METRIC_COLUMNS (seq = pair index),
plus seq_a, seq_b, obj_err and obj_missing:
* obj_err: max centroid distance (px) over the key objects present in both frames (tracking.py); NaN if none is.
* obj_missing: number of key objects present in real_i but absent in real_j (the "missing in gen" case of object_break).
Only real frames are used.

    .venv/bin/python scripts/02b_chance_metrics.py
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_forensics.metrics import METRIC_COLUMNS, paired_metrics  # noqa: E402
from spectral_forensics.tracking import track  # noqa: E402

GAMES = ["Breakout", "Pong", "Boxing", "Freeway"]
OFFSETS = (1, 7)


def pair_obj_err(ta: dict, tb: dict) -> tuple[np.ndarray, np.ndarray]:
    """ta, tb: track() outputs {obj: [T, 3] (present, x, y)}. Returns (obj_err [T], obj_missing [T])."""
    errs, miss = [], []
    for name in ta:
        a, b = ta[name], tb[name]
        pa, pb = a[:, 0] > 0, b[:, 0] > 0
        errs.append(np.where(pa & pb, np.hypot(a[:, 1] - b[:, 1], a[:, 2] - b[:, 2]), np.nan))
        miss.append(pa & ~pb)
    errs = np.array(errs)
    with np.errstate(all="ignore"):
        allnan = np.isnan(errs).all(axis=0)
        e = np.where(allnan, np.nan, np.nanmax(np.where(np.isnan(errs), -np.inf, errs), axis=0))
    return e, np.array(miss).sum(axis=0)


def _one(args):
    game, k, i, j, ri, rj, ti, tj = args
    df = paired_metrics(ri, rj, game, k)
    df.insert(3, "seq_a", i)
    df.insert(4, "seq_b", j)
    df["obj_err"], df["obj_missing"] = pair_obj_err(ti, tj)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=GAMES)
    ap.add_argument("--rollouts", type=Path, default=ROOT / "data" / "rollouts")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    for game in args.games:
        files = sorted((args.rollouts / game).glob("seq_*.npz"))
        seqs = [int(f.stem.split("_")[1]) for f in files]
        reals = {q: np.load(f)["real"] for q, f in zip(seqs, files)}
        with Pool(args.workers) as pool:
            tr = dict(zip(seqs, pool.starmap(track, [(reals[q], game) for q in seqs])))
        n = len(seqs)
        jobs, k = [], 0
        for off in OFFSETS:
            for ii in range(n):
                i, j = seqs[ii], seqs[(ii + off) % n]
                if i == j:
                    continue
                jobs.append((game, k, i, j, reals[i], reals[j], tr[i], tr[j]))
                k += 1
        with Pool(args.workers) as pool:
            parts = pool.map(_one, jobs)
        df = pd.concat(parts, ignore_index=True)
        cols = METRIC_COLUMNS[:3] + ["seq_a", "seq_b"] + METRIC_COLUMNS[3:] + ["obj_err", "obj_missing"]
        df[cols].to_csv(args.out / f"chance_metrics_{game}.csv", index=False, float_format="%.6g")
        late = df[df.t >= 4]
        print(f"[{game}] {k} pairs: median ssim {late.ssim.median():.3f} mse {late.mse.median():.4g} "
              f"drift {late.drift.median():.3f} obj_err {late.obj_err.median():.2f}", flush=True)


if __name__ == "__main__":
    main()
