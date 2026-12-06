"""Per-step paired metrics (owner: S1). See docs/CONTRACT.md §2.2 and §3.3."""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from .spectra import (
    BANDS,
    EPS,
    band_energy,
    band_limited_corr_all,
    power_spectrum_2d,
    radial_profile,
    spectral_drift,
    temporal_flicker,
    to_luma,
)

METRIC_COLUMNS: list[str] = [
    "game", "seq", "t", "mse", "ssim", "drift",
    "share_low_gen", "share_mid_gen", "share_high_gen",
    "share_low_real", "share_mid_real", "share_high_real",
    "corr_low", "corr_mid", "corr_high", "flicker_gen", "flicker_real",
]


def _check_pair(real: np.ndarray, gen: np.ndarray) -> None:
    if real.shape != gen.shape:
        raise ValueError(f"real {real.shape} and gen {gen.shape} differ in shape")
    if real.ndim != 4 or real.shape[-1] != 3:
        raise ValueError(f"expected [T, H, W, 3], got {real.shape}")


def paired_metrics(real: np.ndarray, gen: np.ndarray, game: str, seq: int) -> pd.DataFrame:
    """real, gen uint8 [T, 64, 64, 3] → DataFrame with METRIC_COLUMNS, T rows.

    All FFT work is vectorised over t; only SSIM (skimage) loops over frames.
    """
    real = np.asarray(real)
    gen = np.asarray(gen)
    _check_pair(real, gen)
    T = real.shape[0]

    def unit(x):
        return x.astype(np.float64) / 255.0 if np.issubdtype(x.dtype, np.integer) else x.astype(np.float64)

    mse = np.mean((unit(gen) - unit(real)) ** 2, axis=(1, 2, 3))
    Yr = to_luma(real)
    Yg = to_luma(gen)
    ssim = np.array([structural_similarity(Yg[t], Yr[t], data_range=1.0) for t in range(T)], dtype=np.float64)

    Pr = radial_profile(power_spectrum_2d(Yr))
    Pg = radial_profile(power_spectrum_2d(Yg))
    drift = spectral_drift(Pg, Pr)
    sh_g = band_energy(Pg)
    sh_r = band_energy(Pr)
    corr = band_limited_corr_all(Yg, Yr)

    df = pd.DataFrame({
        "game": [str(game)] * T,
        "seq": np.full(T, int(seq), dtype=np.int64),
        "t": np.arange(T, dtype=np.int64),
        "mse": mse,
        "ssim": ssim,
        "drift": drift,
        **{f"share_{b}_gen": sh_g[b] for b in BANDS},
        **{f"share_{b}_real": sh_r[b] for b in BANDS},
        **{f"corr_{b}": corr[b] for b in BANDS},
        "flicker_gen": temporal_flicker(Yg),
        "flicker_real": temporal_flicker(Yr),
    })
    return df[METRIC_COLUMNS]


def mean_spectra(rollouts: list[tuple[np.ndarray, np.ndarray]], ctx: int = 4) -> dict[str, np.ndarray]:
    """list of (real, gen) → dict with keys real_log2d, gen_log2d, P_real_t, P_gen_t (§2.2).

    * ``real_log2d`` / ``gen_log2d`` [H, W]: mean of log(power_spectrum_2d + EPS) over all frames t ≥ ctx of all
      sequences (accumulated as a running sum; one sequence at a time is in memory as float).
    * ``P_real_t`` / ``P_gen_t`` [T, 33]: radial profiles averaged over sequences at each t. If sequences differ in
      length, T is the longest and each t averages over the sequences that reach it.
    """
    if len(rollouts) == 0:
        raise ValueError("need at least one rollout")
    if ctx < 0:
        raise ValueError(f"ctx must be >= 0, got {ctx}")
    T_max = max(np.asarray(r).shape[0] for r, _ in rollouts)
    H, W = np.asarray(rollouts[0][0]).shape[1:3]
    log_acc = {"real": np.zeros((H, W)), "gen": np.zeros((H, W))}
    n_log = 0
    P_acc = {"real": np.zeros((T_max, 33)), "gen": np.zeros((T_max, 33))}
    counts = np.zeros(T_max)
    for real, gen in rollouts:
        real = np.asarray(real)
        gen = np.asarray(gen)
        _check_pair(real, gen)
        T = real.shape[0]
        counts[:T] += 1
        n_log += max(T - ctx, 0)
        for key, frames in (("real", real), ("gen", gen)):
            for i in range(0, T, 250):  # chunk to bound memory
                ps = power_spectrum_2d(to_luma(frames[i:i + 250]))
                P_acc[key][i:i + ps.shape[0]] += radial_profile(ps)
                lo = max(ctx - i, 0)
                if lo < ps.shape[0]:
                    log_acc[key] += np.log(ps[lo:] + EPS).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {
            "real_log2d": log_acc["real"] / n_log if n_log else np.full((H, W), np.nan),
            "gen_log2d": log_acc["gen"] / n_log if n_log else np.full((H, W), np.nan),
            "P_real_t": P_acc["real"] / counts[:, None],
            "P_gen_t": P_acc["gen"] / counts[:, None],
        }
    return out
