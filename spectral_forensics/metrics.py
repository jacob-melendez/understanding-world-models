"""Per-step paired metrics (owner: S1). See docs/CONTRACT.md §2.2 and §3.3."""
from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_COLUMNS: list[str] = [
    "game", "seq", "t", "mse", "ssim", "drift",
    "share_low_gen", "share_mid_gen", "share_high_gen",
    "share_low_real", "share_mid_real", "share_high_real",
    "corr_low", "corr_mid", "corr_high", "flicker_gen", "flicker_real",
]


def paired_metrics(real: np.ndarray, gen: np.ndarray, game: str, seq: int) -> pd.DataFrame:
    raise NotImplementedError


def mean_spectra(rollouts: list[tuple[np.ndarray, np.ndarray]], ctx: int = 4) -> dict[str, np.ndarray]:
    raise NotImplementedError
