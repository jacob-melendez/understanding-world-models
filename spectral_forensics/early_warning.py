"""Early-warning analysis (owner: S1). See docs/CONTRACT.md §3.4."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASELINE_STEPS: tuple[int, int] = (5, 25)
K_DEFAULT: float = 3.0
PERSIST: int = 5
METRIC_DIRECTION: dict[str, int] = {
    "mse": +1, "drift": +1, "ssim": -1,
    "corr_low": -1, "corr_mid": -1, "corr_high": -1,
    "share_high_gen": -1, "flicker_gen": +1,
}


def auto_break(ssim: np.ndarray, thresh: float = 0.5, persist: int = 10, start: int = 4) -> float:
    raise NotImplementedError


def baseline_stats(df: pd.DataFrame, metric: str, steps: tuple[int, int] = BASELINE_STEPS) -> tuple[float, float]:
    raise NotImplementedError


def crossing_step(x: np.ndarray, mu: float, sigma: float, direction: int, k: float = K_DEFAULT,
                  persist: int = PERSIST, start: int = 4) -> float:
    raise NotImplementedError


def lead_times(metrics: pd.DataFrame, labels: pd.DataFrame, metric_names: list[str] | None = None,
               k: float = K_DEFAULT) -> pd.DataFrame:
    raise NotImplementedError
