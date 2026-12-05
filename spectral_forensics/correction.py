"""RQ3 spectral correction filter (owner: S4). See docs/CONTRACT.md §3.5."""
from __future__ import annotations

import numpy as np


def radial_gain(P_ref: np.ndarray, P_gen: np.ndarray, gmin: float = 0.5, gmax: float = 2.0) -> np.ndarray:
    raise NotImplementedError


def apply_radial_gain(frames: np.ndarray, gain: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def make_spectral_hook(P_ref: np.ndarray, gmin: float = 0.5, gmax: float = 2.0):
    raise NotImplementedError
