"""Spectral toolkit (owner: S1). Signatures are binding; see docs/CONTRACT.md §3.1."""
from __future__ import annotations

import numpy as np

BANDS: dict[str, tuple[int, int]] = {"low": (1, 6), "mid": (6, 16), "high": (16, 33)}
RMAX: int = 32
EPS: float = 1e-10


def to_luma(frames: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def hann2d(h: int, w: int) -> np.ndarray:
    raise NotImplementedError


def power_spectrum_2d(img: np.ndarray, window: bool = True) -> np.ndarray:
    raise NotImplementedError


def radial_bin_index(h: int, w: int) -> np.ndarray:
    raise NotImplementedError


def radial_profile(ps2d: np.ndarray, rmax: int = RMAX) -> np.ndarray:
    raise NotImplementedError


def radial_power(frames: np.ndarray, window: bool = True) -> np.ndarray:
    raise NotImplementedError


def band_energy(P: np.ndarray) -> dict[str, np.ndarray]:
    raise NotImplementedError


def spectral_drift(P_gen: np.ndarray, P_real: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def band_limited_corr(a: np.ndarray, b: np.ndarray, band: str) -> np.ndarray:
    raise NotImplementedError


def temporal_flicker(video_luma: np.ndarray, win: int = 32) -> np.ndarray:
    raise NotImplementedError


def mean_log_spectrum_2d(frames: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def find_periodic_peaks(diff_log2d: np.ndarray, z: float = 4.0) -> list[tuple[int, int, float]]:
    raise NotImplementedError
