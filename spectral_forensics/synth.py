"""Test images with known spectra (owner: S1). See docs/CONTRACT.md §3.2."""
from __future__ import annotations

import numpy as np


def sinusoid(n: int, kx: int, ky: int, phase: float = 0.0) -> np.ndarray:
    raise NotImplementedError


def power_law_noise(n: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    raise NotImplementedError


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    raise NotImplementedError


def circular_shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    raise NotImplementedError
