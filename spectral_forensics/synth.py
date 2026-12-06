"""Test images with known spectra (owner: S1). See docs/CONTRACT.md §3.2."""
from __future__ import annotations

import numpy as np


def sinusoid(n: int, kx: int, ky: int, phase: float = 0.0) -> np.ndarray:
    """[n, n] float in [0, 1]: 0.5 + 0.5 cos(2π (kx x + ky y)/n + phase). Integer (kx, ky) lie exactly on DFT bins;
    non-integer values give an off-bin tone (useful for leakage demos)."""
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    return 0.5 + 0.5 * np.cos(2 * np.pi * (kx * x + ky * y) / n + phase)


def power_law_noise(n: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """[n, n] float in [0, 1], a periodic Gaussian random field with expected PSD P(r) ∝ r^-alpha (r ≥ 1).

    Real white Gaussian noise is filtered in the DFT domain by amplitude r^(-alpha/2) (DC set to 0) and the result
    is min–max rescaled to [0, 1]. The rescaling is affine, so it only changes the overall power scale (and DC),
    not the shape of P(r).
    """
    white = rng.standard_normal((n, n))
    k = np.fft.fftfreq(n, d=1.0 / n)
    rr = np.hypot(k[:, None], k[None, :])
    amp = np.zeros_like(rr)
    nz = rr > 0
    amp[nz] = rr[nz] ** (-alpha / 2.0)
    img = np.fft.ifft2(np.fft.fft2(white) * amp).real
    img -= img.min()
    mx = img.max()
    return img / mx if mx > 0 else img


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Periodic Gaussian blur of img [..., H, W] with std sigma pixels, done exactly in the DFT domain:
    multiply by H(f) = exp(-2 π² σ² (fx² + fy²)) (f in cycles/pixel), so |H|² = exp(-(2πσ r/N)²) for a square
    N×N image (convolution theorem)."""
    x = np.asarray(img, dtype=np.float64)
    h, w = x.shape[-2:]
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    H = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fy[:, None] ** 2 + fx[None, :] ** 2))
    return np.fft.ifft2(np.fft.fft2(x, axes=(-2, -1)) * H, axes=(-2, -1)).real


def circular_shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Circularly shift the last two axes by (dy, dx) pixels (np.roll)."""
    return np.roll(np.asarray(img), shift=(int(dy), int(dx)), axis=(-2, -1))
