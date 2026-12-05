"""Rotation-rate estimation from a pair of wheel frames (owner: S3).

Method: resample each frame onto a polar grid over an annulus that avoids the hub and the rim, average over
radius to get an angular profile p(phi), keep only the angular harmonics that are multiples of N (the only ones
an N-fold symmetric wheel has), and circularly cross-correlate the two profiles with an FFT that is zero-padded
(upsampled) for sub-bin precision. The lag is converted to spoke periods and wrapped to [-0.5, 0.5).

Sign convention matches ``wheel.py``: a positive result means frame_b is frame_a rotated counter-clockwise
on screen (the direction of increasing render angle), i.e. a positive normalised rate nu.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from .wheel import R_HUB, R_RIM_IN

N_PHI = 360
UPSAMPLE = 32


def angular_profile(frame: np.ndarray, r_lo: float = R_HUB + 0.12, r_hi: float = R_RIM_IN - 0.08,
                    n_phi: int = N_PHI, n_r: int = 12) -> np.ndarray:
    """Mean over radius (annulus r_lo..r_hi, fractions of the half-size) of the bilinearly resampled frame,
    as a function of phi = 2*pi*j/n_phi (same angle convention as the renderer). Returns [n_phi]."""
    frame = np.asarray(frame, dtype=np.float64)
    size = frame.shape[-1]
    c = (size - 1) / 2.0
    rr = np.linspace(r_lo, r_hi, n_r) * size / 2.0
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    rows = c - rr[:, None] * np.sin(phi)[None, :]
    cols = c + rr[:, None] * np.cos(phi)[None, :]
    vals = map_coordinates(frame, [rows.ravel(), cols.ravel()], order=1, mode="nearest")
    return vals.reshape(n_r, n_phi).mean(axis=0)


def _harmonic_mask(n_phi: int, n_spokes: int) -> np.ndarray:
    k = np.fft.fftfreq(n_phi, d=1.0 / n_phi).round().astype(int)
    return (k % n_spokes == 0) & (k != 0)


_REF_FUND: dict[int, float] = {}


def _ref_fund(n_spokes: int) -> float:
    """N-th harmonic amplitude of a static, impulse-sampled wheel (the contrast reference)."""
    if n_spokes not in _REF_FUND:
        from .wheel import render_wheel
        p = angular_profile(render_wheel(n_spokes, 0.0))
        _REF_FUND[n_spokes] = float(2 * np.abs(np.fft.rfft(p)[n_spokes]) / p.size)
    return _REF_FUND[n_spokes]


def estimate_rotation(frame_a: np.ndarray, frame_b: np.ndarray, n_spokes: int,
                      upsample: int = UPSAMPLE, min_rel_contrast: float = 0.02) -> float:
    """Rotation from frame_a to frame_b in spoke periods, wrapped to [-0.5, 0.5).

    Returns NaN if either frame has (almost) no spokes: if its N-th angular-harmonic amplitude is below
    ``min_rel_contrast`` times that of a static impulse-sampled wheel. Without this guard the estimate locks
    onto the pixel grid's 4-fold structure (e.g. a fully blurred wheel at nu = 1).
    """
    pa, pb = angular_profile(frame_a), angular_profile(frame_b)
    n = pa.size
    A, B = np.fft.fft(pa), np.fft.fft(pb)
    thr = min_rel_contrast * _ref_fund(n_spokes) * n / 2
    if abs(A[n_spokes]) < thr or abs(B[n_spokes]) < thr:
        return float("nan")
    mask = _harmonic_mask(n, n_spokes)
    # p_b(phi) = p_a(phi - d)  <=>  B_k = A_k exp(-i k d);  c(d) = sum conj(A_k) B_k exp(+i k d) peaks at d.
    X = np.where(mask, np.conj(A) * B, 0.0)
    m = n * upsample
    Xp = np.zeros(m, complex)
    k = np.fft.fftfreq(n, d=1.0 / n).round().astype(int)
    Xp[k % m] = X                     # zero-padding in frequency = band-limited interpolation in lag
    c = np.fft.ifft(Xp).real
    d = 2 * np.pi * int(np.argmax(c)) / m   # lag in radians
    s = d * n_spokes / (2 * np.pi)          # spoke periods
    return float(s - np.floor(s + 0.5))


def spoke_contrast(frame: np.ndarray, n_spokes: int) -> dict[str, float]:
    """Spoke energy of a frame. ``fund``: amplitude of the N-th angular harmonic of the angular profile
    (peak-to-mean amplitude of that sinusoid); ``std``: standard deviation of the angular profile."""
    p = angular_profile(frame)
    P = np.fft.rfft(p)
    return {"fund": float(2 * np.abs(P[n_spokes]) / p.size), "std": float(np.std(p))}
