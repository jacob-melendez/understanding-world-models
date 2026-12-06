"""RQ3 spectral correction filter (owner: S4). See docs/CONTRACT.md §3.5.

The correction is a *zero-phase* linear filter applied in the 2-D DFT domain:

    Y[k] = G(|k|) · X[k],      G(r) = clip( sqrt(P_ref(r) / P_gen(r)), gmin, gmax ),  G(0) = 1

By the convolution theorem this equals circular convolution of the frame with g = IDFT{G}. Because G is real,
non-negative and depends only on the radius r(k) = round(|k|) (so G[k] = G[-k]), g is real and even: the filter has
zero phase and, by the shift theorem, does not move any content. Leaving G(0) = 1 keeps each frame's mean brightness.
Since the gain is set to the amplitude ratio sqrt(P_ref/P_gen), the output power spectrum is approximately P_ref.
"""
from __future__ import annotations

import numpy as np

from .spectra import EPS, RMAX


def _radial_index_unshifted(h: int, w: int, rmax: int = RMAX) -> np.ndarray:
    """int [h, w]: r = round(hypot(ky, kx)) for the *unshifted* fft2 layout, clipped to rmax (corners use rmax)."""
    ky = np.fft.fftfreq(h) * h
    kx = np.fft.fftfreq(w) * w
    r = np.rint(np.hypot(ky[:, None], kx[None, :])).astype(np.int64)
    return np.minimum(r, rmax)


def _radial_power_local(frames: np.ndarray) -> np.ndarray:
    """Contract-equivalent copy of spectra.radial_power (luma → mean removal → periodic Hann → |fft2|²/Σw² →
    radial mean, corners r > 32 dropped). Used only as a fallback while the S1 toolkit is unavailable."""
    from scipy.signal.windows import hann

    x = np.asarray(frames)
    if x.dtype == np.uint8:
        x = x.astype(np.float64) / 255.0
    x = x.astype(np.float64)
    y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    h, w = y.shape[-2:]
    win = np.outer(hann(h, sym=False), hann(w, sym=False))
    y = (y - y.mean(axis=(-2, -1), keepdims=True)) * win
    ps = np.abs(np.fft.fft2(y)) ** 2 / np.sum(win**2)
    ky = np.fft.fftfreq(h) * h
    kx = np.fft.fftfreq(w) * w
    r = np.rint(np.hypot(ky[:, None], kx[None, :])).astype(np.int64).ravel()
    keep = r <= RMAX
    counts = np.bincount(r[keep], minlength=RMAX + 1).astype(np.float64)
    flat = ps.reshape(ps.shape[:-2] + (-1,))[..., keep]
    onehot = np.zeros((keep.sum(), RMAX + 1))
    onehot[np.arange(keep.sum()), r[keep]] = 1.0
    return (flat @ onehot) / counts


def _radial_power(frames: np.ndarray) -> np.ndarray:
    from .spectra import radial_power

    return radial_power(frames)


def radial_gain(P_ref: np.ndarray, P_gen: np.ndarray, gmin: float = 0.5, gmax: float = 2.0) -> np.ndarray:
    """sqrt((P_ref+EPS)/(P_gen+EPS)) clipped to [gmin, gmax]; gain[0] = 1 (DC untouched). [33].

    Broadcasts over leading dims (P_gen [..., 33] → gain [..., 33])."""
    P_ref = np.asarray(P_ref, dtype=np.float64)
    P_gen = np.asarray(P_gen, dtype=np.float64)
    g = np.sqrt((P_ref + EPS) / (P_gen + EPS))
    g = np.clip(g, gmin, gmax)
    g = np.array(g, dtype=np.float64, copy=True)
    g[..., 0] = 1.0
    return g


def apply_radial_gain(frames: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """frames float [..., H, W, 3] in [0, 1]. Zero-phase filter: multiply each channel's unwindowed fft2 by
    gain[r(k)] (r > 32 uses gain[32]), ifft2, real part, clip to [0, 1].

    `gain` is [33] (one gain for all frames) or [..., 33] with leading dims equal to frames.shape[:-3] (one gain per
    frame). Output has the same shape as `frames` and dtype float64 (float32 if the input is float32)."""
    x = np.asarray(frames)
    out_dtype = np.float32 if x.dtype == np.float32 else np.float64
    x = x.astype(np.float64)
    if x.ndim < 3 or x.shape[-1] != 3:
        raise ValueError(f"frames must be [..., H, W, 3], got {x.shape}")
    gain = np.asarray(gain, dtype=np.float64)
    if gain.shape[-1] != RMAX + 1:
        raise ValueError(f"gain must have length {RMAX + 1} in its last axis, got {gain.shape}")
    h, w = x.shape[-3], x.shape[-2]
    ridx = _radial_index_unshifted(h, w)
    G = gain[..., ridx]  # [..., H, W]
    if gain.ndim > 1:
        if gain.shape[:-1] != x.shape[:-3]:
            raise ValueError(f"per-frame gain leading dims {gain.shape[:-1]} != frame dims {x.shape[:-3]}")
    X = np.fft.fft2(x, axes=(-3, -2))
    Y = X * G[..., None]
    y = np.real(np.fft.ifft2(Y, axes=(-3, -2)))
    return np.clip(y, 0.0, 1.0).astype(out_dtype)


def make_spectral_hook(P_ref: np.ndarray, gmin: float = 0.5, gmax: float = 2.0):
    """Returns hook(frames float32 [B, 64, 64, 3] in [0,1]) -> same, which computes each frame's own radial_power,
    radial_gain against P_ref, and applies it. Compatible with diamond_io.rollout_world_model(post_step_hook=...).

    The hook records the gains it applied in `hook.gains` (list of [B, 33] arrays, one per call), so a caller can
    report the mean gain that was actually applied."""
    P_ref = np.asarray(P_ref, dtype=np.float64)
    if P_ref.shape != (RMAX + 1,):
        raise ValueError(f"P_ref must be [{RMAX + 1}], got {P_ref.shape}")

    def hook(frames):
        is_torch = hasattr(frames, "detach")
        if is_torch:  # tolerate a torch tensor (lazy: no torch import needed here)
            import torch

            dev, dt = frames.device, frames.dtype
            arr = frames.detach().cpu().float().numpy()
        else:
            arr = np.asarray(frames)
        if not np.issubdtype(arr.dtype, np.floating):
            raise TypeError(f"hook expects float frames in [0, 1], got dtype {arr.dtype}")
        if arr.size and (arr.min() < -1e-3 or arr.max() > 1 + 1e-3):
            raise ValueError(f"hook expects frames in [0, 1], got range [{arr.min():.3f}, {arr.max():.3f}]")
        P_gen = _radial_power(arr)  # [B, 33]
        g = radial_gain(P_ref, P_gen, gmin, gmax)
        hook.gains.append(g.copy())
        out = apply_radial_gain(arr.astype(np.float64), g).astype(np.float32)
        if is_torch:
            return torch.from_numpy(out).to(device=dev, dtype=dt)
        return out

    hook.gains = []
    hook.P_ref = P_ref
    return hook
