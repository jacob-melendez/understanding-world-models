"""Spectral toolkit.

Conventions
-----------
* Images are float luminance in [0, 1] with shape ``[..., H, W]``; every function broadcasts over leading
  batch axes, and all FFTs act on the last two axes.
* Frequencies are in DFT index units (cycles per image). For an even N (64) the DFT bins after ``fftshift``
  run over ``k = -N/2 .. N/2-1``, so DC sits at index ``N//2`` (32, 32) and the Nyquist row/column at
  index 0 (k = -32). The radial bin is ``r = round(hypot(ky, kx))`` and Nyquist is ``r = 32``; bins with
  ``r > 32`` (the corners) are dropped by :func:`radial_profile`.
* Index 0 of a radial profile is DC. It is kept in the array but never enters a metric (band shares, drift,
  band-limited correlation all start at r = 1). In addition every image has its own mean removed before the
  DFT, so DC is ~0 anyway.

PSD normalisation (Parseval)
----------------------------
``power_spectrum_2d`` returns ``S[k] = |DFT{(x - mean(x)) * w}[k]|^2 / sum(w^2)``. By Parseval's theorem
``sum_k |X[k]|^2 = H W sum_n |x[n]|^2``, so

* with ``window=False`` (w = 1): ``sum_k S[k] = sum_n (x[n] - mean)^2 = H W var(x)`` (population variance,
  ddof = 0), i.e. ``mean_k S[k] = var(x)``;
* with the Hann window: ``sum_k S[k] = H W sum_n w^2 (x - mean)^2 / sum_n w^2``, i.e. the mean of S is the
  ``w^2``-weighted variance. For a stationary process the expected S is therefore independent of the window
  choice (the window only smooths the spectrum by convolving with ``|W|^2``), so windowed and unwindowed
  spectra are on the same scale.

Other frame sizes
-----------------
The defaults (``BANDS``, ``RMAX``) are for 64×64 frames. Frequencies are cycles per image, so a band means the same thing
on a 448×448 crop and on its 7×7 block average. ``VIDEO_BANDS`` adds a ``fine`` band that only the larger crop has; pass
it as ``bands=`` and use ``rmax=224`` for the radial profile.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.ndimage import label, maximum_filter
from scipy.signal.windows import hann

BANDS: dict[str, tuple[int, int]] = {"low": (1, 6), "mid": (6, 16), "high": (16, 33)}
VIDEO_BANDS: dict[str, tuple[int, int]] = {**BANDS, "fine": (33, 225)}  # for 448×448 crops
RMAX: int = 32
EPS: float = 1e-10

_LUMA = np.array([0.299, 0.587, 0.114])


# ----------------------------------------------------------------------------------------------------------
# basic transforms
# ----------------------------------------------------------------------------------------------------------
def to_luma(frames: np.ndarray) -> np.ndarray:
    """[..., H, W, 3] uint8 (0..255) or float (0..1) → float64 [..., H, W] in [0, 1].

    Y = 0.299 R + 0.587 G + 0.114 B. Integer input is divided by 255; float input is assumed to be in [0, 1].
    """
    frames = np.asarray(frames)
    if frames.shape[-1] != 3:
        raise ValueError(f"expected trailing RGB axis of size 3, got shape {frames.shape}")
    if np.issubdtype(frames.dtype, np.integer):
        x = frames.astype(np.float64) / 255.0
    else:
        x = frames.astype(np.float64, copy=False)
    return x @ _LUMA


@lru_cache(maxsize=16)
def _hann2d_cached(h: int, w: int) -> np.ndarray:
    win = np.outer(hann(h, sym=False), hann(w, sym=False))
    win.setflags(write=False)
    return win


def hann2d(h: int, w: int) -> np.ndarray:
    """Separable periodic Hann window (scipy.signal.windows.hann(N, sym=False)), float64 [h, w]."""
    return _hann2d_cached(int(h), int(w)).copy()


def power_spectrum_2d(img: np.ndarray, window: bool = True) -> np.ndarray:
    """img float [..., H, W]. Subtract each image's mean, multiply by hann2d (if window),
    |fft2|² / sum(w²) (w = ones if window=False), fftshift. Returns [..., H, W].

    Normalisation: with window=False, ``sum(S) = H*W*var(img)`` (ddof=0) exactly (Parseval); with the window,
    ``sum(S) = H*W * sum(w² (x-m)²)/sum(w²)``. See the module docstring.
    """
    x = np.asarray(img, dtype=np.float64)
    h, w = x.shape[-2:]
    x = x - x.mean(axis=(-2, -1), keepdims=True)
    if window:
        win = _hann2d_cached(h, w)
        x = x * win
        norm = float(np.sum(win * win))
    else:
        norm = float(h * w)
    X = np.fft.fft2(x, axes=(-2, -1))
    S = (X.real ** 2 + X.imag ** 2) / norm
    return np.fft.fftshift(S, axes=(-2, -1))


@lru_cache(maxsize=16)
def _radial_bin_cached(h: int, w: int) -> np.ndarray:
    ky = np.fft.fftshift(np.fft.fftfreq(h, d=1.0 / h))  # -h/2 .. h/2-1 for even h, exact integers
    kx = np.fft.fftshift(np.fft.fftfreq(w, d=1.0 / w))
    r = np.rint(np.hypot(ky[:, None], kx[None, :])).astype(np.int64)
    # sqrt(integer) is never exactly half-integer, so rint has no ties.
    r.setflags(write=False)
    return r


def radial_bin_index(h: int, w: int) -> np.ndarray:
    """int [h, w] radial bin r = round(hypot(ky, kx)) for the fftshifted layout."""
    return _radial_bin_cached(int(h), int(w)).copy()


_DENSE_MAX_PIXELS = 128 * 128  # above this the averaging matrix is stored sparse (dense: 360 MB at 448×448)


@lru_cache(maxsize=8)
def _radial_matrix_sparse(h: int, w: int, rmax: int) -> sparse.csr_matrix:
    """[rmax+1, h*w] averaging matrix, the transpose of :func:`_radial_matrix`."""
    r = _radial_bin_cached(h, w).ravel()
    idx = np.nonzero(r <= rmax)[0]
    counts = np.bincount(r[idx], minlength=rmax + 1)
    if np.any(counts == 0):
        raise ValueError(f"rmax={rmax} has empty radial bins for a {h}x{w} grid; pass rmax <= min(h, w) // 2")
    return sparse.csr_matrix((1.0 / counts[r[idx]], (r[idx], idx)), shape=(rmax + 1, h * w))


@lru_cache(maxsize=16)
def _radial_matrix(h: int, w: int, rmax: int) -> np.ndarray:
    """[h*w, rmax+1] averaging matrix: column r has 1/count(r) at pixels of bin r, 0 elsewhere."""
    r = _radial_bin_cached(h, w).ravel()
    M = np.zeros((h * w, rmax + 1))
    keep = r <= rmax
    M[np.nonzero(keep)[0], r[keep]] = 1.0
    counts = M.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError(f"rmax={rmax} has empty radial bins for a {h}x{w} grid; pass rmax <= min(h, w) // 2")
    M /= counts
    M.setflags(write=False)
    return M


def radial_profile(ps2d: np.ndarray, rmax: int = RMAX) -> np.ndarray:
    """Mean of ps2d over each radial bin; returns [..., rmax+1] indexed by r.

    ``ps2d`` must be in the fftshifted layout (as returned by power_spectrum_2d). Pixels with r > rmax are dropped.
    """
    ps = np.asarray(ps2d, dtype=np.float64)
    h, w = ps.shape[-2:]
    if h * w > _DENSE_MAX_PIXELS:
        out = _radial_matrix_sparse(h, w, int(rmax)) @ ps.reshape(-1, h * w).T
        return out.T.reshape(ps.shape[:-2] + (int(rmax) + 1,))
    M = _radial_matrix(h, w, int(rmax))
    flat = ps.reshape(ps.shape[:-2] + (h * w,))
    return flat @ M


def radial_power(frames: np.ndarray, window: bool = True) -> np.ndarray:
    """Convenience: to_luma → power_spectrum_2d → radial_profile. frames [..., H, W, 3] → [..., 33]."""
    return radial_profile(power_spectrum_2d(to_luma(frames), window=window))


# ----------------------------------------------------------------------------------------------------------
# metrics on radial profiles
# ----------------------------------------------------------------------------------------------------------
def _check_bands(P: np.ndarray, bands: dict[str, tuple[int, int]]) -> int:
    """Highest radius any band uses; raises if the profile does not reach it."""
    top = max(hi for _, hi in bands.values()) - 1
    if P.shape[-1] < top + 1:
        raise ValueError(f"bands reach r = {top} but the profile stops at r = {P.shape[-1] - 1}; "
                         "pass a larger rmax to radial_profile")
    return top


def band_energy(P: np.ndarray, bands: dict[str, tuple[int, int]] = BANDS) -> dict[str, np.ndarray]:
    """Share of sum P(r) per band, over r = 1 up to the top of the highest band (32 by default). For contiguous bands
    starting at 1 the shares sum to 1. Each value has shape P.shape[:-1].

    DC (index 0) is excluded. If the total is ~0 (≤ 1e-20, i.e. a constant image up to FFT round-off, which leaves
    ~1e-60) every share is NaN.
    """
    P = np.asarray(P, dtype=np.float64)
    top = _check_bands(P, bands)
    total = P[..., 1:top + 1].sum(axis=-1)
    ok = total > 1e-20
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = np.where(ok, 1.0 / np.where(ok, total, 1.0), np.nan)
    return {name: P[..., lo:hi].sum(axis=-1) * inv for name, (lo, hi) in bands.items()}


def band_power(P: np.ndarray, bands: dict[str, tuple[int, int]] = BANDS) -> dict[str, np.ndarray]:
    """Mean of P(r) over each band's radii: absolute power, not a share. Unlike a share, one band's value does not
    move when another band gains or loses power. Each value has shape P.shape[:-1]."""
    P = np.asarray(P, dtype=np.float64)
    _check_bands(P, bands)
    return {name: P[..., lo:hi].mean(axis=-1) for name, (lo, hi) in bands.items()}


def spectral_drift(P_gen: np.ndarray, P_real: np.ndarray, rmax: int = RMAX) -> np.ndarray:
    """mean over r=1..rmax of |log(P_gen+EPS) - log(P_real+EPS)|. Shape P.shape[:-1]."""
    Pg = np.asarray(P_gen, dtype=np.float64)
    Pr = np.asarray(P_real, dtype=np.float64)
    if rmax > RMAX and min(Pg.shape[-1], Pr.shape[-1]) < rmax + 1:
        raise ValueError(f"profiles must reach r = {rmax}, got lengths {Pg.shape[-1]} and {Pr.shape[-1]}")
    Pg, Pr = Pg[..., 1:rmax + 1], Pr[..., 1:rmax + 1]
    return np.mean(np.abs(np.log(Pg + EPS) - np.log(Pr + EPS)), axis=-1)


# ----------------------------------------------------------------------------------------------------------
# band-limited correlation
# ----------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=32)
def _band_mask_unshifted(h: int, w: int, lo: int, hi: int) -> np.ndarray:
    r = np.fft.ifftshift(_radial_bin_cached(h, w))  # natural (unshifted) fft2 layout
    m = (r >= lo) & (r < hi)
    m.setflags(write=False)
    return m


def _pearson_lastdims(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation over the last two axes; NaN where either input is (numerically) constant."""
    x = x - x.mean(axis=(-2, -1), keepdims=True)
    y = y - y.mean(axis=(-2, -1), keepdims=True)
    sxx = np.sum(x * x, axis=(-2, -1))
    syy = np.sum(y * y, axis=(-2, -1))
    sxy = np.sum(x * y, axis=(-2, -1))
    n = x.shape[-2] * x.shape[-1]
    # "~constant": RMS deviation below 1e-9 (images live in [0, 1]); ddof cancels in Pearson's r.
    tol = n * 1e-18
    ok = (sxx > tol) & (syy > tol)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = sxy / np.sqrt(np.where(ok, sxx * syy, 1.0))
    rho = np.where(ok, np.clip(rho, -1.0, 1.0), np.nan)
    return rho


def _band_corr_from_fft(A: np.ndarray, B: np.ndarray, limits: tuple[int, int]) -> np.ndarray:
    h, w = A.shape[-2:]
    lo, hi = limits
    m = _band_mask_unshifted(h, w, lo, hi)
    a_bp = np.fft.ifft2(A * m, axes=(-2, -1)).real
    b_bp = np.fft.ifft2(B * m, axes=(-2, -1)).real
    return _pearson_lastdims(a_bp, b_bp)


def band_limited_corr(a: np.ndarray, b: np.ndarray, band: str,
                      bands: dict[str, tuple[int, int]] = BANDS) -> np.ndarray:
    """a, b float luma [..., H, W]. Ideal annular mask (r in bands[band]) on the unwindowed fft2 of each,
    ifft2 (real part), Pearson r over pixels. Returns [...]; NaN if either band-passed image is ~constant.

    The mask is symmetric under k → -k (r depends only on |k|, and the Nyquist index maps onto itself), so the
    band-passed images are real up to rounding. DC is never in a band, so the band-passed images have zero mean.
    """
    if band not in bands:
        raise KeyError(f"unknown band {band!r}; expected one of {list(bands)}")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    A = np.fft.fft2(a, axes=(-2, -1))
    B = np.fft.fft2(b, axes=(-2, -1))
    return _band_corr_from_fft(A, B, bands[band])


def band_limited_corr_all(a: np.ndarray, b: np.ndarray,
                          bands: dict[str, tuple[int, int]] = BANDS) -> dict[str, np.ndarray]:
    """band_limited_corr for every band, sharing the forward FFTs."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    A = np.fft.fft2(a, axes=(-2, -1))
    B = np.fft.fft2(b, axes=(-2, -1))
    return {band: _band_corr_from_fft(A, B, limits) for band, limits in bands.items()}


# ----------------------------------------------------------------------------------------------------------
# temporal spectrum
# ----------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _flicker_quadratic_forms(win: int) -> tuple[np.ndarray, np.ndarray]:
    """Real symmetric matrices Q_hi, Q_all [win, win] such that, for one pixel's window x (length win),
    sum_{f>0.25} |X_f|^2 = x^T Q_hi x and sum_{f>0} |X_f|^2 = x^T Q_all x, where X = rfft(hann * (x - mean(x)))."""
    w = hann(win, sym=False)
    C = np.eye(win) - 1.0 / win  # mean removal
    F = np.fft.rfft(np.eye(win), axis=0)  # [nf, win]: rfft as a matrix
    A = F @ (w[:, None] * C)  # [nf, win]
    f = np.fft.rfftfreq(win)  # cycles / step
    hi = f > 0.25
    pos = f > 0
    Q_hi = (A[hi].conj().T @ A[hi]).real
    Q_all = (A[pos].conj().T @ A[pos]).real
    return Q_hi, Q_all


def temporal_flicker(video_luma: np.ndarray, win: int = 32) -> np.ndarray:
    """video_luma [T, H, W]. For each t ≥ win-1: take the causal window [t-win+1, t], remove the per-pixel temporal
    mean, apply a periodic Hann window in time, rfft along time; return
    sum(|X|² for f > 0.25 cycles/step) / sum(|X|² for f > 0) over all pixels. NaN for t < win-1. Shape [T].

    Implementation: the per-window power sums are quadratic forms in the window samples, so with the Gram matrix
    G = V V^T (V = video reshaped to [T, H*W]) they equal trace(Q · G[window, window]). This is exact and avoids
    materialising [T, H, W, win] windows. A static window (no temporal energy) gives NaN.
    """
    if int(win) < 2:
        raise ValueError(f"win must be >= 2, got {win}")
    v = np.asarray(video_luma, dtype=np.float64)
    T = v.shape[0]
    out = np.full(T, np.nan)
    if T < win:
        return out
    V = v.reshape(T, -1)
    # Remove the global per-pixel mean first (does not change the result, since each window removes its own
    # mean) to keep the Gram matrix well conditioned.
    V = V - V.mean(axis=0, keepdims=True)
    G = V @ V.T
    Q_hi, Q_all = _flicker_quadratic_forms(int(win))
    for t in range(win - 1, T):
        g = G[t - win + 1:t + 1, t - win + 1:t + 1]
        num = float(np.sum(Q_hi * g))
        den = float(np.sum(Q_all * g))
        scale = float(np.trace(g))
        if den > 1e-12 * max(scale, 1e-300) and den > 0:
            out[t] = min(max(num / den, 0.0), 1.0)
    return out


def temporal_spectrum(video_luma: np.ndarray, fps: float, win_seconds: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Mean temporal power spectrum of video_luma [T, H, W], in Hz. Returns (f, S), both [nf]; S sums over pixels.

    Welch's method: Hann windows of ``win_seconds`` (rounded to whole frames) with 50% overlap, each with its own
    per-pixel mean removed. A fixed duration, not a fixed number of frames, gives clips with different frame rates the same
    resolution in Hz. DC (f = 0) is returned but is ~0. Raises if the clip is shorter than one window.
    """
    v = np.asarray(video_luma, dtype=np.float64)
    win = int(round(win_seconds * fps))
    if win < 4:
        raise ValueError(f"window of {win} frames is too short; raise win_seconds")
    if v.shape[0] < win:
        raise ValueError(f"clip has {v.shape[0]} frames, one window needs {win}")
    V = v.reshape(v.shape[0], -1)
    w = hann(win, sym=False)
    starts = range(0, v.shape[0] - win + 1, max(win // 2, 1))
    S = np.zeros(win // 2 + 1)
    for s in starts:
        x = V[s:s + win]
        X = np.fft.rfft((x - x.mean(axis=0)) * w[:, None], axis=0)
        S += np.sum(X.real ** 2 + X.imag ** 2, axis=1)
    return np.fft.rfftfreq(win, d=1.0 / fps), S / len(starts)


def temporal_band_share(video_luma: np.ndarray, fps: float, lo_hz: float = 4.0, hi_hz: float = 12.0,
                        win_seconds: float = 1.0) -> float:
    """Share of the temporal energy in (0, hi_hz) that lies in [lo_hz, hi_hz): the fast part of the motion.

    Only frequencies below ``hi_hz`` count, so clips with different frame rates are compared over the same range without
    resampling either. ``hi_hz`` may be at most half the frame rate; the Nyquist bin itself is left out, because it has no
    counterpart at a higher frame rate. NaN for a static clip.
    """
    if hi_hz > fps / 2 + 1e-9:
        raise ValueError(f"hi_hz = {hi_hz} is above the Nyquist frequency of a {fps} fps clip")
    f, S = temporal_spectrum(video_luma, fps, win_seconds)
    eps = 1e-9
    total = float(S[(f > eps) & (f < hi_hz - eps)].sum())
    if total <= 1e-12:
        return float("nan")
    return float(S[(f >= lo_hz - eps) & (f < hi_hz - eps)].sum() / total)


# ----------------------------------------------------------------------------------------------------------
# 2D spectra and periodic-artefact detection
# ----------------------------------------------------------------------------------------------------------
def mean_log_spectrum_2d(frames: np.ndarray) -> np.ndarray:
    """frames [N, H, W, 3] → mean over N of log(power_spectrum_2d(to_luma(frames)) + EPS), [H, W].

    Processed in chunks so that N can be large.
    """
    frames = np.asarray(frames)
    n = frames.shape[0]
    if n == 0:
        raise ValueError("need at least one frame")
    acc = np.zeros(frames.shape[1:3])
    chunk = 512
    for i in range(0, n, chunk):
        acc += np.log(power_spectrum_2d(to_luma(frames[i:i + chunk])) + EPS).sum(axis=0)
    return acc / n


def find_periodic_peaks(diff_log2d: np.ndarray, z: float = 4.0, min_ring: int = 64) -> list[tuple[int, int, float]]:
    """Local maxima of a (gen − real) log-spectrum difference map that are more than z robust std (MAD) above
    the median of their radial ring. Returns (ky, kx, height) in centred (fftshifted) coordinates,
    where (0, 0) is DC.

    Details:
    * Ring statistics for a pixel with radial bin r use all pixels with |r_i - r| ≤ h, where h ≥ 1 is the smallest
      half-width giving at least ``min_ring`` pixels (extra keyword, default 64), so that tiny rings (r = 1, or the
      corner rings beyond Nyquist, where a checkerboard's window side lobes would otherwise dominate the ring)
      still have robust statistics. Robust std = 1.4826 · MAD, floored at 1e-6 · max(1, max|map|).
    * Non-finite input raises ValueError. A plateau of equal local maxima is reported once.
    * A local maximum is ≥ all 8 neighbours with periodic (wrap-around) boundaries, since the DFT grid is periodic.
    * DC is skipped. All rings are searched, including the corners r > 32 (e.g. a checkerboard sits at
      (-32, -32), r = 45).
    * ``height`` is the excess of the map value over its ring median, in the units of the map (natural-log power).
    * Results are sorted by height, largest first. Both members of a ± conjugate pair are returned.
    * False-alarm rate: on the difference of two 64-frame mean log-spectra of independent 1/f² noise, z = 4 gives
      about 0.5 spurious (conjugate-pair) detections per map, with heights well below real artefacts; treat
      isolated weak peaks with care and prefer peaks at the upsampling frequencies (N/2, N/4).
    """
    d = np.asarray(diff_log2d, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"expected a 2-D map, got shape {d.shape}")
    if not np.all(np.isfinite(d)):
        raise ValueError("diff_log2d contains NaN or inf")
    h, w = d.shape
    r = _radial_bin_cached(h, w)
    cy, cx = h // 2, w // 2
    rvals = np.unique(r)
    med = np.zeros(int(r.max()) + 1)
    sig = np.zeros_like(med)
    # Relative floor on the robust std, so that a (near-)constant map does not turn round-off into "peaks".
    sig_floor = 1e-6 * max(1.0, float(np.abs(d).max()))
    for rv in rvals:
        half = 1
        while np.count_nonzero(np.abs(r - rv) <= half) < min_ring and half < r.max():
            half += 1
        sel = d[np.abs(r - rv) <= half]
        m = np.median(sel)
        med[rv] = m
        sig[rv] = max(1.4826 * np.median(np.abs(sel - m)), sig_floor)
    zmap = (d - med[r]) / sig[r]
    is_max = d >= maximum_filter(d, size=3, mode="wrap")
    cand = is_max & (zmap > z)
    cand[cy, cx] = False
    # A plateau of equal maxima is one peak: keep its highest-z pixel per 8-connected component.
    lab, n = label(cand, structure=np.ones((3, 3), dtype=int))
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        j = int(np.argmax(zmap[ys, xs]))
        iy, ix = ys[j], xs[j]
        out.append((int(iy - cy), int(ix - cx), float(d[iy, ix] - med[r[iy, ix]])))
    out.sort(key=lambda p: -p[2])
    return out
