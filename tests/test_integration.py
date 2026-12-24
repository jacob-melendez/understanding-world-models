"""Cross-checks against reference implementations.

Independent, deliberately naive (loop-based, written straight from docs/data_format.md) reference implementations,
compared against the vectorised toolkit. Also runs metrics → early warning on synthetic rollouts end to end.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

spectra = pytest.importorskip("spectral_forensics.spectra")
try:
    spectra.to_luma(np.zeros((2, 2, 3)))
except NotImplementedError:  # toolkit not merged yet
    pytest.skip("toolkit not implemented yet", allow_module_level=True)

from spectral_forensics import early_warning as ew  # noqa: E402
from spectral_forensics import metrics as mt  # noqa: E402

N = 64
RNG = np.random.default_rng(123)


# ------------------------------------------------------------------ naive references
def ref_luma(f):
    f = f.astype(np.float64)
    if f.max() > 1.0:
        f = f / 255.0
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def ref_hann(n):
    return np.array([0.5 - 0.5 * math.cos(2 * math.pi * i / n) for i in range(n)])


def ref_ps2d(img, window=True):
    x = img - img.mean()
    w = np.outer(ref_hann(N), ref_hann(N)) if window else np.ones((N, N))
    X = np.fft.fft2(x * w)
    return np.fft.fftshift(np.abs(X) ** 2 / np.sum(w ** 2))


def ref_radial(ps):
    c = N // 2  # fftshift puts DC at index N//2 for even N
    sums = np.zeros(33)
    cnts = np.zeros(33)
    for i in range(N):
        for j in range(N):
            r = int(round(math.hypot(i - c, j - c)))
            if r <= 32:
                sums[r] += ps[i, j]
                cnts[r] += 1
    return sums / np.maximum(cnts, 1)


def ref_band_corr(a, b, lo, hi):
    c = N // 2
    mask = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            r = int(round(math.hypot(i - c, j - c)))
            mask[i, j] = lo <= r < hi
    mask = np.fft.ifftshift(mask)
    fa = np.real(np.fft.ifft2(np.fft.fft2(a) * mask))
    fb = np.real(np.fft.ifft2(np.fft.fft2(b) * mask))
    return np.corrcoef(fa.ravel(), fb.ravel())[0, 1]


def frame():
    return RNG.integers(0, 256, (N, N, 3), dtype=np.uint8)


# ------------------------------------------------------------------ tests
def test_luma_and_hann():
    f = frame()
    np.testing.assert_allclose(spectra.to_luma(f), ref_luma(f), atol=1e-12)
    np.testing.assert_allclose(spectra.hann2d(N, N), np.outer(ref_hann(N), ref_hann(N)), atol=1e-12)


@pytest.mark.parametrize("window", [True, False])
def test_ps2d_and_radial_match_reference(window):
    img = ref_luma(frame())
    np.testing.assert_allclose(spectra.power_spectrum_2d(img, window=window), ref_ps2d(img, window), rtol=1e-9,
                               atol=1e-14)
    P = spectra.radial_profile(spectra.power_spectrum_2d(img, window=window))
    assert P.shape == (33,)
    np.testing.assert_allclose(P[1:], ref_radial(ref_ps2d(img, window))[1:], rtol=1e-9)


def test_radial_power_batch_and_bands():
    fr = np.stack([frame() for _ in range(5)])
    P = spectra.radial_power(fr)
    assert P.shape == (5, 33)
    ref = np.stack([ref_radial(ref_ps2d(ref_luma(f))) for f in fr])
    np.testing.assert_allclose(P[:, 1:], ref[:, 1:], rtol=1e-9)
    sh = spectra.band_energy(P)
    tot = ref[:, 1:33].sum(1)
    for b, (lo, hi) in spectra.BANDS.items():
        np.testing.assert_allclose(sh[b], ref[:, lo:hi].sum(1) / tot, rtol=1e-9)
    d = spectra.spectral_drift(P[0], P[1])
    np.testing.assert_allclose(d, np.mean(np.abs(np.log(ref[0, 1:33] + 1e-10) - np.log(ref[1, 1:33] + 1e-10))),
                               rtol=1e-9)


def test_band_corr_matches_reference():
    a, b = ref_luma(frame()), ref_luma(frame())
    b = 0.5 * a + 0.5 * b
    for band, (lo, hi) in spectra.BANDS.items():
        np.testing.assert_allclose(spectra.band_limited_corr(a, b, band), ref_band_corr(a, b, lo, hi), rtol=1e-6)


def test_band_definitions():
    assert spectra.BANDS == {"low": (1, 6), "mid": (6, 16), "high": (16, 33)}


def test_metrics_end_to_end_on_degrading_rollout():
    from scipy.ndimage import gaussian_filter

    T = 120
    base = RNG.random((N, N, 3))
    real, gen = [], []
    for t in range(T):
        r = np.roll(base, t % 7, axis=1)
        g = r if t < 60 else gaussian_filter(r, (min(3, 0.05 * (t - 59)),) * 2 + (0,))
        real.append(r)
        gen.append(g)
    to8 = lambda v: (np.clip(np.stack(v), 0, 1) * 255).round().astype(np.uint8)
    real, gen = to8(real), to8(gen)
    df = mt.paired_metrics(real, gen, "Synth", 0)
    assert list(df.columns) == mt.METRIC_COLUMNS
    assert len(df) == T
    assert df.loc[df.t < 60, "drift"].max() < 1e-6
    assert df.loc[df.t > 90, "drift"].min() > 0.1
    assert df.loc[df.t > 90, "corr_high"].mean() < df.loc[df.t > 90, "corr_low"].mean()
    assert df.loc[df.t > 90, "share_high_gen"].mean() < df.loc[df.t > 90, "share_high_real"].mean()
    assert df.loc[df.t < 31, "flicker_gen"].isna().all()
    # early warning: drift should cross close to t = 60 (blur onset)
    mu, sd = ew.baseline_stats(df, "drift")
    c = ew.crossing_step(df.drift.values, mu, sd, +1)
    assert 59 <= c <= 70
