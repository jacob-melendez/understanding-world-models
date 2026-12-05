"""Known-answer tests for spectral_forensics.spectra / synth (the proposal's 'validate on test images' step)."""
import numpy as np
import pytest

from spectral_forensics import spectra as S
from spectral_forensics import synth as Y

N = 64


def energy_per_bin(ps2d):
    """Sum (not mean) of ps2d per radial bin, r = 0..32."""
    r = S.radial_bin_index(*ps2d.shape[-2:])
    return np.array([ps2d[..., r == k].sum(axis=-1) for k in range(S.RMAX + 1)]).T


# ------------------------------------------------------------------ conventions
def test_to_luma_uint8_and_float():
    rng = np.random.default_rng(0)
    f = rng.integers(0, 256, (3, 8, 8, 3), dtype=np.uint8)
    y = S.to_luma(f)
    assert y.shape == (3, 8, 8) and y.dtype == np.float64
    exp = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]) / 255.0
    np.testing.assert_allclose(y, exp, atol=1e-12)
    np.testing.assert_allclose(S.to_luma(f / 255.0), exp, atol=1e-12)
    assert S.to_luma(np.full((2, 2, 3), 255, np.uint8)).max() == pytest.approx(1.0)


def test_hann2d_periodic():
    w = S.hann2d(64, 64)
    assert w.shape == (64, 64)
    assert w[0, 0] == 0 and w[32, 32] == pytest.approx(1.0)
    # periodic Hann: sum(w1^2) = 3N/8 exactly
    assert np.sum(w ** 2) == pytest.approx((3 * 64 / 8) ** 2)


def test_radial_bin_index_center_and_nyquist():
    r = S.radial_bin_index(64, 64)
    assert r[32, 32] == 0  # DC at (N/2, N/2) after fftshift for even N
    assert r[32, 33] == 1 and r[31, 32] == 1
    assert r[32, 0] == 32 and r[0, 32] == 32  # k = -32 (Nyquist) at index 0
    assert r[0, 0] == 45  # corner (-32, -32)
    np.testing.assert_array_equal(r, r.T)
    # matches fftshift of the unshifted construction
    k = np.fft.fftfreq(64, 1 / 64)
    r_un = np.rint(np.hypot(k[:, None], k[None, :])).astype(int)
    np.testing.assert_array_equal(r, np.fft.fftshift(r_un))


def test_radial_profile_is_bin_mean_and_drops_corners():
    rng = np.random.default_rng(1)
    ps = rng.random((2, 64, 64))
    P = S.radial_profile(ps)
    assert P.shape == (2, 33)
    r = S.radial_bin_index(64, 64)
    for k in [0, 1, 7, 32]:
        np.testing.assert_allclose(P[:, k], ps[:, r == k].mean(axis=-1))
    assert S.radial_profile(ps, rmax=10).shape == (2, 11)


def test_dc_is_removed():
    img = np.full((64, 64), 0.7)
    ps = S.power_spectrum_2d(img)
    assert np.all(ps < 1e-25)  # zero up to FFT round-off
    assert np.isnan(S.band_energy(S.radial_profile(ps))["high"])
    rng = np.random.default_rng(2)
    ps = S.power_spectrum_2d(rng.random((64, 64)) + 3.0, window=False)
    assert ps[32, 32] < 1e-20


# ------------------------------------------------------------------ Parseval / normalisation
def test_parseval_unwindowed():
    rng = np.random.default_rng(3)
    img = rng.random((5, 64, 64))
    ps = S.power_spectrum_2d(img, window=False)
    np.testing.assert_allclose(ps.sum(axis=(-2, -1)), 64 * 64 * img.var(axis=(-2, -1)), rtol=1e-12)


def test_parseval_windowed():
    rng = np.random.default_rng(4)
    img = rng.random((3, 64, 64))
    w = S.hann2d(64, 64)
    xm = img - img.mean(axis=(-2, -1), keepdims=True)
    exp = 64 * 64 * np.sum(w ** 2 * xm ** 2, axis=(-2, -1)) / np.sum(w ** 2)
    np.testing.assert_allclose(S.power_spectrum_2d(img).sum(axis=(-2, -1)), exp, rtol=1e-12)


def test_white_noise_flat_and_window_scale_consistent():
    rng = np.random.default_rng(5)
    img = rng.standard_normal((400, 64, 64)) * 0.1
    for win in (True, False):
        P = S.radial_profile(S.power_spectrum_2d(img, window=win)).mean(axis=0)
        # E[S] = sigma^2 = 0.01 in every bin, independent of the window
        np.testing.assert_allclose(P[2:], 0.01, rtol=0.05)


# ------------------------------------------------------------------ sinusoids and leakage
@pytest.mark.parametrize("kx,ky", [(5, 0), (0, 12), (5, 3), (10, 10), (20, 7), (31, 0)])
def test_sinusoid_peak(kx, ky):
    img = Y.sinusoid(N, kx, ky, phase=0.3)
    r0 = int(round(np.hypot(kx, ky)))
    E = energy_per_bin(S.power_spectrum_2d(img))
    tot = E[1:].sum()
    assert np.argmax(E[1:]) + 1 == r0
    # Periodic Hann on an on-bin tone touches only the 3x3 DFT neighbourhood of (±ky, ±kx) ("leakage only to
    # neighbouring bins"); on the diagonal, those neighbours can fall into radial bins r0 ± 2.
    ps = np.fft.ifftshift(S.power_spectrum_2d(img))  # natural layout, index = k mod N
    mask = np.zeros((N, N), bool)
    for sgn in (1, -1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                mask[(sgn * ky + dy) % N, (sgn * kx + dx) % N] = True
    assert ps[~mask].sum() / ps.sum() < 1e-12
    assert E[max(r0 - 2, 1):r0 + 3].sum() / tot > 1 - 1e-12
    # without a window an on-bin tone is a single pair of DFT bins (energy exactly at r0)
    E0 = energy_per_bin(S.power_spectrum_2d(img, window=False))
    assert E0[r0] / E0[1:].sum() > 1 - 1e-10
    # its total energy = variance of the tone = 0.25^2 * 2 / 2 ... = (0.5)^2 / 2 per pixel
    assert E0.sum() == pytest.approx(N * N * 0.125, rel=1e-10)


def test_offbin_sinusoid_leakage_window_helps():
    img = Y.sinusoid(N, 8.5, 0)
    E_rect = energy_per_bin(S.power_spectrum_2d(img, window=False))
    E_hann = energy_per_bin(S.power_spectrum_2d(img, window=True))
    far = lambda E: E[np.r_[1:6, 12:33]].sum() / E[1:].sum()  # energy > 3 bins away from 8.5
    assert far(E_rect) > 0.02
    assert far(E_hann) < 1e-3
    assert far(E_hann) < far(E_rect) / 50


# ------------------------------------------------------------------ power-law noise
@pytest.mark.parametrize("alpha", [1, 2, 3])
@pytest.mark.parametrize("window", [True, False])
def test_power_law_slope(alpha, window):
    rng = np.random.default_rng(10 + alpha)
    imgs = np.stack([Y.power_law_noise(N, alpha, rng) for _ in range(40)])
    assert imgs.min() >= 0 and imgs.max() <= 1
    P = S.radial_profile(S.power_spectrum_2d(imgs, window=window)).mean(axis=0)
    r = np.arange(2, 25)
    slope = np.polyfit(np.log(r), np.log(P[r]), 1)[0]
    assert slope == pytest.approx(-alpha, abs=0.2)


# ------------------------------------------------------------------ shift theorem
def test_shift_invariance_unwindowed():
    rng = np.random.default_rng(6)
    img = Y.power_law_noise(N, 2, rng)
    P0 = S.radial_profile(S.power_spectrum_2d(img, window=False))
    for dy, dx in [(1, 0), (5, -7), (31, 33)]:
        P1 = S.radial_profile(S.power_spectrum_2d(Y.circular_shift(img, dy, dx), window=False))
        np.testing.assert_allclose(P1[1:], P0[1:], rtol=1e-10)
        # even the full 2D spectrum is identical: a shift only changes the phase
        np.testing.assert_allclose(S.power_spectrum_2d(Y.circular_shift(img, dy, dx), window=False),
                                   S.power_spectrum_2d(img, window=False), rtol=1e-9, atol=1e-18)


def test_shift_invariance_windowed_is_approximate():
    rng = np.random.default_rng(7)
    img = Y.power_law_noise(N, 2, rng)
    P0 = S.radial_profile(S.power_spectrum_2d(img))
    P1 = S.radial_profile(S.power_spectrum_2d(Y.circular_shift(img, 16, 9)))
    rel = np.abs(P1[1:] - P0[1:]) / P0[1:]
    assert rel.max() > 1e-6  # not exact: the window weights different pixels
    assert np.median(rel) < 1.0  # but the same order of magnitude
    # averaged over many images, the windowed spectrum is shift-invariant in expectation
    imgs = np.stack([Y.power_law_noise(N, 2, rng) for _ in range(200)])
    Pa = S.radial_profile(S.power_spectrum_2d(imgs)).mean(0)
    Pb = S.radial_profile(S.power_spectrum_2d(Y.circular_shift(imgs, 16, 9))).mean(0)
    assert spectral_drift_ok(Pa, Pb)


def spectral_drift_ok(Pa, Pb):
    return S.spectral_drift(Pa, Pb) < 0.15


# ------------------------------------------------------------------ convolution theorem
@pytest.mark.parametrize("sigma", [0.7, 1.5])
def test_gaussian_blur_transfer(sigma):
    rng = np.random.default_rng(8)
    img = rng.standard_normal((300, N, N))
    ps0 = S.power_spectrum_2d(img, window=False)
    ps1 = S.power_spectrum_2d(Y.gaussian_blur(img, sigma), window=False)
    ky, kx = np.meshgrid(np.arange(-32, 32), np.arange(-32, 32), indexing="ij")
    H2 = np.exp(-(2 * np.pi * sigma * np.hypot(ky, kx) / N) ** 2)
    # exact per DFT bin (convolution theorem, periodic blur, no window)
    ok = (H2 > 1e-8) & ((ky != 0) | (kx != 0))  # DC is removed (0/0)
    np.testing.assert_allclose((ps1 / ps0)[:, ok], np.broadcast_to(H2[ok], ps1[:, ok].shape), rtol=1e-6)
    # radial profile on white noise ≈ ring mean of |H|^2 ≈ exp(-(2 pi sigma r / N)^2)
    P0 = S.radial_profile(ps0).mean(0)
    P1 = S.radial_profile(ps1).mean(0)
    r = np.arange(1, 33)
    ratio = P1[r] / P0[r]
    rr = S.radial_bin_index(N, N)
    ring = np.array([H2[rr == k].mean() for k in r])
    good = ring > 1e-6
    np.testing.assert_allclose(ratio[good], ring[good], rtol=0.02)
    point = np.exp(-(2 * np.pi * sigma * r / N) ** 2)
    good = point > 1e-3
    np.testing.assert_allclose(np.log(ratio[good]), np.log(point[good]), atol=0.35)
    # windowed estimate follows the same curve where leakage is negligible
    Pw0 = S.radial_profile(S.power_spectrum_2d(img)).mean(0)
    Pw1 = S.radial_profile(S.power_spectrum_2d(Y.gaussian_blur(img, sigma))).mean(0)
    good = point > 1e-2
    np.testing.assert_allclose(np.log(Pw1[r][good] / Pw0[r][good]), np.log(ring[good]), atol=0.1)


# ------------------------------------------------------------------ band metrics
def test_band_energy_sums_to_one_and_shapes():
    rng = np.random.default_rng(9)
    P = rng.random((4, 7, 33))
    sh = S.band_energy(P)
    assert set(sh) == {"low", "mid", "high"}
    assert sh["low"].shape == (4, 7)
    np.testing.assert_allclose(sh["low"] + sh["mid"] + sh["high"], 1.0, rtol=1e-12)
    # DC ignored
    P2 = P.copy()
    P2[..., 0] = 1e6
    np.testing.assert_allclose(S.band_energy(P2)["low"], sh["low"])
    # r = 32 belongs to high; r = 5 to low; r = 6 to mid; r = 15 mid; r = 16 high
    for rr, band in [(1, "low"), (5, "low"), (6, "mid"), (15, "mid"), (16, "high"), (32, "high")]:
        e = np.zeros(33)
        e[rr] = 1.0
        assert S.band_energy(e)[band] == 1.0
    assert np.isnan(S.band_energy(np.zeros(33))["low"])


def test_spectral_drift_properties():
    rng = np.random.default_rng(10)
    P = rng.random((3, 33)) + 0.1
    Q = rng.random((3, 33)) + 0.1
    np.testing.assert_array_equal(S.spectral_drift(P, P), 0.0)
    np.testing.assert_allclose(S.spectral_drift(P, Q), S.spectral_drift(Q, P))
    # scaling all bins by e gives drift 1 (≈, up to EPS); DC excluded
    np.testing.assert_allclose(S.spectral_drift(P * np.e, P), 1.0, rtol=1e-8)
    P2 = P.copy()
    P2[:, 0] *= 100
    np.testing.assert_allclose(S.spectral_drift(P2, P), 0.0)
    assert S.spectral_drift(P, Q).shape == (3,)


def test_band_limited_corr_self_and_shift():
    rng = np.random.default_rng(11)
    imgs = np.stack([Y.power_law_noise(N, 2, rng) for _ in range(20)])
    for b in S.BANDS:
        np.testing.assert_allclose(S.band_limited_corr(imgs, imgs, b), 1.0, atol=1e-12)
        np.testing.assert_allclose(S.band_limited_corr(imgs, 0.5 * imgs + 0.2, b), 1.0, atol=1e-12)
        np.testing.assert_allclose(S.band_limited_corr(imgs, 1 - imgs, b), -1.0, atol=1e-12)
    sh = Y.circular_shift(imgs, 1, 1)
    c = {b: np.mean(S.band_limited_corr(imgs, sh, b)) for b in S.BANDS}
    assert c["low"] > c["mid"] > c["high"]
    assert c["low"] > 0.8 and c["high"] < 0.3
    # analytic check: pure tone shifted by d has corr cos(2 pi k d / N)
    a = Y.sinusoid(N, 3, 0)
    np.testing.assert_allclose(S.band_limited_corr(a, Y.circular_shift(a, 0, 4), "low"), np.cos(2 * np.pi * 3 * 4 / N),
                               atol=1e-10)


def test_band_limited_corr_nan_and_band_isolation():
    a = np.full((N, N), 0.3)
    rng = np.random.default_rng(12)
    b = rng.random((N, N))
    assert np.isnan(S.band_limited_corr(a, b, "mid"))
    # a tone at r=10 has no low/high content → NaN there, finite in mid
    t = Y.sinusoid(N, 10, 0)
    assert np.isnan(S.band_limited_corr(t, b, "low"))
    assert np.isnan(S.band_limited_corr(t, b, "high"))
    assert np.isfinite(S.band_limited_corr(t, b, "mid"))
    # Nyquist (r = 32) tone is in the high band
    nyq = Y.sinusoid(N, 32, 0)
    assert S.band_limited_corr(nyq, nyq, "high") == pytest.approx(1.0)
    # corner energy (r > 32, e.g. checkerboard at (32,32), r = 45) is in no band
    cb = Y.sinusoid(N, 32, 32)
    assert np.isnan(S.band_limited_corr(cb, cb, "high"))
    with pytest.raises(KeyError):
        S.band_limited_corr(a, b, "ultra")


def test_band_limited_corr_all_matches():
    rng = np.random.default_rng(13)
    a = rng.random((3, N, N))
    b = a + 0.3 * rng.random((3, N, N))
    allc = S.band_limited_corr_all(a, b)
    for k in S.BANDS:
        np.testing.assert_allclose(allc[k], S.band_limited_corr(a, b, k))


# ------------------------------------------------------------------ temporal flicker
def _flicker_direct(v, win=32):
    from scipy.signal.windows import hann
    T = v.shape[0]
    out = np.full(T, np.nan)
    f = np.fft.rfftfreq(win)
    w = hann(win, sym=False)[:, None, None]
    for t in range(win - 1, T):
        x = v[t - win + 1:t + 1]
        x = (x - x.mean(0)) * w
        X2 = np.abs(np.fft.rfft(x, axis=0)) ** 2
        out[t] = X2[f > 0.25].sum() / X2[f > 0].sum()
    return out


def test_flicker_known_answers():
    T = 80
    t = np.arange(T)[:, None, None]
    base = np.zeros((T, 8, 8))
    fast = base + 0.5 + 0.5 * np.cos(np.pi * t)  # 0.5 cycles/step
    slow = base + 0.5 + 0.3 * np.sin(2 * np.pi * 0.05 * t)
    ff = S.temporal_flicker(fast)
    fs = S.temporal_flicker(slow)
    assert np.all(np.isnan(ff[:31])) and np.all(np.isfinite(ff[31:]))
    assert np.all(ff[31:] > 0.99)
    assert np.all(fs[31:] < 0.01)
    # static video → NaN
    assert np.all(np.isnan(S.temporal_flicker(base + 0.4)))
    # short video → all NaN
    assert np.all(np.isnan(S.temporal_flicker(fast[:20])))


def test_flicker_matches_direct_implementation():
    rng = np.random.default_rng(14)
    v = rng.random((70, 6, 5)).cumsum(0) * 0.05 + 0.1 * rng.random((70, 6, 5))
    np.testing.assert_allclose(S.temporal_flicker(v), _flicker_direct(v), rtol=1e-8, equal_nan=True)
    np.testing.assert_allclose(S.temporal_flicker(v, win=16), _flicker_direct(v, 16), rtol=1e-8, equal_nan=True)


# ------------------------------------------------------------------ 2D spectra and periodic peaks
def _frames_from_luma(y):
    return np.repeat(np.clip(y, 0, 1)[..., None], 3, axis=-1)


def test_mean_log_spectrum_2d():
    rng = np.random.default_rng(15)
    fr = (rng.random((10, N, N, 3)) * 255).astype(np.uint8)
    m = S.mean_log_spectrum_2d(fr)
    exp = np.log(S.power_spectrum_2d(S.to_luma(fr)) + S.EPS).mean(0)
    np.testing.assert_allclose(m, exp, rtol=1e-12)


def _noise_set(rng, n):
    return np.stack([Y.power_law_noise(N, 2, rng) for _ in range(n)])


def test_find_periodic_peaks_clean_noise_has_none():
    rng = np.random.default_rng(16)
    real = _noise_set(rng, 64)
    gen = _noise_set(rng, 64)
    diff = S.mean_log_spectrum_2d(_frames_from_luma(gen)) - S.mean_log_spectrum_2d(_frames_from_luma(real))
    assert S.find_periodic_peaks(diff) == []


@pytest.mark.parametrize("period,expected", [
    ("checker", {(-32, -32)}),
    ("p2x", {(0, -32)}),
    ("p4x", {(0, 16), (0, -16)}),
    ("p4xy", {(16, 16), (-16, -16), (16, -16), (-16, 16)}),
])
def test_find_periodic_peaks_detects_upsampling_artefacts(period, expected):
    rng = np.random.default_rng(17)
    real = _noise_set(rng, 64)
    gen = _noise_set(rng, 64)
    yy, xx = np.mgrid[0:N, 0:N]
    if period == "checker":
        pat = (-1.0) ** (xx + yy)
    elif period == "p2x":
        pat = (-1.0) ** xx
    elif period == "p4x":
        pat = np.cos(np.pi * xx / 2)
    else:
        pat = np.cos(np.pi * xx / 2) * np.cos(np.pi * yy / 2)
    gen = gen + 0.03 * pat  # weak periodic artefact, like a transposed-conv grid
    diff = S.mean_log_spectrum_2d(_frames_from_luma(gen)) - S.mean_log_spectrum_2d(_frames_from_luma(real))
    peaks = S.find_periodic_peaks(diff)
    found = {(ky, kx) for ky, kx, _ in peaks}
    assert expected <= found
    # the injected peaks are the strongest; any extra local maxima are noise outliers far below them
    # (the z = 4 detector has ~0.5 false pairs per 64-frame noise map, see test below)
    top = {(ky, kx) for ky, kx, _ in peaks[:len(expected)]}
    assert top == expected
    hmin = min(h for ky, kx, h in peaks if (ky, kx) in expected)
    assert all(h < 0.3 * hmin for ky, kx, h in peaks if (ky, kx) not in expected)
    assert all(h > 0 for _, _, h in peaks)


def test_find_periodic_peaks_robustness():
    d = np.zeros((N, N))
    assert S.find_periodic_peaks(d) == []
    d[10, 20] = 1e-9  # round-off-sized bump on a flat map is not a peak
    assert S.find_periodic_peaks(d) == []
    d = np.zeros((N, N))
    d[10:13, 20:23] = 5.0  # plateau → one peak
    assert len(S.find_periodic_peaks(d)) == 1
    d[0, 0] = np.nan
    with pytest.raises(ValueError):
        S.find_periodic_peaks(d)
