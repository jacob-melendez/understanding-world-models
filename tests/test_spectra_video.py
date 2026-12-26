"""The toolkit on 448×448 video crops: bands in cycles per crop, sparse radial averages, temporal spectra in Hz."""
import numpy as np
import pytest

from spectral_forensics import spectra as S
from spectral_forensics import synth as Y

N, RM = 448, 224
RNG = np.random.default_rng(0)


def profile(img):
    return S.radial_profile(S.power_spectrum_2d(img), rmax=RM)


def test_bands_extend_the_defaults():
    assert {k: S.VIDEO_BANDS[k] for k in S.BANDS} == S.BANDS
    assert S.VIDEO_BANDS["fine"] == (S.RMAX + 1, RM + 1)


def test_sparse_and_dense_radial_averages_agree():
    ps = RNG.random((3, 160, 160))
    np.testing.assert_allclose(S.radial_profile(ps, rmax=80), ps.reshape(3, -1) @ S._radial_matrix(160, 160, 80), rtol=1e-12)
    assert S.radial_profile(ps[0], rmax=80).shape == (81,)
    assert S.radial_profile(ps[None], rmax=80).shape == (1, 3, 81)
    with pytest.raises(ValueError):
        S.radial_profile(ps, rmax=200)


@pytest.mark.parametrize("k,band", [(3, "low"), (10, "mid"), (25, "high"), (120, "fine")])
def test_sinusoid_lands_in_its_band(k, band):
    sh = S.band_energy(profile(Y.sinusoid(N, k, 0)), S.VIDEO_BANDS)
    assert max(sh, key=sh.get) == band and sh[band] > 0.9
    assert sum(sh.values()) == pytest.approx(1.0)


def test_bands_beyond_the_profile_raise():
    P = np.ones(33)
    with pytest.raises(ValueError):
        S.band_energy(P, S.VIDEO_BANDS)
    with pytest.raises(ValueError):
        S.band_power(P, S.VIDEO_BANDS)
    with pytest.raises(ValueError):
        S.spectral_drift(P, P, rmax=RM)


def test_shift_leaves_power_but_not_correlation():
    img = Y.power_law_noise(N, 2.0, RNG)
    sh = Y.circular_shift(img, 5, -9)
    a, b = (S.radial_profile(S.power_spectrum_2d(x, window=False), rmax=RM) for x in (img, sh))
    np.testing.assert_allclose(a[1:], b[1:], rtol=1e-9)  # DC is removed first, so it is only round-off
    c = S.band_limited_corr_all(img, sh, S.VIDEO_BANDS)
    assert c["low"] > 0.95 and abs(c["fine"]) < 0.2


def test_blur_follows_its_transfer_function():
    img = np.stack([Y.power_law_noise(N, 1.0, RNG) for _ in range(4)])
    sigma = 1.5
    p0, p1 = (S.radial_profile(S.power_spectrum_2d(x, window=False), rmax=RM).mean(0)
              for x in (img, np.stack([Y.gaussian_blur(i, sigma) for i in img])))
    r = np.array([5, 20, 50, 80])
    # the ring average weights the transfer function by the spectrum inside the ring, hence the tolerance
    np.testing.assert_allclose(p1[r] / p0[r], np.exp(-(2 * np.pi * r * sigma / N) ** 2), rtol=0.08)
    bp0, bp1 = S.band_power(p0, S.VIDEO_BANDS), S.band_power(p1, S.VIDEO_BANDS)
    assert bp1["low"] / bp0["low"] > 0.98 and bp1["fine"] / bp0["fine"] < 0.5


def test_block_average_keeps_the_low_band():
    """A 7×7 block average gives a 64×64 frame whose low band matches the 448×448 crop, up to the box filter's gain."""
    img = Y.power_law_noise(N, 2.0, RNG)
    small = img.reshape(64, 7, 64, 7).mean(axis=(1, 3))
    big = S.radial_profile(S.power_spectrum_2d(img), rmax=RM) / 7 ** 2  # |DFT|² / N² scales with the pixel count
    np.testing.assert_allclose(S.band_power(S.radial_profile(S.power_spectrum_2d(small)))["low"],
                               S.band_power(big, S.VIDEO_BANDS)["low"], rtol=0.02)


# --------------------------------------------------------------------------------------------- temporal, in Hz
def flicker_clip(f_hz, fps, seconds=4.0, size=16):
    t = np.arange(int(seconds * fps)) / fps
    phase = RNG.random((size, size)) * 2 * np.pi
    return 0.5 + 0.3 * np.sin(2 * np.pi * f_hz * t[:, None, None] + phase)


@pytest.mark.parametrize("fps", [15, 24, 30])
@pytest.mark.parametrize("f_hz", [2.0, 6.0])
def test_flicker_frequency_is_recovered_in_hz(fps, f_hz):
    f, P = S.temporal_spectrum(flicker_clip(f_hz, fps), fps)
    assert f[np.argmax(P)] == pytest.approx(f_hz, abs=0.6)


def test_band_share_does_not_depend_on_frame_rate():
    """The same motion filmed at 24 and 30 fps gives the same share. (2 Hz, not 1: one bin from DC would leak into it.)"""
    phase = RNG.random((3, 20, 20)) * 2 * np.pi

    def film(fps):
        t = np.arange(int(4 * fps))[:, None, None] / fps
        return sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in zip((2, 5, 8), (0.3, 0.15, 0.1), phase))

    a, b = S.temporal_band_share(film(24), 24), S.temporal_band_share(film(30), 30)
    assert a == pytest.approx(b, abs=0.01)
    assert a == pytest.approx((0.15 ** 2 + 0.1 ** 2) / (0.3 ** 2 + 0.15 ** 2 + 0.1 ** 2), abs=0.02)


def test_temporal_edge_cases():
    assert np.isnan(S.temporal_band_share(np.full((48, 8, 8), 0.4), 24))
    with pytest.raises(ValueError):
        S.temporal_band_share(flicker_clip(2, 15), 15)  # 12 Hz is above Nyquist
    with pytest.raises(ValueError):
        S.temporal_spectrum(np.zeros((10, 4, 4)), 24)
