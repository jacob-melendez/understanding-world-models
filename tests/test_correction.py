"""Tests for spectral_forensics.correction (S4)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from spectral_forensics.correction import (
    _radial_index_unshifted,
    _radial_power,
    _radial_power_local,
    apply_radial_gain,
    make_spectral_hook,
    radial_gain,
)

RNG = np.random.default_rng(0)


# ---------- small local helpers (independent of the S1 toolkit) ----------
def _power_law_noise(n: int, alpha: float, rng) -> np.ndarray:
    ky = np.fft.fftfreq(n) * n
    kx = np.fft.fftfreq(n) * n
    r = np.hypot(ky[:, None], kx[None, :])
    r[0, 0] = 1.0
    amp = r ** (-alpha / 2)
    amp[0, 0] = 0.0
    phase = np.exp(2j * np.pi * rng.random((n, n)))
    img = np.real(np.fft.ifft2(amp * phase))
    img = (img - img.mean()) / (img.std() + 1e-12)
    return img


def _to_rgb(gray: np.ndarray) -> np.ndarray:
    return np.repeat(gray[..., None], 3, axis=-1)


def _log_err(P_a, P_b):
    return np.mean(np.abs(np.log(P_a[1:] + 1e-10) - np.log(P_b[1:] + 1e-10)))


# ---------- radial_gain ----------
def test_gain_identity_when_spectra_match():
    P = RNG.random(33) + 0.1
    g = radial_gain(P, P)
    assert g.shape == (33,)
    np.testing.assert_allclose(g, 1.0)


def test_gain_clipping_and_dc():
    P_ref = np.full(33, 1.0)
    P_gen = np.full(33, 1.0)
    P_gen[5] = 100.0  # needs 0.1 → clipped to 0.5
    P_gen[20] = 1e-4  # needs 100 → clipped to 2
    P_gen[0] = 1e6  # DC must stay 1
    P_gen[10] = 4.0  # needs exactly 0.5
    g = radial_gain(P_ref, P_gen)
    assert g[0] == 1.0
    assert g[5] == 0.5 and g[20] == 2.0
    np.testing.assert_allclose(g[10], 0.5)
    assert np.all((g >= 0.5) & (g <= 2.0))


def test_gain_broadcasts_over_frames():
    P_ref = RNG.random(33) + 0.1
    P_gen = RNG.random((4, 33)) + 0.1
    g = radial_gain(P_ref, P_gen)
    assert g.shape == (4, 33)
    np.testing.assert_allclose(g[2], radial_gain(P_ref, P_gen[2]))


# ---------- apply_radial_gain ----------
def test_unit_gain_leaves_frame_unchanged():
    x = RNG.random((2, 3, 64, 64, 3))
    y = apply_radial_gain(x, np.ones(33))
    assert y.shape == x.shape
    np.testing.assert_allclose(y, x, atol=1e-12)


def test_output_range_shape_dtype_and_batch():
    x = RNG.random((5, 64, 64, 3)).astype(np.float32)
    g = np.linspace(0.5, 2.0, 33)
    y = apply_radial_gain(x, g)
    assert y.shape == x.shape and y.dtype == np.float32
    assert y.min() >= 0.0 and y.max() <= 1.0
    # batched result equals per-frame result
    for i in range(5):
        np.testing.assert_allclose(y[i], apply_radial_gain(x[i], g), atol=1e-6)
    # per-frame gains
    gb = np.stack([np.ones(33), g, g[::-1], np.full(33, 0.5), np.full(33, 2.0)])
    yb = apply_radial_gain(x, gb)
    for i in range(5):
        np.testing.assert_allclose(yb[i], apply_radial_gain(x[i], gb[i]), atol=1e-6)
    np.testing.assert_allclose(yb[0], x[0], atol=1e-6)
    with pytest.raises(ValueError):
        apply_radial_gain(x, np.ones((4, 33)))


def test_dc_preserved_without_clipping():
    x = 0.5 + 0.02 * RNG.standard_normal((64, 64, 3))
    g = np.linspace(0.5, 2.0, 33)
    g[0] = 1.0  # radial_gain always sets this; apply_radial_gain applies gain[0] as given
    y = apply_radial_gain(x, g)
    assert 0 < y.min() and y.max() < 1  # no clipping happened
    np.testing.assert_allclose(y.mean(axis=(0, 1)), x.mean(axis=(0, 1)), atol=1e-9)


def test_corner_bins_use_gain_32():
    r = _radial_index_unshifted(64, 64)
    assert r.max() == 32 and r[0, 0] == 0 and r[32, 32] == 32  # (ky,kx)=(-32,-32) corner → clipped to 32
    # impulse in the corner frequency gets gain[32]
    g = np.ones(33)
    g[32] = 0.7
    x = 0.5 + 0.1 * np.cos(np.pi * (np.arange(64)[:, None] + np.arange(64)[None, :]))  # (32,32) checkerboard
    y = apply_radial_gain(_to_rgb(x), g)[..., 0]
    np.testing.assert_allclose(y - 0.5, 0.7 * (x - 0.5), atol=1e-12)


def test_blur_restoration():
    """Blurred noise image filtered with P_ref from the sharp image: log spectral error drops by > 50%."""
    n = 64
    sharp = _power_law_noise(n, 2.0, np.random.default_rng(1))
    sharp = 0.5 + 0.08 * sharp  # stays well inside [0, 1]
    blurred = gaussian_filter(sharp, sigma=0.6, mode="wrap")
    P_ref = _radial_power_local(_to_rgb(sharp))
    P_blur = _radial_power_local(_to_rgb(blurred))
    err0 = _log_err(P_blur, P_ref)
    # wide clip so the gain can fully invert a sigma=0.6 blur (|H(32)| ≈ 0.17)
    g = radial_gain(P_ref, P_blur, gmin=0.1, gmax=10.0)
    fixed = apply_radial_gain(_to_rgb(blurred), g)
    err1 = _log_err(_radial_power_local(fixed), P_ref)
    assert err1 < 0.5 * err0, (err0, err1)
    # also with the default [0.5, 2] clip the error must decrease
    g2 = radial_gain(P_ref, P_blur)
    err2 = _log_err(_radial_power_local(apply_radial_gain(_to_rgb(blurred), g2)), P_ref)
    assert err2 < err0
    # and the restored image is closer to the sharp one in pixels
    assert np.mean((fixed[..., 0] - sharp) ** 2) < np.mean((blurred - sharp) ** 2)


def test_blur_restoration_mild_default_clip():
    """A milder blur (σ=0.4) is restorable within the default [0.5, 2] clip: error drops by > 50%."""
    sharp = 0.5 + 0.08 * _power_law_noise(64, 2.0, np.random.default_rng(2))
    blurred = gaussian_filter(sharp, sigma=0.4, mode="wrap")
    P_ref = _radial_power_local(_to_rgb(sharp))
    P_blur = _radial_power_local(_to_rgb(blurred))
    fixed = apply_radial_gain(_to_rgb(blurred), radial_gain(P_ref, P_blur))
    assert _log_err(_radial_power_local(fixed), P_ref) < 0.5 * _log_err(P_blur, P_ref)


# ---------- zero phase ----------
CY, CX = 22, 40


def _blob_image():
    """A symmetric object (Gaussian blob + square 'brick') centred at (CY, CX) on a flat background."""
    yy, xx = np.mgrid[0:64, 0:64]
    img = 0.3 + 0.3 * np.exp(-((yy - CY) ** 2 + (xx - CX) ** 2) / (2 * 3.0**2))
    img[CY - 2 : CY + 3, CX - 2 : CX + 3] += 0.2
    return img


def _local_centroid(img, half=12):
    """Centroid of |img - background| inside a window around (CY, CX)."""
    win = img[CY - half : CY + half + 1, CX - half : CX + half + 1]
    w = np.abs(win - np.median(img))
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    return np.array([CY + (w * yy).sum() / w.sum(), CX + (w * xx).sum() / w.sum()])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_zero_phase_no_shift(seed):
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.5, 2.0, 33)
    g[0] = 1.0
    x = _blob_image()
    y = apply_radial_gain(_to_rgb(x), g)[..., 0]
    # the object's centroid stays at (CY, CX)
    c_in, c_out = _local_centroid(x), _local_centroid(y)
    np.testing.assert_allclose(c_in, [CY, CX], atol=1e-9)
    assert np.all(np.abs(c_out - c_in) < 0.05), (c_in, c_out)
    # circular cross-correlation peak with the input at zero shift
    xc = np.real(np.fft.ifft2(np.fft.fft2(y - y.mean()) * np.conj(np.fft.fft2(x - x.mean()))))
    assert np.unravel_index(np.argmax(xc), xc.shape) == (0, 0)


def test_contrast_of_a_non_symmetric_scene_does_not_shift():
    """Asymmetric scene (blob + offset paddle), smooth high-boost gain: cross-correlation peak stays at (0, 0)."""
    x = _blob_image()
    x[10:14, 10:30] = 0.6
    g = np.clip(np.linspace(1.0, 2.0, 33), 0.5, 2.0)
    y = apply_radial_gain(_to_rgb(x), g)[..., 0]
    xc = np.real(np.fft.ifft2(np.fft.fft2(y - y.mean()) * np.conj(np.fft.fft2(x - x.mean()))))
    assert np.unravel_index(np.argmax(xc), xc.shape) == (0, 0)


def test_impulse_response_real_even_and_shift_equivariant():
    g = np.random.default_rng(3).uniform(0.5, 2.0, 33)
    g[0] = 1.0
    ridx = _radial_index_unshifted(64, 64)
    G = g[ridx]
    h = np.fft.ifft2(G)
    assert np.max(np.abs(h.imag)) < 1e-12  # real
    hr = h.real
    np.testing.assert_allclose(hr, np.roll(hr[::-1, ::-1], (1, 1), axis=(0, 1)), atol=1e-12)  # even: h[n] = h[-n]
    # shift theorem: filter(shift(x)) == shift(filter(x)) (no clipping here)
    x = 0.5 + 0.05 * RNG.standard_normal((64, 64, 3))
    a = apply_radial_gain(np.roll(x, (5, -7), axis=(0, 1)), g)
    b = np.roll(apply_radial_gain(x, g), (5, -7), axis=(0, 1))
    np.testing.assert_allclose(a, b, atol=1e-12)


# ---------- hook ----------
def test_hook_shapes_and_fixed_point():
    frames = (0.5 + 0.1 * RNG.standard_normal((3, 64, 64, 3))).clip(0, 1).astype(np.float32)
    P_ref = _radial_power(frames).mean(axis=0)
    hook = make_spectral_hook(P_ref)
    out = hook(frames)
    assert out.shape == frames.shape and out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 1
    assert len(hook.gains) == 1 and hook.gains[0].shape == (3, 33)
    # a frame whose spectrum equals P_ref is (nearly) a fixed point
    hook1 = make_spectral_hook(_radial_power(frames[:1])[0])
    np.testing.assert_allclose(hook1(frames[:1]), frames[:1], atol=1e-5)


def test_hook_moves_spectrum_toward_reference():
    sharp = np.stack([0.5 + 0.08 * _power_law_noise(64, 2.0, np.random.default_rng(s)) for s in range(4)])
    blurred = np.stack([gaussian_filter(s, 0.5, mode="wrap") for s in sharp])
    P_ref = _radial_power(_to_rgb(sharp)).mean(axis=0)
    hook = make_spectral_hook(P_ref)
    out = hook(_to_rgb(blurred).astype(np.float32))
    e0 = np.mean([_log_err(p, P_ref) for p in _radial_power(_to_rgb(blurred))])
    e1 = np.mean([_log_err(p, P_ref) for p in _radial_power(out)])
    assert e1 < e0


def test_hook_accepts_torch_tensor():
    torch = pytest.importorskip("torch")
    frames = torch.rand(2, 64, 64, 3)
    hook = make_spectral_hook(np.ones(33) * 1e-3)
    out = hook(frames)
    assert isinstance(out, torch.Tensor) and out.shape == frames.shape and out.dtype == frames.dtype


def test_local_radial_power_matches_toolkit_if_available():
    from spectral_forensics import spectra

    x = RNG.random((2, 64, 64, 3))
    try:
        P_tk = spectra.radial_power(x)
    except NotImplementedError:
        pytest.skip("S1 toolkit not merged yet")
    np.testing.assert_allclose(_radial_power_local(x), P_tk, rtol=1e-8, atol=1e-14)


def test_hook_rejects_out_of_contract_input():
    hook = make_spectral_hook(np.ones(33) * 1e-3)
    with pytest.raises(TypeError):
        hook(np.zeros((1, 64, 64, 3), np.uint8))
    with pytest.raises(ValueError):
        hook(np.full((1, 64, 64, 3), -0.5, np.float32))  # [-1, 1] model space must be converted by the caller
