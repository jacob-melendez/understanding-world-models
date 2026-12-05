import numpy as np
import pytest

from spectral_forensics.aliasing.rate_estimate import angular_profile, estimate_rotation, spoke_contrast
from spectral_forensics.aliasing.wheel import (WheelLUT, box_sinc, fold, frame_angles, make_dataset,
                                               render_video, render_wheel, subframe_offsets)

SPOKES = (3, 4, 5, 6, 8)


def wrap(x):
    return x - np.floor(x + 0.5)


# --- fold -------------------------------------------------------------------------------------------------
def test_fold_values():
    nu = np.array([0.0, 0.2, 0.49, 0.5, 0.51, 0.8, 1.0, 1.2, 1.5, -0.2, -0.5])
    exp = np.array([0.0, 0.2, 0.49, -0.5, -0.49, -0.2, 0.0, 0.2, -0.5, -0.2, -0.5])
    np.testing.assert_allclose(fold(nu), exp, atol=1e-12)


def test_fold_range_and_periodicity():
    nu = np.linspace(-3, 3, 10001)
    f = fold(nu)
    assert f.min() >= -0.5 and f.max() < 0.5
    np.testing.assert_allclose(fold(nu + 1.0), f, atol=1e-9)
    np.testing.assert_allclose(wrap(f - nu), 0, atol=1e-9)   # differs from nu by an integer


def test_box_sinc():
    assert box_sinc(0.0) == pytest.approx(1.0)
    assert box_sinc(0.5) == pytest.approx(2 / np.pi)
    assert box_sinc(1.0) == pytest.approx(0.0, abs=1e-12)
    assert box_sinc(1.5) == pytest.approx(2 / (3 * np.pi))


# --- renderer ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", SPOKES)
def test_renderer_exact_n_fold_symmetry(n):
    a = 0.37
    img = render_wheel(n, a)
    assert img.shape == (32, 32) and img.min() >= 0 and img.max() <= 1
    np.testing.assert_allclose(render_wheel(n, a + 2 * np.pi / n), img, atol=1e-9)
    np.testing.assert_allclose(render_wheel(n, a - 3 * 2 * np.pi / n), img, atol=1e-9)
    # ... but NOT symmetric under half a spoke period (the spokes are visible).
    assert np.abs(render_wheel(n, a + np.pi / n) - img).max() > 0.5


def test_renderer_rotation_direction_is_ccw():
    # Spoke at angle 0 points to +x (right of centre); angle pi/2 (N=3 -> not equivalent) points up.
    img0 = render_wheel(3, 0.0, size=32, aa=4)
    img90 = render_wheel(3, np.pi / 2, size=32, aa=4)
    c = 15.5
    right = img0[int(c) : int(c) + 2, 22].mean()
    up90 = img90[9, int(c) : int(c) + 2].mean()
    down90 = img90[22, int(c) : int(c) + 2].mean()
    assert right > 0.9 and up90 > 0.9 and down90 < 0.5


def test_renderer_vectorised_matches_scalar():
    ang = np.array([[0.1, 0.7], [1.3, 2.9]])
    batch = render_wheel(5, ang)
    assert batch.shape == (2, 2, 32, 32)
    for i in range(2):
        for j in range(2):
            np.testing.assert_allclose(batch[i, j], render_wheel(5, ang[i, j]))


def test_frame_angles():
    np.testing.assert_allclose(frame_angles(4, 0.5, 3, 0.2), 0.2 + 2 * np.pi * 0.5 / 4 * np.arange(3))


@pytest.mark.parametrize("nu", [0.3, 0.8, 1.0])
def test_blur_is_mean_of_subrenders(nu):
    n, th, M = 4, 0.4, 16
    vid = render_video(n, nu, 3, th, blur=True, m_sub=M)
    step = 2 * np.pi * nu / n
    for k in range(3):
        subs = [render_wheel(n, th + k * step + step * (m + 0.5) / M) for m in range(M)]
        np.testing.assert_allclose(vid[k], np.mean(subs, axis=0), atol=1e-12)
    assert np.allclose(subframe_offsets(n, nu, False), 0)


def test_blur_identity_at_zero_rate_and_impulse_equals_render():
    np.testing.assert_allclose(render_video(5, 0.0, 2, 0.3, blur=True)[0], render_wheel(5, 0.3), atol=1e-12)
    np.testing.assert_allclose(render_video(5, 0.7, 2, 0.3)[1], render_wheel(5, 0.3 + 2 * np.pi * 0.7 / 5))


def test_impulse_video_depends_only_on_folded_rate():
    for nu in (0.8, 1.3):
        np.testing.assert_allclose(render_video(4, nu, 5, 0.2), render_video(4, fold(nu), 5, 0.2), atol=1e-9)


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
def test_blur_attenuates_spoke_harmonic_like_sinc(nu):
    n = 4
    c0 = spoke_contrast(render_wheel(n, 0.1), n)["fund"]
    c = spoke_contrast(render_video(n, nu, 1, 0.1, blur=True)[0], n)["fund"]
    dirichlet = abs(np.sin(np.pi * nu) / (16 * np.sin(np.pi * nu / 16))) if nu else 1.0
    assert c / c0 == pytest.approx(dirichlet, abs=0.02)
    assert c / c0 == pytest.approx(box_sinc(nu), abs=0.03)


def test_lut_matches_direct_renderer():
    lut = WheelLUT((3, 6))
    for n in (3, 6):
        for nu, blur in ((0.3, False), (0.9, True)):
            d = lut.video(n, nu, 4, 1.1, blur) - render_video(n, nu, 4, 1.1, blur)
            assert np.abs(d).mean() < 2e-3 and np.abs(d).max() < 0.1


def test_make_dataset_shapes():
    lut = WheelLUT((3, 4))
    X, Y, ns, nus, th = make_dataset(lut, 7, True, np.random.default_rng(0), n_spokes_choices=(3, 4))
    assert X.shape == (7, 4, 32, 32) and Y.shape == (7, 1, 32, 32) and X.dtype == np.float32
    assert set(ns) <= {3, 4} and nus.min() >= 0 and nus.max() <= 1.5
    i = 2
    np.testing.assert_allclose(Y[i, 0], lut.video(int(ns[i]), nus[i], 5, th[i], True)[4], atol=1e-6)


# --- rate estimator ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", SPOKES)
def test_estimator_accuracy_impulse(n):
    rng = np.random.default_rng(n)
    for nu in np.linspace(0, 1.5, 61):
        th = rng.uniform(0, 2 * np.pi)
        v = render_video(n, nu, 2, th)
        al = fold(nu)
        if abs(al) < 0.45:
            assert abs(estimate_rotation(v[0], v[1], n) - al) < 0.02, (n, nu)


def test_estimator_sign_and_antisymmetry():
    v = render_video(4, 0.2, 2, 0.5)
    assert estimate_rotation(v[0], v[1], 4) == pytest.approx(0.2, abs=0.02)
    assert estimate_rotation(v[1], v[0], 4) == pytest.approx(-0.2, abs=0.02)
    v = render_video(4, 0.8, 2, 0.5)                    # beyond Nyquist: appears to turn backwards
    assert estimate_rotation(v[0], v[1], 4) == pytest.approx(-0.2, abs=0.02)


def test_estimator_range_and_nan():
    v = render_video(6, 0.5, 2, 0.0)
    e = estimate_rotation(v[0], v[1], 6)
    assert -0.5 <= e < 0.5 and abs(abs(e) - 0.5) < 0.02
    flat = np.full((32, 32), 0.3)
    assert np.isnan(estimate_rotation(flat, flat, 4))


def test_estimator_on_blurred_pairs_reports_folded_phase():
    for nu in (0.3, 0.7, 1.2):
        v = render_video(5, nu, 2, 0.2, blur=True)
        assert abs(wrap(estimate_rotation(v[0], v[1], 5) - fold(nu))) < 0.02


def test_angular_profile_shift():
    a = angular_profile(render_wheel(4, 0.0))
    b = angular_profile(render_wheel(4, 2 * np.pi * 10 / 360))   # 10 degrees = 10 bins
    d = np.abs(np.roll(a, 10) - b)
    assert d.max() < 0.08 and d.mean() < 0.01
    assert np.abs(np.roll(a, -10) - b).mean() > 0.1


# --- CNN (torch) ------------------------------------------------------------------------------------------
def test_cnn_shapes_and_quick_training():
    torch = pytest.importorskip("torch")
    from spectral_forensics.aliasing.cnn import build_model, predict, train_model

    m = build_model()
    out = m(torch.zeros(3, 4, 32, 32))
    assert out.shape == (3, 1, 32, 32) and float(out.detach().min()) >= 0 and float(out.detach().max()) <= 1
    lut = WheelLUT((4,))
    rng = np.random.default_rng(0)
    X, Y, *_ = make_dataset(lut, 256, False, rng, n_spokes_choices=(4,))
    model, hist = train_model(X, Y, X[:64], Y[:64], epochs=2, batch=64, log=lambda *a: None)
    assert hist["train_loss"][1] < hist["train_loss"][0]
    assert predict(model, X[:5]).shape == (5, 32, 32)


def test_estimator_nan_when_blur_erases_spokes():
    # At nu = 1 a 100%-shutter box filter averages over exactly one spoke period: no spokes are left, so the
    # estimator must not lock onto the pixel grid's 4-fold structure.
    for n in SPOKES:
        v = render_video(n, 1.0, 2, 0.2, blur=True)
        assert np.isnan(estimate_rotation(v[0], v[1], n))
