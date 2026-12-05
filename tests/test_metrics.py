import time

import numpy as np
import pandas as pd
import pytest
from skimage.metrics import structural_similarity

from spectral_forensics import spectra as S
from spectral_forensics import synth as Y
from spectral_forensics.metrics import METRIC_COLUMNS, mean_spectra, paired_metrics


def make_pair(T=60, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    base = np.stack([Y.power_law_noise(64, 2, rng) for _ in range(T)])
    real = np.repeat(base[..., None], 3, -1)
    real = (real * 255).round().astype(np.uint8)
    gen = real.copy()
    if noise:
        g = real.astype(float) + rng.normal(0, noise, real.shape) * np.linspace(0, 1, T)[:, None, None, None]
        gen = np.clip(g, 0, 255).round().astype(np.uint8)
    gen[:4] = real[:4]
    return real, gen


def test_metric_columns_exact():
    assert METRIC_COLUMNS == ["game", "seq", "t", "mse", "ssim", "drift",
                              "share_low_gen", "share_mid_gen", "share_high_gen",
                              "share_low_real", "share_mid_real", "share_high_real",
                              "corr_low", "corr_mid", "corr_high", "flicker_gen", "flicker_real"]


def test_paired_metrics_identical():
    real, gen = make_pair(T=40)
    df = paired_metrics(real, gen, "Pong", 3)
    assert list(df.columns) == METRIC_COLUMNS
    assert len(df) == 40
    assert (df.game == "Pong").all() and (df.seq == 3).all()
    np.testing.assert_array_equal(df.t, np.arange(40))
    np.testing.assert_allclose(df.mse, 0)
    np.testing.assert_allclose(df.ssim, 1)
    np.testing.assert_allclose(df.drift, 0)
    for b in ("low", "mid", "high"):
        np.testing.assert_allclose(df[f"corr_{b}"], 1, atol=1e-12)
        np.testing.assert_allclose(df[f"share_{b}_gen"], df[f"share_{b}_real"])
    np.testing.assert_allclose(df.share_low_gen + df.share_mid_gen + df.share_high_gen, 1)
    assert df.flicker_gen[:31].isna().all() and df.flicker_gen[31:].notna().all()
    np.testing.assert_allclose(df.flicker_gen, df.flicker_real, equal_nan=True)


def test_paired_metrics_values_match_reference():
    real, gen = make_pair(T=40, seed=1, noise=40)
    df = paired_metrics(real, gen, "Breakout", 0)
    t = 30
    exp_mse = np.mean((gen[t] / 255.0 - real[t] / 255.0) ** 2)
    assert df.mse[t] == pytest.approx(exp_mse)
    yr, yg = S.to_luma(real[t]), S.to_luma(gen[t])
    assert df.ssim[t] == pytest.approx(structural_similarity(yg, yr, data_range=1.0))
    assert df.drift[t] == pytest.approx(float(S.spectral_drift(S.radial_power(gen[t]), S.radial_power(real[t]))))
    assert df.corr_high[t] == pytest.approx(float(S.band_limited_corr(yg, yr, "high")))
    assert df.share_high_gen[t] == pytest.approx(float(S.band_energy(S.radial_power(gen[t]))["high"]))
    assert df.flicker_gen[35] == pytest.approx(S.temporal_flicker(S.to_luma(gen))[35])
    # added white noise: drift grows with t, high-band correlation degrades before low-band
    assert df.drift[39] > df.drift[10] > 0
    assert df.corr_high[39] < df.corr_low[39]
    assert df.share_high_gen[39] > df.share_high_real[39]


def test_paired_metrics_speed():
    real, gen = make_pair(T=500, seed=2, noise=20)
    t0 = time.perf_counter()
    df = paired_metrics(real, gen, "Boxing", 1)
    dt = time.perf_counter() - t0
    assert len(df) == 500
    assert dt < 10, f"paired_metrics took {dt:.1f}s"


def test_mean_spectra():
    pairs = [make_pair(T=30, seed=s, noise=30) for s in range(3)]
    out = mean_spectra(pairs, ctx=4)
    assert set(out) == {"real_log2d", "gen_log2d", "P_real_t", "P_gen_t"}
    assert out["real_log2d"].shape == (64, 64) and out["P_real_t"].shape == (30, 33)
    exp_real = S.mean_log_spectrum_2d(np.concatenate([r[4:] for r, _ in pairs]))
    exp_gen = S.mean_log_spectrum_2d(np.concatenate([g[4:] for _, g in pairs]))
    np.testing.assert_allclose(out["real_log2d"], exp_real, rtol=1e-10)
    np.testing.assert_allclose(out["gen_log2d"], exp_gen, rtol=1e-10)
    exp_P = np.mean([S.radial_power(g) for _, g in pairs], axis=0)
    np.testing.assert_allclose(out["P_gen_t"], exp_P, rtol=1e-10)
    # unequal lengths: each t averages over the sequences that reach it
    short = (pairs[0][0][:10], pairs[0][1][:10])
    out2 = mean_spectra([pairs[1], short])
    np.testing.assert_allclose(out2["P_real_t"][20], S.radial_power(pairs[1][0][20]), rtol=1e-10)
    np.testing.assert_allclose(out2["P_real_t"][5],
                               0.5 * (S.radial_power(pairs[1][0][5]) + S.radial_power(short[0][5])), rtol=1e-10)


def test_mean_spectra_chunk_boundary():
    # T > chunk (250) exercises the chunked ctx handling
    rng = np.random.default_rng(5)
    real = rng.integers(0, 256, (260, 64, 64, 3), dtype=np.uint8)
    gen = rng.integers(0, 256, (260, 64, 64, 3), dtype=np.uint8)
    out = mean_spectra([(real, gen)], ctx=4)
    np.testing.assert_allclose(out["gen_log2d"], S.mean_log_spectrum_2d(gen[4:]), rtol=1e-10)


def test_shape_mismatch_raises():
    real, gen = make_pair(T=10)
    with pytest.raises(ValueError):
        paired_metrics(real, gen[:5], "Pong", 0)
