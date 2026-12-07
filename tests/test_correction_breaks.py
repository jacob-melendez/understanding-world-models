"""Tests for scripts/06b_correction_breaks.py on tiny synthetic examples (owner: S5)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cb06b", ROOT / "scripts" / "06b_correction_breaks.py")
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)

PONG_BG = (144, 72, 17)
PADDLE = (92, 186, 92)


def pong_video(T: int, ys: np.ndarray) -> np.ndarray:
    """Brown Pong field with only the green agent paddle (2 px wide, 4 px tall) at column 56, top row ys[t]."""
    v = np.zeros((T, 64, 64, 3), np.uint8)
    v[:] = PONG_BG
    for t in range(T):
        v[t, ys[t]:ys[t] + 4, 56:58] = PADDLE
    return v


def paddle_path(T: int) -> np.ndarray:
    return (20 + 10 * np.sin(np.arange(T) / 7.0)).round().astype(int)


def test_identical_rollout_never_breaks():
    T = 60
    real = pong_video(T, paddle_path(T))
    lab = cb.sequence_labels(real, real.copy(), "Pong", 0, chance_ssim=0.925)
    for k in cb.LABELS:
        assert np.isnan(lab[k]), k


def test_displaced_paddle_breaks_at_onset():
    T, t0 = 60, 20
    ys = paddle_path(T)
    real = pong_video(T, ys)
    gys = ys.copy()
    gys[t0:] = np.clip(ys[t0:] + 10, 11, 54)   # 10 px vertical error from t0 on (> every d in CTRL_DS)
    gen = pong_video(T, gys)
    gen[:4] = real[:4]
    lab = cb.sequence_labels(real, gen, "Pong", 0, chance_ssim=0.925)
    for k in cb.CTRL_DS:
        assert lab[k] == t0, (k, lab[k])
    assert lab["object_break"] == t0
    assert lab["object_break_obj"] == "agent_paddle"


def test_small_error_breaks_only_for_small_d():
    T, t0 = 60, 10
    ys = paddle_path(T)
    real = pong_video(T, ys)
    gys = ys.copy()
    gys[t0:] = ys[t0:] + 5                       # 5 px error: > 3, 4 px; < 6, 8 px
    lab = cb.sequence_labels(real, pong_video(T, gys), "Pong", 0, chance_ssim=0.925)
    assert lab["ctrl_break_d3"] == t0 and lab["ctrl_break"] == t0
    assert np.isnan(lab["ctrl_break_d6"]) and np.isnan(lab["ctrl_break_d8"])


def test_paired_summary_censoring_and_counts():
    T = 100
    rows = []
    none = [10, 20, np.nan, 40, np.nan]
    spec = [15, 20, 50, 30, np.nan]
    for i, (a, b) in enumerate(zip(none, spec)):
        rows += [dict(seq=i, condition="none", ctrl_break=a), dict(seq=i, condition="spectral", ctrl_break=b)]
    s = cb.paired_summary(pd.DataFrame(rows), "ctrl_break", T)
    assert s["n_broken"] == {"none": 3, "spectral": 4}
    # censored at T: none = [10, 20, 100, 40, 100], spectral = [15, 20, 50, 30, 100] → d = [5, 0, -50, -10, 0]
    assert s["per_seq"]["none"] == [10, 20, 100, 40, 100]
    assert (s["n_improved"], s["n_unchanged"], s["n_worse"]) == (1, 2, 2)
    assert s["n_both_censored"] == 1
    assert s["delta_median"] == 0.0 and s["delta_mean"] == pytest.approx(-11.0)
    assert s["median_censored"] == {"none": 40.0, "spectral": 30.0}
    assert s["median_break_observed"]["none"] == 20.0
    assert 0 < s["wilcoxon_p"] <= 1


def test_paired_summary_all_equal_gives_no_p():
    rows = [dict(seq=i, condition=c, ctrl_break=np.nan) for i in range(4) for c in cb.CONDITIONS]
    s = cb.paired_summary(pd.DataFrame(rows), "ctrl_break", 500)
    assert s["wilcoxon_p"] is None and s["n_unchanged"] == 4 and s["n_broken"] == {"none": 0, "spectral": 0}


def test_cache_paths_match_06_naming():
    p = cb.cache_paths("Boxing", 500, 10)
    assert p["test"].name == "Boxing_T500_test_n10_s1000.npz"
    assert p["none"].name == "Boxing_T500_gen_none_n10_s1000_ts0.npz"
    assert p["spectral"].name == "Boxing_T500_gen_spectral_n10_s1000_ts0_ref5s2000_g0.5-2.npz"
