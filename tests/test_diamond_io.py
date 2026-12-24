"""Tests for spectral_forensics.diamond_io. Skipped unless torch, the DIAMOND clone and the HF checkpoints are available
(run ./setup_env.sh and use .venv/bin/python -m pytest tests/test_diamond_io.py)."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from spectral_forensics import diamond_io

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("ale_py") is None
    or not diamond_io.DIAMOND_SRC.is_dir(),
    reason="needs the setup_env.sh venv (torch, ale-py) and third_party/diamond; run ./setup_env.sh")


@pytest.fixture(scope="module")
def breakout_real():
    try:
        diamond_io.load_diamond("Breakout")
    except Exception as e:  # e.g. no network for the checkpoint
        pytest.skip(f"cannot load DIAMOND checkpoint: {e}")
    return diamond_io.collect_real("Breakout", 2, T=120)


def test_collect_shapes_and_determinism(breakout_real):
    real, acts, seeds = breakout_real
    assert real.shape == (2, 120, 64, 64, 3) and real.dtype == np.uint8
    assert acts.shape == (2, 120) and acts.dtype == np.int64
    assert seeds == [1000, 1001]
    assert acts.min() >= 0 and acts.max() < diamond_io.num_actions("Breakout")
    r2, a2, _ = diamond_io.collect_real("Breakout", 1, T=120)  # same seed → identical episode
    assert (r2[0] == real[0]).all() and (a2[0] == acts[0]).all()


def test_rollout_format(breakout_real):
    real, acts, _ = breakout_real
    gen = diamond_io.rollout_world_model("Breakout", real[:, :10], acts[:, :10], seed=0)
    assert gen.shape == (2, 10, 64, 64, 3) and gen.dtype == np.uint8
    assert (gen[:, :4] == real[:, :4]).all()
    # reproducible with the same torch seed; single-sequence input works
    g1 = diamond_io.rollout_world_model("Breakout", real[0, :10], acts[0, :10], seed=0)
    assert g1.shape == (10, 64, 64, 3)
    g2 = diamond_io.rollout_world_model("Breakout", real[0, :10], acts[0, :10], seed=0)
    assert (g1 == g2).all()


def test_post_step_hook_applied_and_fed_back(breakout_real):
    real, acts, _ = breakout_real
    calls = []

    def hook(frames):
        assert frames.dtype == np.float32 and frames.shape == (2, 64, 64, 3)
        assert frames.min() >= 0 and frames.max() <= 1
        calls.append(1)
        return np.zeros_like(frames)

    gen = diamond_io.rollout_world_model("Breakout", real[:, :8], acts[:, :8], post_step_hook=hook)
    assert len(calls) == 4
    assert (gen[:, 4:] == 0).all() and (gen[:, :4] == real[:, :4]).all()

    # identity hook gives the same frames as no hook (same seed)
    ident = diamond_io.rollout_world_model("Breakout", real[:, :8], acts[:, :8], post_step_hook=lambda f: f, seed=3)
    plain = diamond_io.rollout_world_model("Breakout", real[:, :8], acts[:, :8], seed=3)
    assert (ident == plain).all()


def test_pairing_alignment(breakout_real):
    """The first generated frame must match real[4] much better than real[3] / real[5], and true actions must beat
    shifted or random ones (catches off-by-one in the frame or action convention)."""
    real, acts, _ = breakout_real
    res = diamond_io.pairing_check("Breakout", real, acts, starts=(30, 60, 90), L=10, n_rep=2)
    assert res["ctx_equal"]
    assert res["gen4_vs_real4"] < 0.5 * min(res["gen4_vs_real3"], res["gen4_vs_real5"])
    assert res["mse_true"] < min(res["mse_shift+1"], res["mse_shift-1"], res["mse_random"])
