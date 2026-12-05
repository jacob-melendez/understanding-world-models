"""DIAMOND world model + real Atari env, paired rollouts (owner: S2). See docs/CONTRACT.md §3.6.
torch / DIAMOND imports must stay inside functions."""
from __future__ import annotations

import numpy as np

GAMES = ["Breakout", "Pong", "Boxing"]


def load_diamond(game: str, device: str = "cpu"):
    raise NotImplementedError


def collect_real(game: str, n_seq: int, T: int = 500, seed0: int = 1000, epsilon: float = 0.05,
                 device: str = "cpu") -> tuple[np.ndarray, np.ndarray, list[int]]:
    raise NotImplementedError


def rollout_world_model(game: str, real: np.ndarray, actions: np.ndarray, ctx: int = 4,
                        post_step_hook=None, seed: int = 0, device: str = "cpu") -> np.ndarray:
    raise NotImplementedError
