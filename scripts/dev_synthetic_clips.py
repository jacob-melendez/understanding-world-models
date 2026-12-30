#!/usr/bin/env python
"""Synthetic clips with a known failure, to test scripts 14 and 15 before any real clip exists.

  python scripts/dev_synthetic_clips.py --root /tmp/blur --failure blur
  python scripts/14_video_metrics.py --root /tmp/blur && python scripts/15_figures_video.py --root /tmp/blur

Each scene is a still 1/f textured background with textured discs moving over it. The two takes share the background but not the
motion. The "codec" is a slight blur. "Generated" clips start from the codec clip and add one failure:
  none    nothing but faint noise            blur   blur that grows from 0 to 2 px
  speed   everything moves at the wrong speed (each seed its own)    both   blur and speed
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from spectral_forensics import synth
from spectral_forensics import video_io as vio

N = vio.CROP
CTX = 5


class Scene:
    """Renders any (fractional) frame time, so a wrong speed is simply a different clock."""

    def __init__(self, seed: int, n_discs: int = 4):
        rng = np.random.default_rng(seed)
        self.bg = 0.35 + 0.3 * synth.power_law_noise(N, 2.0, rng)
        self.discs = []
        for _ in range(n_discs):
            tex = 0.3 + 0.6 * synth.power_law_noise(N, 1.8, rng)
            self.discs.append((tex, rng.uniform(45, 90)))

    def path(self, take: int):
        rng = np.random.default_rng(1000 * take + len(self.discs) + int(self.bg[0, 0] * 1e6))
        return [(rng.uniform(100, 180, 2), rng.uniform(0.35, 0.8, 2) * rng.choice([-1, 1], 2), rng.uniform(0, 2 * np.pi, 2))
                for _ in self.discs]

    def frame(self, path, seconds: float) -> np.ndarray:
        img = self.bg.copy()
        for (tex, rad), (amp, freq, ph) in zip(self.discs, path):
            cy, cx = N / 2 + amp * np.sin(2 * np.pi * freq * seconds + ph)
            dy, dx = int(round(cy)), int(round(cx))
            r = int(rad) + 2  # only the disc's own rows and columns
            y, x = (np.arange(max(c - r, 0), min(c + r + 1, N)) for c in (dy, dx))
            m = np.clip(rad + 0.5 - np.hypot(y[:, None] - dy, x[None] - dx), 0, 1)
            box = np.s_[y[0]:y[-1] + 1, x[0]:x[-1] + 1]
            img[box] = img[box] * (1 - m) + tex[np.ix_((y - dy) % N, (x - dx) % N)] * m
        return img


def to_rgb8(y: np.ndarray) -> np.ndarray:
    return np.repeat((np.clip(y, 0, 1) * 255).round().astype(np.uint8)[..., None], 3, axis=-1)


def make_scene(root: Path, name: str, index: int, failure: str, seeds: int, n: int, sets=("cosmos_continue",)) -> None:
    sc, fps = Scene(index), vio.FPS
    n_real = int(n * 1.25) + 2
    codec = lambda y: gaussian_filter(y, 0.6)  # noqa: E731
    for take in range(2):
        p = sc.path(take)
        clip = np.stack([to_rgb8(sc.frame(p, t / fps)) for t in range(n_real)])
        vio.save_clip(root / "clips" / f"{name}_{'AB'[take]}.npy", clip, {"kind": "real", "scene": name, "fps": fps})
    p = sc.path(0)
    base = [codec(sc.frame(p, t / fps)) for t in range(n)]
    for m in ("cosmos", "mochi") if "mochi_text" in sets else ("cosmos",):
        vio.save_clip(root / "codec" / m / f"{name}_A.npy", np.stack([to_rgb8(y) for y in base]), {"kind": "codec", "fps": fps})
    for kind in sets:
        for seed in range(seeds):
            rng = np.random.default_rng([index, seed, len(kind)])
            rate = [1.3, 0.7, 1.15][seed % 3] if failure in ("speed", "both") else 1.0
            out = []
            for t in range(n):
                k = max(t - CTX + 1, 0)
                y = base[t] if rate == 1.0 or k == 0 else codec(sc.frame(p, (t + (rate - 1) * k) / fps))
                if failure in ("blur", "both"):
                    y = gaussian_filter(y, 2.0 * k / (n - CTX))
                out.append(to_rgb8(y + rng.normal(0, 0.002, y.shape) if k else y))
            vio.save_clip(root / "gen" / kind / f"{name}_s{seed}.npy", np.stack(out),
                          {"kind": "generated", "scene": name, "fps": fps, "seed": seed, "filter_changed": False})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--failure", choices=["none", "blur", "speed", "both"], required=True)
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--num-frames", type=int, default=93)
    ap.add_argument("--sets", nargs="+", default=["cosmos_continue"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    a.root.mkdir(parents=True, exist_ok=True)
    (a.root / "SYNTHETIC").write_text(f"failure: {a.failure}\n")
    jobs = [(a.root, f"scene{i:02d}", i, a.failure, a.seeds, a.num_frames, tuple(a.sets)) for i in range(a.scenes)]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(make_scene, *zip(*jobs)))
    else:
        for j in jobs:
            make_scene(*j)
    print(f"{a.scenes} synthetic scenes ({a.failure}) in {a.root}")


if __name__ == "__main__":
    main()
