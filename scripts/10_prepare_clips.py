#!/usr/bin/env python
"""Real takes → clips/{scene}_{A,B}.npy, uint8 [T, 480, 848, 3] at 24 fps. Needs ffmpeg.

  python scripts/10_prepare_clips.py --scenes takes/scenes.csv --root data/video

scenes.csv lists one scene per row; see takes/README.md for how to film them. Video paths are relative to the CSV file. Takes must be
landscape (or have a center_y in scenes.csv), SDR (HDR off) and 24 fps. 16 s per take covers the longest test (the 14.9 s chained rollout).
Clips that already exist are skipped; delete one to redo it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from spectral_forensics import video_io as vio
from spectral_forensics.video_gen import pick_scenes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=16.0)
    ap.add_argument("--scene", type=int, default=None, help="row number in scenes.csv, from 0 (default: all)")
    a = ap.parse_args(argv)
    scenes = vio.load_scenes(a.scenes)
    names = pick_scenes(list(scenes["scene"]), a.scene)
    failed, missing = [], []
    for row in scenes[scenes["scene"].isin(names)].itertuples():
        for take, file, start in (("A", row.take_a, row.start_a), ("B", row.take_b, row.start_b)):
            out = a.root / "clips" / f"{row.scene}_{take}.npy"
            if out.exists():
                continue
            if not (a.scenes.parent / file).exists():
                missing.append(file)
                continue
            try:
                frames, info = vio.read_video(a.scenes.parent / file, a.seconds, start,
                                              None if row.center_y != row.center_y else row.center_y)
            except (ValueError, RuntimeError) as e:  # report every bad take in one run
                failed.append(f"{row.scene} take {take}: {e}")
                continue
            vio.save_clip(out, frames, {**info, "source_fps": info["fps"], "kind": "real", "scene": row.scene, "take": take, "fps": vio.FPS})
            print(f"{out.name}: {frames.shape[0]} frames from {info['width']}×{info['height']} {info['codec']}")
    if missing:
        print(f"not filmed yet ({len(missing)}): {', '.join(missing)}", file=sys.stderr)
    for f in failed:
        print("FAILED", f, file=sys.stderr)
    return 1 if failed or missing else 0


if __name__ == "__main__":
    sys.exit(main())
