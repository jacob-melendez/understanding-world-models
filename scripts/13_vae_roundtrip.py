#!/usr/bin/env python
"""Codec control: real clips through a model's VAE and back, with no generation in between.

  python scripts/13_vae_roundtrip.py --model cosmos --scenes takes/scenes.csv --root data/video
  → codec/cosmos/{scene}_A.npy (357 frames, 832 wide)   codec/mochi/{scene}_A.npy (85 frames, 848 wide)

What the codec loses, no generated clip can have. Comparing generated video with this control, rather than with the raw clip,
separates generation from compression. Use the same --vae-dtype as for the generated clips. The encoder's
mean is used rather than a random sample, so the result is deterministic.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from spectral_forensics import video_gen as vg
from spectral_forensics import video_io as vio

SETTINGS = {"cosmos": dict(width=vio.COSMOS_WIDTH, num_frames=357, stride=4),
            "mochi": dict(width=vio.WIDTH, num_frames=85, stride=6)}


def load_vae(model: str, dtype: str):
    import torch
    from diffusers import AutoencoderKLMochi, AutoencoderKLWan

    dt = getattr(torch, dtype)
    if model == "cosmos":
        return AutoencoderKLWan.from_pretrained(vg.COSMOS_REPO, subfolder="vae", revision=vg.COSMOS_REV, dtype=dt,
                                                local_files_only=True)
    return AutoencoderKLMochi.from_pretrained(vg.verify_mochi("vae"), subfolder="vae", dtype=dt)


def roundtrip(vae, frames: np.ndarray, device: str) -> np.ndarray:
    """uint8 [T, H, W, 3] → encode → decode → uint8 of the same shape."""
    import torch

    with torch.no_grad():
        x = torch.from_numpy(np.array(frames)).to(device).permute(3, 0, 1, 2)[None].to(vae.dtype) / 127.5 - 1.0
        if type(vae).__name__ == "AutoencoderKLMochi":  # a whole clip at once doesn't fit on a 48 GB card
            y = vg.mochi_decode(vae, vg.mochi_encode(vae, x))
        else:
            y = vae.decode(vae.encode(x).latent_dist.mode()).sample
        y = y[0].float().clamp(-1, 1)
        out = ((y + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    if out.shape != frames.shape:
        raise RuntimeError(f"round trip changed the shape from {frames.shape} to {out.shape}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(SETTINGS), required=True)
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--scene", type=int, default=None, help="row number in scenes.csv (default: all)")
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vae-dtype", choices=["float32", "bfloat16"], default="float32")
    a = ap.parse_args(argv)
    s = SETTINGS[a.model]
    n = a.num_frames or s["num_frames"]
    if (n - 1) % s["stride"]:
        ap.error(f"--num-frames must be {s['stride']}k + 1 for {a.model}")
    scenes = vg.pick_scenes(list(vio.load_scenes(a.scenes)["scene"]), a.scene)
    todo = [x for x in scenes if not (a.root / "codec" / a.model / f"{x}_A.npy").exists()]
    if not todo:
        print("nothing to do")
        return
    vae = load_vae(a.model, a.vae_dtype).to(a.device)
    for scene in todo:
        real = vio.load_clip(a.root / "clips" / f"{scene}_A.npy")
        x = max((real.shape[2] - s["width"]) // 2, 0)
        meta = dict(kind="codec", model=a.model, scene=scene, fps=vio.FPS, vae_dtype=a.vae_dtype)
        with vg.Run(a.device, **meta) as run:
            out = roundtrip(vae, real[:n, :, x:real.shape[2] - x], a.device)
        path = vio.save_clip(a.root / "codec" / a.model / f"{scene}_A.npy", out, run.meta)
        print(f"{a.model} {path.name}: {out.shape[0]} frames in {run.meta['seconds']} s, peak {run.meta.get('peak_gb', '?')} GB",
              flush=True)


if __name__ == "__main__":
    main()
