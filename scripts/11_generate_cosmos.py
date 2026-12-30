#!/usr/bin/env python
"""Cosmos 3 Nano clips (832×480, 24 fps). Needs a GPU and the environment from slurm/setup.sh.

  --mode continue   first 5 real frames of take A → 93 frames          gen/cosmos_continue/{scene}_s{seed}.npy
  --mode text       text prompt only → 93 frames                       gen/cosmos_text/{scene}_s{seed}.npy
  --mode chain      the last 5 generated frames start the next chunk   gen/cosmos_chain/{scene}_s{seed}.npy
                    4 chunks → 5 + 4·88 = 357 frames; the first chunk is the "continue" clip with the same seed

Prompts are JSON files in Cosmos's caption format, prompts/{scene}.json next to scenes.csv. The transformer runs in bf16, the
only precision NVIDIA tested, and the VAE in fp32, because bf16 rounds pixel values about as coarsely as 8 bits do. The
safety filter stays on. It pixelates faces, so a clip it changes is saved with "filter_changed": true and left out of the
analysis. Finished clips are skipped, so a killed job can simply be submitted again.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spectral_forensics import video_gen as vg
from spectral_forensics import video_io as vio

CTX = 5  # real frames given to the model: latent frames 0 and 1
FPS = 24


def load_pipeline(device: str, offload: bool):
    import torch
    from diffusers import AutoencoderKLWan, Cosmos3OmniPipeline, UniPCMultistepScheduler

    kw = dict(revision=vg.COSMOS_REV, local_files_only=True)
    vae = AutoencoderKLWan.from_pretrained(vg.COSMOS_REPO, subfolder="vae", dtype=torch.float32, **kw)
    pipe = Cosmos3OmniPipeline.from_pretrained(vg.COSMOS_REPO, vae=vae, sound_tokenizer=None, dtype=torch.bfloat16, **kw)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=10.0, use_karras_sigmas=False)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


def negative_prompt() -> str:
    from huggingface_hub import hf_hub_download

    # The Diffusers docs name a second file for image and video input, but this repository has only this one, and its
    # model card uses it for both.
    path = hf_hub_download(vg.COSMOS_REPO, "assets/negative_prompt.json", revision=vg.COSMOS_REV, local_files_only=True)
    return json.dumps(json.loads(Path(path).read_text()))


class FilterWatch:
    """Wraps the pipeline's safety filter to notice whether it changed any pixel."""

    def __init__(self, pipe):
        self.changed = False
        if pipe.safety_checker is None:
            raise RuntimeError("the safety filter is missing; install cosmos-guardrail")
        check = pipe.safety_checker.check_video_safety

        def watched(frames, *args, **kwargs):
            before = np.array(frames, copy=True)
            out = check(frames, *args, **kwargs)
            self.changed = out is None or not np.array_equal(before, np.asarray(out))
            return out

        pipe.safety_checker.check_video_safety = watched


def generate(pipe, watch, a, prompt: str, negative: str, seed: int, context: np.ndarray | None):
    """One clip of a.num_frames frames. context: uint8 [5, H, W, 3] real or generated frames, or None for text only."""
    import torch
    from PIL import Image

    if pipe.vae.dtype != torch.float32:
        raise RuntimeError(f"the VAE is in {pipe.vae.dtype}, expected fp32")
    kw = {}
    if context is not None:
        if context.shape != (CTX, a.height, a.width, 3):
            raise ValueError(f"context has shape {context.shape}")
        kw = dict(video=[Image.fromarray(np.asarray(f)) for f in context], condition_frame_indexes_vision=[0, 1],
                  condition_video_keep="first")
    meta = dict(kind="generated", model=vg.COSMOS_REPO, revision=vg.COSMOS_REV, fps=FPS, seed=seed, steps=a.steps, guidance=6.0,
                context=0 if context is None else CTX)
    watch.changed = False
    with vg.Run(a.device, **meta) as run:
        out = pipe(prompt=prompt, negative_prompt=negative, num_frames=a.num_frames, height=a.height, width=a.width,
                   fps=float(FPS), num_inference_steps=a.steps, guidance_scale=6.0,
                   generator=torch.Generator(a.device).manual_seed(seed), output_type="pil", **kw)
    frames = vg.to_uint8(out.video)
    if frames.shape != (a.num_frames, a.height, a.width, 3):
        raise RuntimeError(f"unexpected output shape {frames.shape}")
    run.meta["filter_changed"] = bool(watch.changed)
    return frames, run.meta


def chunk_seed(seed: int, chunk: int) -> int:
    """A different seed for each chunk; chunk 0 uses the seed itself, so that it equals the "continue" clip."""
    return seed + 1000 * chunk


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["continue", "text", "chain"], required=True)
    ap.add_argument("--scenes", type=Path, required=True, help="scenes.csv; prompts/ sits next to it")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--scene", type=int, default=None, help="row number in scenes.csv (default: all)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--num-frames", type=int, default=93)
    ap.add_argument("--height", type=int, default=vio.HEIGHT)
    ap.add_argument("--width", type=int, default=vio.COSMOS_WIDTH)
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--offload", action="store_true", help="keep idle parts in system memory; slower, same numbers")
    a = ap.parse_args(argv)
    if (a.num_frames - 1) % 4:
        ap.error("--num-frames must be 4k + 1")

    scenes = vg.pick_scenes(list(vio.load_scenes(a.scenes)["scene"]), a.scene)
    out_dir = a.root / "gen" / f"cosmos_{a.mode}"
    todo = [(s, k) for s in scenes for k in a.seeds if not (out_dir / f"{s}_s{k}.npy").exists()]
    if not todo:
        print("nothing to do")
        return
    prompts = {s: json.dumps(json.loads((a.scenes.parent / "prompts" / f"{s}.json").read_text())) for s, _ in todo}
    pipe = load_pipeline(a.device, a.offload)
    watch = FilterWatch(pipe)
    negative = negative_prompt()

    def first_chunk(scene, seed):
        """The "continue" clip, generated if it is not there yet."""
        path = a.root / "gen" / "cosmos_continue" / f"{scene}_s{seed}.npy"
        if not path.exists():
            real = vio.load_clip(a.root / "clips" / f"{scene}_A.npy")
            x = (real.shape[2] - a.width) // 2
            context = np.array(real[:CTX, :a.height, x:x + a.width])
            frames, meta = generate(pipe, watch, a, prompts[scene], negative, seed, context)
            vio.save_clip(path, frames, {**meta, "scene": scene, "mode": "continue"})
        return path

    for scene, seed in todo:
        path = out_dir / f"{scene}_s{seed}.npy"
        if a.mode == "continue":
            first_chunk(scene, seed)
        elif a.mode == "text":
            frames, meta = generate(pipe, watch, a, prompts[scene], negative, seed, None)
            vio.save_clip(path, frames, {**meta, "scene": scene, "mode": "text"})
        else:
            parts = [first_chunk(scene, seed)]
            for c in range(1, a.chunks):  # each chunk is saved, so a killed job resumes at the next one
                p = out_dir / "chunks" / f"{scene}_s{seed}_c{c}.npy"
                if not p.exists():
                    context = np.array(vio.load_clip(parts[-1])[-CTX:])
                    frames, meta = generate(pipe, watch, a, prompts[scene], negative, chunk_seed(seed, c), context)
                    vio.save_clip(p, frames, {**meta, "scene": scene, "mode": "chain", "chunk": c})
                parts.append(p)
            metas = [vio.load_meta(p) for p in parts]
            # each later chunk repeats its 5 context frames, so drop them
            video = np.concatenate([vio.load_clip(parts[0])] + [vio.load_clip(p)[CTX:] for p in parts[1:]])
            vio.save_clip(path, video, {**metas[0], "mode": "chain", "chunks": a.chunks,
                                        "chunk_starts": [CTX + c * (a.num_frames - CTX) for c in range(a.chunks)],
                                        "filter_changed": any(m["filter_changed"] for m in metas),
                                        "seconds": round(sum(m["seconds"] for m in metas), 1)})
        m = vio.load_meta(path)
        print(f"{path.name}: {m['seconds']} s, peak {m.get('peak_gb', '?')} GB"
              + (", CHANGED BY THE SAFETY FILTER" if m["filter_changed"] else ""), flush=True)


if __name__ == "__main__":
    main()
