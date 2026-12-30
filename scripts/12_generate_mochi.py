#!/usr/bin/env python
"""Mochi 1 preview text-to-video clips (848×480, 30 fps, 85 frames), in three stages. Needs a GPU.

  --stage encode    prompts → latents/mochi_text/{scene}.prompt.pt        fp32 text encoder
  --stage denoise   → latents/mochi_text/{scene}_s{seed}.pt               bf16 transformer, fp32 latents
  --stage decode    → gen/mochi_text/{scene}_s{seed}.npy                  fp32 VAE

Only one part of the model is in memory at a time, and a failed or changed decode never repeats the denoising. The precision
of each part follows Genmo's own code. Prompts are the plain-text "prompt" column of scenes.csv. The model files are checked
against the SHA-256 list in spectral_forensics/video_gen.py. Finished files are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from spectral_forensics import video_gen as vg
from spectral_forensics import video_io as vio

FPS = 30


def load_pipeline(stage: str):
    """The Mochi pipeline with only the part that this stage needs."""
    import torch
    from diffusers import MochiPipeline, MochiTransformer3DModel

    snap = vg.verify_mochi({"encode": "text_encoder", "denoise": "transformer"}[stage])
    if stage == "encode":
        return MochiPipeline.from_pretrained(snap, transformer=None, vae=None, dtype=torch.float32,
                                             force_zeros_for_empty_prompt=True)
    transformer = MochiTransformer3DModel.from_pretrained(snap, subfolder="transformer", variant="bf16", dtype=torch.bfloat16)
    return MochiPipeline.from_pretrained(snap, transformer=transformer, text_encoder=None, tokenizer=None, vae=None)


def load_vae(dtype: str):
    import torch
    from diffusers import AutoencoderKLMochi

    return AutoencoderKLMochi.from_pretrained(vg.verify_mochi("vae"), subfolder="vae", dtype=getattr(torch, dtype))


def save_tensors(path: Path, obj: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    vio.write_atomic(path, lambda f: torch.save(obj, f))


def denormalise(z, config):
    """Latents as the transformer sees them → latents as the VAE decoder expects them."""
    import torch

    mean = torch.tensor(config.latents_mean, dtype=z.dtype, device=z.device).view(1, -1, 1, 1, 1)
    std = torch.tensor(config.latents_std, dtype=z.dtype, device=z.device).view(1, -1, 1, 1, 1)
    return z * std / config.scaling_factor + mean


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["encode", "denoise", "decode"], required=True)
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--scene", type=int, default=None, help="row number in scenes.csv (default: all)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--num-frames", type=int, default=85)
    ap.add_argument("--height", type=int, default=vio.HEIGHT)
    ap.add_argument("--width", type=int, default=vio.WIDTH)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vae-dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--tiling", action="store_true", help="decode in tiles; only if memory runs out (can leave seams)")
    a = ap.parse_args(argv)
    if (a.num_frames - 1) % 6:
        ap.error("--num-frames must be 6k + 1")
    import torch

    torch.set_grad_enabled(False)
    df = vio.load_scenes(a.scenes).set_index("scene")
    scenes = vg.pick_scenes(list(df.index), a.scene)
    lat, gen = a.root / "latents" / "mochi_text", a.root / "gen" / "mochi_text"
    jobs = [(s, k) for s in scenes for k in a.seeds]

    if a.stage == "encode":
        todo = [s for s in scenes if not (lat / f"{s}.prompt.pt").exists()]
        pipe = load_pipeline("encode").to(a.device) if todo else None
        for s in todo:
            names = ("prompt_embeds", "prompt_attention_mask", "negative_prompt_embeds", "negative_prompt_attention_mask")
            out = pipe.encode_prompt(prompt=df.loc[s, "prompt"], negative_prompt="", device=a.device)
            save_tensors(lat / f"{s}.prompt.pt", {n: t.cpu() for n, t in zip(names, out)})
            print(f"{s}: prompt encoded", flush=True)

    elif a.stage == "denoise":
        todo = [(s, k) for s, k in jobs if not (lat / f"{s}_s{k}.pt").exists()]
        pipe = load_pipeline("denoise").to(a.device) if todo else None
        for s, k in todo:
            emb = {n: t.to(a.device) for n, t in torch.load(lat / f"{s}.prompt.pt").items()}
            meta = dict(kind="generated", model=vg.MOCHI_REPO, revision=vg.MOCHI_REV, fps=FPS, seed=k, steps=a.steps,
                        guidance=4.5, scene=s, mode="text", context=0)
            # autocast plus fp32 embeddings keeps the latents in fp32 between steps
            with vg.Run(a.device, **meta) as run, torch.autocast(torch.device(a.device).type, torch.bfloat16):
                z = pipe(**emb, height=a.height, width=a.width, num_frames=a.num_frames, num_inference_steps=a.steps,
                         guidance_scale=4.5, generator=torch.Generator(a.device).manual_seed(k), output_type="latent",
                         return_dict=False)[0]
            if z.dtype != torch.float32:
                raise RuntimeError(f"latents came back in {z.dtype}, expected fp32")
            save_tensors(lat / f"{s}_s{k}.pt", {"latents": z.cpu(), "meta": run.meta})
            print(f"{s} seed {k}: denoised in {run.meta['seconds']} s, peak {run.meta.get('peak_gb', '?')} GB", flush=True)

    else:
        from diffusers.video_processor import VideoProcessor

        todo = [(s, k) for s, k in jobs if not (gen / f"{s}_s{k}.npy").exists()]
        vae = load_vae(a.vae_dtype).to(a.device) if todo else None
        if vae is not None and a.tiling:
            vae.enable_tiling()
        for s, k in todo:
            saved = torch.load(lat / f"{s}_s{k}.pt")
            with vg.Run(a.device) as run:
                z = denormalise(saved["latents"].to(a.device), vae.config).to(vae.dtype)
                video = vae.decode(z, return_dict=False)[0].float()
                frames = vg.to_uint8(VideoProcessor(vae_scale_factor=8).postprocess_video(video, output_type="pil")[0])
            meta = {**saved["meta"], "vae_dtype": a.vae_dtype, "tiling": a.tiling, "filter_changed": False,
                    "decode_seconds": run.meta["seconds"], "decode_peak_gb": run.meta.get("peak_gb")}
            vio.save_clip(gen / f"{s}_s{k}.npy", frames, meta)
            print(f"{s}_s{k}.npy: {frames.shape}, decoded in {run.meta['seconds']} s", flush=True)
    if not todo:
        print("nothing to do")


if __name__ == "__main__":
    main()
