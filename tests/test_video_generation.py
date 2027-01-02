"""Scripts 11–13 end to end on a CPU, with tiny random-weight models built like Diffusers' own tests.

Run in the video environment: .venv-video/bin/python -m pytest tests/test_video_generation.py
The real VAEs are tested too if their weights are in the Hugging Face cache (HF_HOME).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "Cosmos3OmniPipeline") or not hasattr(diffusers, "MochiPipeline"):
    pytest.skip("needs diffusers 0.43", allow_module_level=True)

from spectral_forensics import video_gen as vg  # noqa: E402
from spectral_forensics import video_io as vio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["alpha", "beta"]


def script(name):
    spec = importlib.util.spec_from_file_location(name[:-3], ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def workspace(tmp_path):
    takes = tmp_path / "takes"
    (takes / "prompts").mkdir(parents=True)
    rows = [",".join(vio.SCENE_COLUMNS)] + [f"{s},a.mov,b.mov,0,0,a {s} moves" for s in SCENES]
    (takes / "scenes.csv").write_text("\n".join(rows) + "\n")
    rng = np.random.default_rng(0)
    for s in SCENES:
        (takes / "prompts" / f"{s}.json").write_text(json.dumps({"description": s}))
        vio.save_clip(tmp_path / "root" / "clips" / f"{s}_A.npy", rng.integers(0, 256, (30, 32, 48, 3), dtype=np.uint8))
    return ["--scenes", str(takes / "scenes.csv"), "--root", str(tmp_path / "root"), "--device", "cpu"], tmp_path / "root"


# ------------------------------------------------------------------------------------------------------- Cosmos
class FakeFilter:
    """Stands in for the safety filter, which needs gated weights. ``edit`` imitates a pixelated face."""

    edit = False

    def check_video_safety(self, frames):
        out = frames.copy()
        if self.edit:
            out[:, :4, :4] = 0
        return out


@pytest.fixture
def cosmos(monkeypatch):
    from diffusers import AutoencoderKLWan, Cosmos3OmniPipeline, Cosmos3OmniTransformer, UniPCMultistepScheduler
    from transformers import AutoTokenizer

    mod = script("11_generate_cosmos.py")
    calls, filt = [], FakeFilter()

    class Recorder(Cosmos3OmniPipeline):
        def __call__(self, **kw):
            calls.append(kw)
            out = super().__call__(**kw)
            # the real pipeline does this itself, but only with the real filter class
            frames = np.stack([np.asarray(f) for f in out.video])
            out.video = [Image.fromarray(f) for f in self.safety_checker.check_video_safety(frames)]
            return out

    def load(device, offload):
        torch.manual_seed(0)
        tr = Cosmos3OmniTransformer(head_dim=6, hidden_act="relu2", hidden_size=6, intermediate_size=12, latent_channel=16,
                                    latent_patch_size=1, num_attention_heads=1, num_hidden_layers=1, num_key_value_heads=1,
                                    patch_latent_dim=16, qk_norm_for_text=False, rms_norm_eps=1e-5, rope_axes_dim=[1, 1, 1],
                                    vocab_size=151657).to(torch.bfloat16)
        vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                               temperal_downsample=[False, True, True])
        tok = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-cosmos3-modular-pipe", subfolder="text_tokenizer")
        pipe = Recorder(transformer=tr, text_tokenizer=tok, vae=vae, scheduler=UniPCMultistepScheduler(),
                        enable_safety_checker=False)
        object.__setattr__(pipe, "safety_checker", filt)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    monkeypatch.setattr(mod, "load_pipeline", load)
    monkeypatch.setattr(mod, "negative_prompt", lambda: "bad")
    return mod, calls, filt


SMALL = ["--height", "32", "--width", "32", "--steps", "2", "--num-frames", "13"]


def test_cosmos_continue_conditions_on_five_real_frames(cosmos, workspace):
    mod, calls, _ = cosmos
    args, root = workspace
    mod.main(["--mode", "continue", "--seeds", "0", "1", "--scene", "1", *args, *SMALL])
    assert sorted(p.name for p in (root / "gen/cosmos_continue").glob("*.npy")) == ["beta_s0.npy", "beta_s1.npy"]
    real = vio.load_clip(root / "clips/beta_A.npy")[:5, :, 8:40]  # central 32 of 48 columns
    assert len(calls) == 2 and len(calls[0]["video"]) == 5
    np.testing.assert_array_equal(np.stack([np.asarray(f) for f in calls[0]["video"]]), real)
    assert calls[0]["condition_frame_indexes_vision"] == [0, 1]
    clip, meta = (f(root / "gen/cosmos_continue/beta_s0.npy") for f in (vio.load_clip, vio.load_meta))
    assert clip.shape == (13, 32, 32, 3)
    assert meta["context"] == 5 and meta["filter_changed"] is False and meta["versions"]["diffusers"]
    mod.main(["--mode", "continue", "--seeds", "0", "1", "--scene", "1", *args, *SMALL])
    assert len(calls) == 2  # finished clips are skipped


def test_cosmos_text_has_no_context(cosmos, workspace):
    mod, calls, _ = cosmos
    args, root = workspace
    mod.main(["--mode", "text", *args, *SMALL])
    assert len(calls) == 2 and "video" not in calls[0]
    assert vio.load_meta(root / "gen/cosmos_text/alpha_s0.npy")["context"] == 0


def test_cosmos_chain_hands_over_and_resumes(cosmos, workspace):
    mod, calls, _ = cosmos
    args, root = workspace
    run = ["--mode", "chain", "--scene", "0", "--chunks", "3", *args, *SMALL]
    mod.main(run)
    out = vio.load_clip(root / "gen/cosmos_chain/alpha_s0.npy")
    assert out.shape[0] == 5 + 3 * 8
    first = vio.load_clip(root / "gen/cosmos_continue/alpha_s0.npy")
    np.testing.assert_array_equal(out[:13], first)
    np.testing.assert_array_equal(np.stack([np.asarray(f) for f in calls[1]["video"]]), first[-5:])
    c1 = vio.load_clip(root / "gen/cosmos_chain/chunks/alpha_s0_c1.npy")
    np.testing.assert_array_equal(np.stack([np.asarray(f) for f in calls[2]["video"]]), c1[-5:])
    assert vio.load_meta(root / "gen/cosmos_chain/alpha_s0.npy")["chunk_starts"] == [5, 13, 21]
    # a job killed before its last chunk redoes only that chunk
    saved = np.array(out)
    for p in ("alpha_s0.npy", "chunks/alpha_s0_c2.npy"):
        (root / "gen/cosmos_chain" / p).unlink()
    n = len(calls)
    mod.main(run)
    assert len(calls) == n + 1
    np.testing.assert_array_equal(vio.load_clip(root / "gen/cosmos_chain/alpha_s0.npy"), saved)


def test_cosmos_flags_clips_the_filter_changed(cosmos, workspace):
    mod, _, filt = cosmos
    args, root = workspace
    filt.edit = True
    mod.main(["--mode", "text", "--scene", "0", *args, *SMALL])
    assert vio.load_meta(root / "gen/cosmos_text/alpha_s0.npy")["filter_changed"] is True


# -------------------------------------------------------------------------------------------------------- Mochi
def test_mochi_three_stages(monkeypatch, workspace):
    from diffusers import AutoencoderKLMochi, FlowMatchEulerDiscreteScheduler, MochiPipeline, MochiTransformer3DModel
    from transformers import AutoConfig, AutoTokenizer, T5EncoderModel

    mod = script("12_generate_mochi.py")
    seen = []

    def load(stage):
        seen.append(stage)
        torch.manual_seed(0)
        parts = dict(transformer=None, text_encoder=None, tokenizer=None, vae=None, scheduler=FlowMatchEulerDiscreteScheduler())
        if stage == "encode":
            name = "hf-internal-testing/tiny-random-t5"
            parts.update(text_encoder=T5EncoderModel(AutoConfig.from_pretrained(name)), tokenizer=AutoTokenizer.from_pretrained(name))
        else:
            tr = MochiTransformer3DModel(patch_size=2, num_attention_heads=2, attention_head_dim=8, num_layers=2,
                                         pooled_projection_dim=16, in_channels=12, qk_norm="rms_norm", text_embed_dim=32,
                                         time_embed_dim=4, activation_fn="swiglu", max_sequence_length=256)
            tr.pos_frequencies.data.zero_()
            parts["transformer"] = tr.to(torch.bfloat16)
        return MochiPipeline(**parts, force_zeros_for_empty_prompt=True)

    def load_vae(dtype):
        torch.manual_seed(0)
        return AutoencoderKLMochi(latent_channels=12, out_channels=3, encoder_block_out_channels=(32,) * 4,
                                  decoder_block_out_channels=(32,) * 4, layers_per_block=(1,) * 5).to(getattr(torch, dtype))

    monkeypatch.setattr(mod, "load_pipeline", load)
    monkeypatch.setattr(mod, "load_vae", load_vae)
    args, root = workspace
    small = ["--height", "32", "--width", "32", "--steps", "2", "--num-frames", "13", *args]
    for stage in ("encode", "denoise", "decode"):
        mod.main(["--stage", stage, *small])
    clip = vio.load_clip(root / "gen/mochi_text/alpha_s0.npy")
    assert clip.shape == (13, 32, 32, 3)
    saved = torch.load(root / "latents/mochi_text/alpha_s0.pt")
    assert saved["latents"].dtype == torch.float32 and saved["latents"].shape[2] == 3
    meta = vio.load_meta(root / "gen/mochi_text/alpha_s0.npy")
    assert meta["fps"] == 30 and meta["vae_dtype"] == "float32" and meta["steps"] == 2
    # decoding again needs no denoising, and is deterministic
    a = np.array(clip)
    (root / "gen/mochi_text/alpha_s0.npy").unlink()
    mod.main(["--stage", "decode", *small])
    np.testing.assert_array_equal(vio.load_clip(root / "gen/mochi_text/alpha_s0.npy"), a)
    assert seen == ["encode", "denoise"]


def test_mochi_denormalise_matches_the_pipeline():
    """Decoding saved latents equals what the pipeline would have decoded itself (same formula as Diffusers)."""
    mod = script("12_generate_mochi.py")
    from diffusers import AutoencoderKLMochi

    cfg = AutoencoderKLMochi(encoder_block_out_channels=(32,) * 4, decoder_block_out_channels=(32,) * 4,
                             layers_per_block=(1,) * 5).config
    z = torch.randn(1, 12, 2, 4, 4)
    m, s = (torch.tensor(v).view(1, 12, 1, 1, 1) for v in (cfg.latents_mean, cfg.latents_std))
    torch.testing.assert_close(mod.denormalise(z, cfg), z * s / cfg.scaling_factor + m)


def test_hash_check_rejects_a_changed_file(monkeypatch, tmp_path):
    f = tmp_path / "snapshots" / "rev" / "vae" / "w.safetensors"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"weights")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(f.parent.parent))
    monkeypatch.setattr(vg, "MOCHI_SHA256", {"vae/w.safetensors": vg.sha256(f)})
    assert vg.verify_mochi("vae") == f.parent.parent
    f.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        vg.verify_mochi("vae")


# ----------------------------------------------------------------------------------------------------- real VAEs
@pytest.mark.parametrize("model,n", [("cosmos", 5), ("mochi", 7)])
def test_real_vae_roundtrip(model, n, workspace):
    """A smooth moving scene survives each real VAE. Small and short, so it runs on a CPU."""
    mod = script("13_vae_roundtrip.py")
    try:
        mod.load_vae(model, "float32")
    except Exception as e:  # weights not in the cache
        pytest.skip(f"{model} VAE not available: {type(e).__name__}")
    args, root = workspace
    yy, xx = np.mgrid[:128, :128] / 128
    clip = np.stack([0.5 + 0.2 * np.sin(2 * np.pi * (3 * xx + t / 40)) + 0.2 * np.cos(2 * np.pi * 2 * yy) for t in range(n)])
    clip = np.repeat((clip * 255).round().astype(np.uint8)[..., None], 3, axis=-1)
    vio.save_clip(root / "clips/alpha_A.npy", clip)
    mod.main(["--model", model, "--scene", "0", "--num-frames", str(n), *args])
    out = vio.load_clip(root / f"codec/{model}/alpha_A.npy")
    err = (out.astype(float) - clip) / 255
    assert 10 * np.log10(1 / np.mean(err ** 2)) > 30  # PSNR in dB


def test_mochi_file_list_covers_what_the_loaders_open():
    """Against the repository's real file list: every shard named by the index files is in the download."""
    from fnmatch import fnmatch

    files = ["model_index.json", "scheduler/scheduler_config.json", "tokenizer/spiece.model", "text_encoder/config.json",
             "text_encoder/model.safetensors.index.json", "transformer/config.json", "vae/config.json",
             "transformer/diffusion_pytorch_model.safetensors.index.bf16.json", *vg.MOCHI_SHA256]
    assert all(any(fnmatch(f, p) for p in vg.MOCHI_FILES) for f in files)
    unused = ["dit.safetensors", "transformer/diffusion_pytorch_model-00001-of-00005.safetensors",
              "text_encoder/model-00001-of-00002.safetensors", "vae/diffusion_pytorch_model.bf16.safetensors"]
    assert not any(fnmatch(f, p) for f in unused for p in vg.MOCHI_FILES)


def test_mochi_vae_in_pieces_equals_the_whole_clip():
    """The pilot ran out of memory on whole clips. Real weights if they are in the cache, random ones otherwise."""
    from diffusers import AutoencoderKLMochi

    torch.manual_seed(0)
    try:
        vae = script("12_generate_mochi.py").load_vae("float32")
    except Exception:
        vae = AutoencoderKLMochi(encoder_block_out_channels=(32,) * 4, decoder_block_out_channels=(32,) * 4, layers_per_block=(1,) * 5)
    yy, xx = torch.meshgrid(torch.arange(32) / 32, torch.arange(40) / 40, indexing="ij")
    x = torch.stack([torch.sin(6 * xx + 5 * yy * c + t / 3) for c in range(1, 4) for t in range(19)]).view(3, 19, 32, 40)[None]
    x = (x + 0.1 * torch.randn_like(x)).clamp(-1, 1)
    with torch.no_grad():
        z = vae.encode(x).latent_dist.mode()
        y = vae.decode(z).sample
        for n in (1, 7):
            torch.testing.assert_close(vg.mochi_encode(vae, x, n), z, atol=2e-4, rtol=0)
        for n in (1, 2):
            torch.testing.assert_close(vg.mochi_decode(vae, z, n), y, atol=2e-4, rtol=0)
        torch.testing.assert_close(vae.decode(z).sample, y, atol=0, rtol=0)  # the VAE is left as it was
        # a stronger check than the tolerance above: pieces that don't know their past do differ
        assert (vg.mochi_decode(vae, z[:, :, 2:], 2)[:, :, 0] - y[:, :, 12]).abs().max() > 1e-2
