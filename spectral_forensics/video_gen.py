"""Shared by the generation scripts 11–13: model versions, file checks, run records. torch is imported lazily."""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
from importlib import metadata
from pathlib import Path

import numpy as np

COSMOS_REPO = "nvidia/Cosmos3-Nano"
COSMOS_REV = "2cb71cf6eccc2a8146b1fe1de958835cdb6266d1"
# The official Mochi repository was withdrawn in December 2026. This is one of three byte-identical copies.
MOCHI_REPO = "Hallex1/mochi-1-preview"
MOCHI_REV = "8dafe6dbcc5fde079e07bfd815de8919e2eb224a"
MOCHI_SHA256 = {
    "transformer/diffusion_pytorch_model.bf16-00001-of-00003.safetensors":
        "29f767d34af7bfba3a216def2d1a45c23f0a71ce69ead170af92328e0605eb1a",
    "transformer/diffusion_pytorch_model.bf16-00002-of-00003.safetensors":
        "fd0c821a4ed49847f30f4baed76136b5f0e3077d95538469e196ecca50259713",
    "transformer/diffusion_pytorch_model.bf16-00003-of-00003.safetensors":
        "e94bb39dec286bafcd626252a2e26f00ea36a900bd813bf8b0e3cc17493a49db",
    "text_encoder/model-00001-of-00004.safetensors": "7a68b2c8c080696a10109612a649bc69330991ecfea65930ccfdfbdb011f2686",
    "text_encoder/model-00002-of-00004.safetensors": "b8ed6556d7507e38af5b428c605fb2a6f2bdb7e80bd481308b865f7a40c551ca",
    "text_encoder/model-00003-of-00004.safetensors": "c831635f83041f83faf0024b39c6ecb21b45d70dd38a63ea5bac6c7c6e5e558c",
    "text_encoder/model-00004-of-00004.safetensors": "02a5f2d69205be92ad48fe5d712d38c2ff55627969116aeffc58bd75a28da468",
    "vae/diffusion_pytorch_model.safetensors": "0d74f617ddcaa1b4a53884581d8d21b6836761f6175b20e3df177d4a12ed77df",
}

# The parts of the Mochi repository that the scripts use (41 of its 134 GB).
MOCHI_FILES = [*MOCHI_SHA256, "model_index.json", "*/config.json", "scheduler/*", "tokenizer/*",
               "transformer/diffusion_pytorch_model.safetensors.index.bf16.json", "text_encoder/model.safetensors.index.json"]


def download() -> None:
    """Fetch both models and the safety filter into the Hugging Face cache (HF_HOME), and check Mochi's hashes.
    Used by slurm/setup.sh."""
    from huggingface_hub import auth_check, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    gated = "nvidia/Cosmos-1.0-Guardrail"
    try:
        auth_check(gated)
    except HfHubHTTPError as e:
        raise SystemExit(f"No access to {gated}: accept its terms at https://huggingface.co/{gated} with the account you logged "
                         f"in with, then run this again.\n({type(e).__name__}: {str(e).splitlines()[0]})") from None
    from cosmos_guardrail import CosmosSafetyChecker

    CosmosSafetyChecker()  # downloads its own models
    print(snapshot_download(COSMOS_REPO, revision=COSMOS_REV))
    print(snapshot_download(MOCHI_REPO, revision=MOCHI_REV, allow_patterns=MOCHI_FILES))
    for part in ("transformer", "text_encoder", "vae"):
        verify_mochi(part)
        print(f"Mochi {part}: SHA-256 correct")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def verify_mochi(part: str) -> Path:
    """Local snapshot of the Mochi files, after checking the hashes of ``part`` ("transformer", "text_encoder", "vae").

    A passed check is remembered in a small marker file next to the snapshot, so that jobs do not re-hash 20 GB each.
    Never downloads: :func:`download` does that.
    """
    from huggingface_hub import snapshot_download

    want = {f: h for f, h in MOCHI_SHA256.items() if f.startswith(part + "/")}
    # without allow_patterns, an intentionally partial download counts as incomplete and raises
    snap = Path(snapshot_download(MOCHI_REPO, revision=MOCHI_REV, allow_patterns=[*want, f"{part}/config.json"],
                                  local_files_only=True))
    marker = snap.parent.parent / f".verified-{MOCHI_REV[:12]}-{part}.json"
    state = {f: [(snap / f).resolve().stat().st_size, (snap / f).resolve().stat().st_mtime_ns] for f in want}
    if marker.exists() and json.loads(marker.read_text()) == state:
        return snap
    for f, h in want.items():
        got = sha256(snap / f)
        if got != h:
            raise RuntimeError(f"{f} has SHA-256 {got}, expected {h}. Do not use this copy.")
    marker.write_text(json.dumps(state))
    return snap


@contextlib.contextmanager
def _streaming(module):
    """Inside this context, calling ``module`` on consecutive pieces of a video gives the same result as one call on all of it.

    Every causal convolution remembers the last frames it saw and uses them as the padding of the next piece. Diffusers'
    own frame-wise mode isn't used because it also changes the padding at the picture's edges.
    """
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_cogvideox import CogVideoXCausalConv3d

    convs = [m for m in module.modules() if isinstance(m, CogVideoXCausalConv3d)]
    if any(m.pad_mode != "replicate" or m.conv.stride[0] != 1 for m in convs):
        raise RuntimeError("only causal convolutions with replicate padding and no temporal stride can be streamed")

    def streamed(m):
        last = None

        def forward(x, conv_cache=None):
            nonlocal last
            if m.time_pad:
                before = x[:, :, :1].expand(-1, -1, m.time_pad, -1, -1) if last is None else last
                x = torch.cat([before, x], dim=2)
                last = x[:, :, -m.time_pad:].clone()
            pad = (m.width_pad, m.width_pad, m.height_pad, m.height_pad, 0, 0)
            return m.conv(torch.nn.functional.pad(x, pad, mode="replicate")), None

        return forward

    for m in convs:
        m.forward = streamed(m)
    try:
        yield
    finally:
        for m in convs:
            del m.forward  # back to the class's own method


def mochi_decode(vae, z, latent_frames: int = 2):
    """Same as vae.decode(z), up to rounding, in a fraction of the memory: a few latent frames at a time.

    Possible because Mochi's decoder is causal and has no attention. z: [1, 12, T, h, w] → [1, 3, 6(T-1)+1, 8h, 8w].
    """
    import torch

    with _streaming(vae.decoder):
        x = torch.cat([vae.decoder(piece)[0] for piece in z.split(latent_frames, dim=2)], dim=2)
    return x[:, :, vae.temporal_compression_ratio - 1:]


def _attend_by_rows(norm, attn, h, rows: int = 12):
    """h + attn(norm(h)), in place. Mochi's attention runs over time at each pixel separately, so rows can take turns."""
    x = norm(h)
    for r in range(0, h.shape[3], rows):
        part = x[:, :, :, r:r + rows].permute(0, 3, 4, 2, 1)  # [B, rows, W, T, C]
        h[:, :, :, r:r + rows] += attn(part.flatten(0, 2).contiguous()).view(part.shape).permute(0, 4, 3, 1, 2)
    return h


def mochi_encode(vae, x, frames: int = 12):
    """Same as vae.encode(x).latent_dist.mode(), up to rounding, with much less memory.

    The encoder attends over all frames, so it can't be streamed as a whole. But only its first two blocks are large. Their
    convolutions are streamed a few frames at a time, and their attention takes a few rows at a time.
    """
    import torch

    enc = vae.encoder
    first, down = enc.block_in, enc.down_blocks[0]
    if any(a is not None for a in first.attentions):
        raise RuntimeError("the first encoder block has attention, so it can't be streamed")

    def stream(layers, h):
        with contextlib.ExitStack() as stack:
            for m in layers:
                stack.enter_context(_streaming(m))
            pieces = []
            for piece in h.split(frames, dim=2):
                if h is x:
                    piece = enc.proj_in(enc.fourier_features(piece).permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
                for m in layers:
                    piece = m(piece)[0]
                pieces.append(piece)
            return torch.cat(pieces, dim=2)

    h = stream([first, down.conv_in], x)
    for resnet, norm, attn in zip(down.resnets, down.norms, down.attentions):
        h = stream([resnet], h)
        if attn is not None:
            h = _attend_by_rows(norm, attn, h)
    for block in enc.down_blocks[1:]:
        h = block(h)[0]
    h = enc.nonlinearity(enc.norm_out(enc.block_out(h)[0]))
    return enc.proj_out(h.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3).chunk(2, dim=1)[0]


def to_uint8(video) -> np.ndarray:
    """A pipeline's list of PIL images → uint8 [T, H, W, 3]."""
    return np.stack([np.asarray(f.convert("RGB")) for f in video])


class Run:
    """Times a generation and records what is needed to reproduce it::

        with Run(device, model=..., seed=...) as run:
            frames = ...
        save_clip(path, frames, run.meta)
    """

    def __init__(self, device: str, **meta):
        self.device, self.meta = device, dict(meta)

    def __enter__(self):
        import torch

        self._cuda = str(self.device).startswith("cuda")
        if self._cuda:
            torch.cuda.reset_peak_memory_stats()
        self._t = time.time()
        return self

    def __exit__(self, *exc):
        import torch

        if self._cuda:
            torch.cuda.synchronize()
            self.meta.update(gpu=torch.cuda.get_device_name(),
                             peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                             peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2))
        versions = {p: metadata.version(p) for p in ("torch", "diffusers", "transformers")}
        self.meta.update(seconds=round(time.time() - self._t, 1), versions=versions)
        return False


def pick_scenes(names: list[str], index: int | None) -> list[str]:
    """All scenes, or the one a Slurm array task asks for."""
    if index is None:
        return names
    if not 0 <= index < len(names):
        raise SystemExit(f"--scene {index} is out of range: there are {len(names)} scenes")
    return [names[index]]
