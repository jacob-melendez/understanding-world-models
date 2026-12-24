# Stretch goal: the same spectral tests on Cosmos 3 Nano and Mochi 1

**Status:** planned, not started. Facts about models and the cluster were checked on December 24, 2026.

**Question.** In DIAMOND, a 4.4M-parameter Atari world model, fine detail departs from the real video before coarse
layout in two of four games. Does the same happen in open video models with 10–16 billion parameters?

**Deliverable.** Two figures and a short "Beyond Atari" section:

1. Paired test: the order in which bands depart, Cosmos 3 Nano next to DIAMOND.
2. Reference-free test: high-frequency power over time for real video, Cosmos and Mochi.

**Budget.** Roughly 12–19 GPU-hours on Stanford FarmShare (estimate, refined by the pilot).

## What each model can be tested on

| | Cosmos 3 Nano | Mochi 1 preview |
|---|---|---|
| Size | 16B parameters | 10B parameters |
| Input | Text, image or video | Text only |
| Test | **Paired:** continue a real clip and compare with what really happened. Also reference-free, from text | **Reference-free:** compare statistics with real video |
| Real frames it sees | At most 5 (DIAMOND sees 4) | None |
| Clip | 832×480, 93 frames at 24 fps (3.9 s) | 848×480, 85 frames at 30 fps (2.8 s) |
| Video autoencoder (VAE) | 16×16 spatial, 4× temporal compression | 8×8 spatial, 6× temporal compression |
| Weights | [`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano), 35 GB | Official copy withdrawn; see below |

One difference from DIAMOND matters for the conclusion. DIAMOND generates one frame at a time from its own output, so errors
compound. Cosmos and Mochi denoise a whole clip at once. A single clip therefore tests drift with *distance from the real
frames*, not compounding. The chained Cosmos rollouts in Phase 3 test compounding.

## Three things to settle first

### 1. Mochi's official weights are gone
`genmo/mochi-1-preview` was withdrawn from Hugging Face in early December 2026, and Diffusers has since marked `MochiPipeline` as
deprecated on its main branch. Its Apache 2.0 licence permits redistribution. Three independent uploads hold byte-identical
weights, and two of them predate the withdrawal.

- **Use** [`Hallex1/mochi-1-preview`](https://huggingface.co/Hallex1/mochi-1-preview) at the revision in the appendix, and
  check the SHA-256 hashes listed there. Matching hashes show that the copies agree with each other. They can't prove a match with
  the withdrawn original.
- **Pin** `diffusers==0.43.0`, which has both pipelines and predates the deprecation.
- **Fallback:** [`Wan-AI/Wan2.2-TI2V-5B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers). It is
  smaller, but Cosmos 3 Nano uses its VAE, so any difference between those two comes from the generator and not the codec.

### 2. FarmShare's GPU has to be confirmed
The [current FarmShare docs](https://docs.farmshare.stanford.edu/docs/slurm/) describe a `gpu` partition but don't name the card or its time limit.
Search results for an earlier version of the docs list six nodes with four 48 GB L40S cards each. This plan assumes 48 GB. Check on the first login:

```bash
sinfo -p gpu -o "%P %N %G %l %D %t"
```

```bash
scontrol show partition gpu; sacctmgr show qos gpu format=name,maxwall,maxtrespu%40,maxjobspu
```

48 GB is enough without quantization, but not with much to spare. One
[published L40S run](https://dev.classmethod.jp/articles/nvidia-cosmos-3-nano-aws-l40s-g6e-xlarge/) of Cosmos 3 Nano reportedly
peaked at 43.7 GB and took 102 s (704×1280, 45 frames, 30 steps); we saw this only in a search summary.

| Technique | Changes the numbers? | Use it? |
|---|---|---|
| CPU offloading | No. It only moves weights | Yes, if memory runs out |
| FP8 or 4-bit quantization | Yes | Never |
| VAE tiling | Can leave seams at tile edges | Only if the decode fails, and then in the VAE control too |
| bf16 VAE decode | Rounding is about as coarse as 8-bit pixels | Avoid: decode in fp32 |

### 3. FarmShare's rules
- It is for coursework and **unsponsored** research. If this work moves into a lab with grant funding, it has to move to Sherlock or Marlowe.
- It must not hold personally identifiable information, so the clips can't show recognisable people or licence plates. That
  also avoids a measurement problem: the Cosmos safety filter pixelates faces, which would corrupt the spectrum.

## Design

### Real clips
Record **20 scenes, two takes each, 20 s per take**. Suggested mix: hands moving objects, rolling or falling objects, a street
from a distance, water or leaves, a slow camera pan.

- **Two takes** give the chance level. In DIAMOND it was the error between two real episodes of the same game; here it is the
  error between two takes of the same scene.
- **20 s** covers the 15 s chained rollouts.
- **Your own new recordings** can't be in the training data. Cosmos's covers 2024–2026.
- **Settings:** 4K at 24 fps, highest bitrate (ProRes if available), exposure and focus locked, tripod for at least half the scenes.
- **Why 4K:** phone video is compressed, which damages the high band. Averaging down to 480 lines removes most of that.

After resizing, save raw `uint8` frames as `.npy` and never re-encode to MP4.

### Frequency bands
Take the central 448×448 crop of every frame. Averaging 7×7 blocks turns it into exactly the 64×64 size used for DIAMOND.
Count frequency in cycles per crop, so a band means the same thing at both sizes:

| Band | Cycles per crop | 64×64 | 448×448 |
|---|---|---|---|
| Low, mid, high | 1–5, 6–15, 16–32 | Yes, comparable with DIAMOND | Yes |
| Fine | 33–224 | – | Yes, new |

### Controls
"High band first" on its own proves little. By the shift theorem, **any** misplaced object decorrelates the high band first,
even in a perfectly sharp video. A model that imagines a different but realistic future would show the same order. Four controls
separate the explanations:

| Control | How | What it isolates |
|---|---|---|
| Codec | Encode and decode the real clips with each model's VAE | Detail lost to compression, not generation |
| Shift | Compare a real clip with itself a few frames later | The band order that motion alone produces |
| Seed | Compare two Cosmos continuations of the same clip | The band order between two plausible futures |
| Chance | Compare the two takes of a scene | How different unrelated real video is |

The codec control replaces the idea of reading compression loss off the first generated frame, which mixes both effects.

### Outcomes, fixed in advance
The test statistic is the slope over time of each clip's log power ratio, generated to codec-control, in the high and fine
bands. Use a Wilcoxon signed-rank test over the 20 scenes, averaging seeds within a scene first so that seeds don't inflate the sample.

| Correlation departs first in | High-band power over time | Conclusion |
|---|---|---|
| High band | Falls | Detail is being lost, as in DIAMOND's Breakout and Boxing |
| High band | Holds, and the order matches the shift and seed controls | Objects are elsewhere. **Not** evidence of a failing model |
| Low band, or all at once | Either | DIAMOND's order doesn't carry over |

Report the band order, not absolute step counts. The futures aren't action-matched, so counts aren't comparable with DIAMOND's.

**Early warning (RQ2).** Hand-label the first visible break in each Cosmos continuation with the existing labelling page, then
test whether spectral drift warns before MSE. If fewer than 10 clips break, describe the result without a test.

**Temporal spectrum.** Compare in Hz, because the frame rates differ (DIAMOND 15, Cosmos 24, Mochi 30). Resample the real clips to each
model's rate. Also look for peaks at 1/4 of the frame rate (Cosmos) and 1/6 (Mochi), where temporal upsampling in the VAE could leave them.

## Phases

### Phase 0: access and data (no GPU)
- [ ] Log in to `login.farmshare.stanford.edu` and run the GPU checks above.
- [ ] On Hugging Face, accept the terms of [`nvidia/Cosmos-1.0-Guardrail`](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail)
  (gated), and create a read token.
- [ ] Record the 40 takes and copy them to scratch through `dtn.farmshare.stanford.edu`.
- [ ] Write one text prompt per scene. Cosmos expects long, structured JSON captions, so expand each prompt into its format and
  give Mochi a plain-text version with the same content.
- [ ] Build the environment and download the weights (commands in the appendix).

### Phase 1: code, tested on a laptop
| File | Purpose |
|---|---|
| `spectral_forensics/spectra.py` | Let band edges and maximum radius depend on frame size. The 64×64 results must not change |
| `spectral_forensics/video_io.py` | Load, crop and resize clips |
| `scripts/10_prepare_clips.py` | Real takes to `.npy`, plus the shift control |
| `scripts/11_generate_cosmos.py` | Continuations, text-to-video, chained rollouts |
| `scripts/12_generate_mochi.py` | Three separate stages: encode text, denoise and save latents, decode |
| `scripts/13_vae_roundtrip.py` | Codec control |
| `scripts/14_video_metrics.py` | Paired and reference-free metrics |
| `scripts/15_figures_video.py` | The two figures |
| `slurm/*.sbatch` | One job array per generation script |

Saving Mochi's latents means a failed or changed decode never repeats the expensive step. Every generation script skips
finished clips, so a killed job can simply be resubmitted.

**Gate:** the existing tests pass, and the new code reproduces a known blur and a known shift on synthetic 448×448 clips.

### Phase 2: pilot (about 2 GPU-hours)
One scene through every script. Record peak memory and seconds per clip, then update the budget.

**Gate, before the full run:**
- [ ] Peak memory fits without quantization.
- [ ] The first 5 frames of the Cosmos output match the real clip up to codec loss, so the two videos are aligned.
- [ ] No faces were pixelated and no seams show in the mean 2D spectrum.
- [ ] fp32 and bf16 Mochi decodes compared, if fp32 doesn't fit.

### Phase 3: full generation
| Run | Clips | GPU-hours (estimate) |
|---|---|---|
| Cosmos continuations | 20 scenes × 3 seeds | 2–3 |
| Cosmos chained rollouts: feed back the last 5 frames, 4 chunks, 15 s | 20 × 3 more chunks | 2–3 |
| Cosmos text-to-video | 20 | 1 |
| Mochi text-to-video | 20 | 2–5 |
| Codec controls, both VAEs | 80 | 1 |
| Pilot and reruns | – | 4–6 |

The Cosmos figures scale up the published L40S run. Mochi's is a guess until the pilot. If time runs short, cut the chained
rollouts first, then go from 3 seeds to 2. The seed control needs 2.

### Phase 4: analysis and write-up (CPU)
- [ ] Copy the frames you need off scratch, which deletes files not modified for 90 days.
- [ ] Compute metrics, label breaks, make the two figures.
- [ ] Commit the small results to `results/video/`. Keep raw frames out of git.
- [ ] Write "Beyond Atari", including whichever outcome in the table above occurred.

## Risks
| Risk | Response |
|---|---|
| The GPU has less than 48 GB | CPU offloading; then fewer frames. Never quantize |
| Long GPU queue | Short one-clip array tasks, which Slurm can fit into gaps |
| Mochi mirror disappears or fails its hashes | Switch to Wan 2.2 5B |
| Cosmos ignores the clip and drifts at once | Report it; the seed control shows whether this is ordinary uncertainty |
| 20 scenes are too few | Report effect sizes with confidence intervals, and don't read a null result as "no effect" |

## Appendix: commands

**Environment** (login node; home has a 50 GB quota, so weights go to scratch):

```bash
export WORK=/scratch/users/$USER/spectral HF_HOME=/scratch/users/$USER/hf && mkdir -p "$WORK" "$HF_HOME"
```

```bash
uv venv --python 3.12 "$WORK/venv" && source "$WORK/venv/bin/activate"
```

```bash
uv pip install torch torchvision "diffusers==0.43.0" "transformers>=5" accelerate sentencepiece "cosmos-guardrail==0.3.2" -e .
```

**Weights** (76 GB in total; the filter skips the parts of the Mochi repository that this plan doesn't use):

```bash
hf auth login
```

```bash
hf download nvidia/Cosmos3-Nano --revision 2cb71cf6eccc2a8146b1fe1de958835cdb6266d1
```

```bash
hf download Hallex1/mochi-1-preview --revision 8dafe6dbcc5fde079e07bfd815de8919e2eb224a \
  --include "*.json" "tokenizer/*" "scheduler/*" "text_encoder/*-of-00004.safetensors" "transformer/*bf16*" "vae/diffusion_pytorch_model.safetensors"
```

**Job array** (template; run `mkdir -p logs` first; set the time limit from the pilot and the checks above):

```bash
#!/bin/bash
#SBATCH --job-name=cosmos-v2v
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-19%4
#SBATCH --output=logs/%x-%A_%a.out
export WORK=/scratch/users/$USER/spectral HF_HOME=/scratch/users/$USER/hf
source "$WORK/venv/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/11_generate_cosmos.py --mode continue --scene "$SLURM_ARRAY_TASK_ID" --seeds 0 1 2 --out "$WORK/gen"
```

**Generation settings**

| | Cosmos 3 Nano | Mochi 1 |
|---|---|---|
| Steps, guidance | 35, 6.0, `flow_shift=10` | 64, 4.5 |
| Conditioning | `condition_frame_indexes_vision=[0, 1]`, `condition_video_keep="first"` | – |
| Precision | bf16, the only one NVIDIA tested | bf16 transformer, fp32 text encoder and VAE, as in Genmo's code |

**Mochi SHA-256**, identical in `Hallex1`, `caralhox` and `mojealterego`:

```
29f767d34af7bfba3a216def2d1a45c23f0a71ce69ead170af92328e0605eb1a  transformer/diffusion_pytorch_model.bf16-00001-of-00003.safetensors
fd0c821a4ed49847f30f4baed76136b5f0e3077d95538469e196ecca50259713  transformer/diffusion_pytorch_model.bf16-00002-of-00003.safetensors
e94bb39dec286bafcd626252a2e26f00ea36a900bd813bf8b0e3cc17493a49db  transformer/diffusion_pytorch_model.bf16-00003-of-00003.safetensors
7a68b2c8c080696a10109612a649bc69330991ecfea65930ccfdfbdb011f2686  text_encoder/model-00001-of-00004.safetensors
b8ed6556d7507e38af5b428c605fb2a6f2bdb7e80bd481308b865f7a40c551ca  text_encoder/model-00002-of-00004.safetensors
c831635f83041f83faf0024b39c6ecb21b45d70dd38a63ea5bac6c7c6e5e558c  text_encoder/model-00003-of-00004.safetensors
02a5f2d69205be92ad48fe5d712d38c2ff55627969116aeffc58bd75a28da468  text_encoder/model-00004-of-00004.safetensors
0d74f617ddcaa1b4a53884581d8d21b6836761f6175b20e3df177d4a12ed77df  vae/diffusion_pytorch_model.safetensors
```

## Sources
[Cosmos 3 Nano model card](https://huggingface.co/nvidia/Cosmos3-Nano) ·
[Cosmos 3 in Diffusers](https://huggingface.co/docs/diffusers/en/api/pipelines/cosmos3) ·
[Mochi in Diffusers](https://github.com/huggingface/diffusers/blob/v0.43.0/docs/source/en/api/pipelines/mochi.md) ·
[Mochi deprecation](https://github.com/huggingface/diffusers/pull/15522) ·
[FarmShare docs](https://docs.farmshare.stanford.edu/)
