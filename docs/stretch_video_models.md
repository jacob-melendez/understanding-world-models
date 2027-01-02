# Stretch goal: the same spectral tests on Cosmos 3 Nano and Mochi 1

**Status:** the code is written and tested without a GPU (Phase 1). Next: record the clips (Phase 0), then the pilot (Phase 2). Facts about models and the cluster were checked on December 24, 2026.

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

### 2. FarmShare's GPU
Checked on the cluster on December 30, 2026: the `gpu` partition has 6 nodes, each with 4 **NVIDIA L40S** cards (46,068 MiB usable, driver
595.112, CUDA 13.2), 64 CPUs and 256 GB. A job can run for 2 days, and one user can hold 4 GPUs, run 4 jobs and have 32 in the
queue. `slurm/check.sh` prints all of this.

That should be enough without quantization, but not with much to spare. One
[published L40S run](https://dev.classmethod.jp/articles/nvidia-cosmos-3-nano-aws-l40s-g6e-xlarge/) of Cosmos 3 Nano reportedly
peaked at 43.7 GB and took 102 s (704×1280, 45 frames, 30 steps); we saw this only in a search summary.

| Technique | Changes the numbers? | Use it? |
|---|---|---|
| CPU offloading | No. It only moves weights | Yes, if memory runs out |
| FP8 or 4-bit quantization | Yes | Never |
| VAE tiling | Can leave seams at tile edges | Never needed |
| Mochi VAE a few frames at a time | No, only rounding. Its convolutions are causal, so each piece can continue from the last | Yes: a whole clip at once ran out of memory in the pilot |
| bf16 VAE decode | Rounding is about as coarse as 8-bit pixels | Avoid: decode in fp32, for both models |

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
- **Turn HDR off.** Phone HDR changes the brightness curve, and with it the spectrum. `10_prepare_clips.py` rejects HDR files.
- **Settings:** landscape, 4K at 24 fps, highest bitrate (ProRes if available), exposure and focus locked, tripod for at least half the scenes.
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
| Speed | Compare a real clip with itself played 25% faster | The band order that motion alone produces |
| Seed | Compare two Cosmos continuations of the same clip | The band order between two plausible futures |
| Chance | Compare the two takes of a scene | How different unrelated real video is |

The speed control starts aligned and drifts apart, like a rollout. A fixed offset would have no moment of departure.

The codec control replaces the idea of reading compression loss off the first generated frame, which mixes both effects.

### Outcomes, fixed in advance
The test statistic is the slope over time of each clip's log power ratio, generated to codec-control, in the high and fine
bands. Use a Wilcoxon signed-rank test over the 20 scenes, averaging seeds within a scene first so that seeds don't inflate the sample.
Detail counts as lost if either band falls by at least 0.1 log2 units (7%) over the clip with p < 0.025, since two bands are tested.

| Correlation departs first in | High-band power over time | Conclusion |
|---|---|---|
| High band | Falls | Detail is being lost, as in DIAMOND's Breakout and Boxing |
| High band | Holds, and the order matches the speed and seed controls | Objects are elsewhere. **Not** evidence of a failing model |
| Low band, or all at once | Either | DIAMOND's order doesn't carry over |

Report the band order, not absolute step counts. The futures aren't action-matched, so counts aren't comparable with DIAMOND's.

**Early warning (RQ2).** Hand-label the first visible break in each Cosmos continuation with the existing labelling page, then
test whether spectral drift warns before MSE. If fewer than 10 clips break, describe the result without a test.

**Temporal spectrum.** Compare in Hz, because the frame rates differ (DIAMOND 15, Cosmos 24, Mochi 30). 24 fps clips can't be
resampled to 30 fps without inventing frames, so each clip keeps its own rate and we compare the share of its 0–12 Hz energy that lies in
4–12 Hz, with windows of equal length in seconds. Also look for peaks at 1/4 of the frame rate (Cosmos) and 1/6 (Mochi), where temporal upsampling in the VAE could leave them.

## Phases

### Phase 0: access and data (no GPU)
- [x] Log in to `login.farmshare.stanford.edu` and run `slurm/check.sh` (appendix).
- [ ] On Hugging Face, accept the terms of [`nvidia/Cosmos-1.0-Guardrail`](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail)
  (gated), and create a read token.
- [ ] Record the 40 takes ([filming guide](../takes/README.md)) and copy them to scratch through `dtn.farmshare.stanford.edu`.
- [x] Write one prompt per scene: a structured JSON caption for Cosmos and plain text with the same content for Mochi
  (`takes/`). Correct them wherever the filmed scene differs.
- [ ] Build the environment and download the weights (commands in the appendix).

### Phase 1: code, tested without a GPU (done)
| File | Purpose |
|---|---|
| `spectral_forensics/spectra.py` | Band edges and maximum radius now depend on frame size. The 64×64 results are unchanged |
| `spectral_forensics/video_io.py`, `video_metrics.py`, `video_gen.py` | Clips; measurements and verdicts; model versions, hashes and downloads |
| `scripts/10_prepare_clips.py` | Real takes to `.npy` |
| `scripts/11_generate_cosmos.py` | Continuations, text-to-video, chained rollouts |
| `scripts/12_generate_mochi.py` | Three separate stages: encode text, denoise and save latents, decode |
| `scripts/13_vae_roundtrip.py` | Codec control |
| `scripts/14_video_metrics.py` | Paired and reference-free metrics, controls, tests and verdicts |
| `scripts/15_figures_video.py` | The two figures |
| `scripts/16_pilot_report.py` | Checks the pilot clips before the full run |
| `scripts/dev_synthetic_clips.py` | Synthetic clips with a known failure, to test scripts 14 and 15 |
| `slurm/` | `setup.sh`, and one job array per generation script |

Saving Mochi's latents means a failed or changed decode never repeats the expensive step. Every generation script skips
finished clips, so a killed job can simply be resubmitted.

**Gate:** the existing tests pass, and on 20 synthetic scenes growing blur is diagnosed as detail loss, wrong playback speed as
displacement, and an unchanged copy as neither. All three hold. The generation scripts ran end to end with tiny random-weight
models, and the codec control with the real VAEs on a small crop.

Not tested yet, because it needs the cluster: GPU memory, speed, real output quality, and submitting the Slurm jobs.

### Phase 2: pilot (about 2 GPU-hours)
One scene through every script (`--array=0`, see the appendix), then `scripts/16_pilot_report.py`. Each clip's `.json` file records its peak memory and seconds. Use them to update the budget and the time limits.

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
| A model needs more than the 45 GiB on the card | CPU offloading; then fewer frames. Never quantize |
| Long GPU queue | Short one-clip array tasks, which Slurm can fit into gaps |
| Mochi mirror disappears or fails its hashes | Switch to Wan 2.2 5B |
| Cosmos ignores the clip and drifts at once | Report it; the seed control shows whether this is ordinary uncertainty |
| 20 scenes are too few | Report effect sizes with confidence intervals, and don't read a null result as "no effect" |

## Appendix: commands

**First login.** Prints the partitions, limits, tools and GPU, and changes nothing:

```bash
git clone https://github.com/jacob-melendez/understanding-world-models.git && cd understanding-world-models && bash slurm/check.sh
```

**Setup** (on an interactive node, see the top of the script). Installs the environment, downloads about 80 GB of weights to scratch, and checks Mochi's hashes. It asks for your
Hugging Face token. Paths are set in `slurm/common.sh`.

```bash
bash slurm/setup.sh
```

Check the installation with tiny random models (a minute or two, no GPU):

```bash
source slurm/common.sh && source "$VENV/bin/activate" && pytest tests/test_video_generation.py
```

**Clips.** `takes/scenes.csv` lists the videos, and `takes/prompts/{scene}.json` holds Cosmos's captions. Copy `takes/` to `$WORK/takes` first (see the [filming guide](../takes/README.md)).
Needs ffmpeg, which is a module on FarmShare:

```bash
module load llvm/20.1.8 ffmpeg/7.1
```

```bash
source slurm/common.sh && source "$VENV/bin/activate"
```

```bash
python scripts/10_prepare_clips.py --scenes "$SCENES" --root "$ROOT"
```

**Pilot**, one scene:

```bash
MODE=continue sbatch --array=0 slurm/cosmos.sbatch --seeds 0 1
```

```bash
sbatch --array=0 slurm/codec.sbatch
```

```bash
sbatch --array=0 slurm/mochi.sbatch
```

When they have finished, check every clip. The report covers memory, time, alignment and the safety filter:

```bash
python scripts/16_pilot_report.py --root "$ROOT"
```

**Full run**, 20 scenes. Each line queues 20 jobs and the limit is 32, so submit the next one once 8 of them have finished.
Submit `chain` after `continue` has finished: it starts from those clips.

```bash
MODE=continue sbatch slurm/cosmos.sbatch --seeds 0 1 2
```

```bash
MODE=text sbatch slurm/cosmos.sbatch
```

```bash
MODE=chain sbatch slurm/cosmos.sbatch --seeds 0
```

```bash
sbatch slurm/mochi.sbatch
```

```bash
sbatch slurm/codec.sbatch
```

**Analysis** (CPU, about 15 s per scene and core):

```bash
python scripts/14_video_metrics.py --root "$ROOT" --workers 8 && python scripts/15_figures_video.py
```

**Try the analysis without any clips** (needs about 8 GB of disk):

```bash
python scripts/dev_synthetic_clips.py --root /tmp/blur --failure blur && python scripts/14_video_metrics.py --root /tmp/blur && python scripts/15_figures_video.py --root /tmp/blur
```

**Generation settings**

| | Cosmos 3 Nano | Mochi 1 |
|---|---|---|
| Steps, guidance | 35, 6.0, `flow_shift=10` | 64, 4.5 |
| Conditioning | `condition_frame_indexes_vision=[0, 1]`, `condition_video_keep="first"` | – |
| Precision | bf16 transformer, the only one NVIDIA tested; fp32 VAE | bf16 transformer, fp32 text encoder and VAE, as in Genmo's code |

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
