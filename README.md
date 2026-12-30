# Understanding World Models: Spectral Forensics of World-Model Rollouts

A learned world model predicts the next frame from its own previous predictions, so small errors build up until the imagined
game is no longer the real one. This project uses the Fourier transform to ask **where in the frequency spectrum that failure starts**.

We run [DIAMOND](https://github.com/eloialonso/diamond), a diffusion world model, side by side with the real Atari emulator.
Both get identical actions for 500 steps, in 80 rollouts across four games.

![In Pong and Boxing the high band departs from the real game first and the low band last. Breakout mostly loses all bands at once, and Freeway reverses the order.](figures/fig_readme_band_order.png)

*A band "departs" when its correlation with the real frame stays closer to chance than to perfect for 5 steps. Left and
middle: share of the 20 rollouts that have departed. Right: median over the rollouts that depart; hollow markers rest on only a few.*

**Fine detail fails first in Pong (median step 9, against 26 for coarse layout) and Boxing (10.5 against 19.5).** It isn't universal.
In Breakout most rollouts lose every band at once, when the ball is served differently. Freeway reverses the order, because its
traffic is identical in every episode and even a small large-scale error stands out.

📄 **[Read the full report (PDF)](report/report-v2.pdf)**

## Findings

| Question | Answer |
|---|---|
| **1. Which frequencies fail first?** | The high band, in Pong and Boxing. Breakout's frames blur and Boxing's fade; Pong and Freeway keep roughly the right spectrum but misplace objects |
| **2. Does the spectrum warn before pixel error (MSE)?** | Yes when the picture degrades: earlier than MSE in 85% of Boxing rollouts and in all 4 Breakout rollouts that broke. No when objects are only misplaced (Pong) |
| **3. Does correcting the spectrum extend the rollout?** | No. Restoring the right power at each frequency made every pixel measure worse |
| **4. Can a network learn temporal aliasing?** | Yes. A small CNN trained on spinning wheels reproduces the wagon-wheel effect exactly |

One idea explains the second and third answers. By the shift theorem, moving an object leaves its power spectrum unchanged and only
alters the phase. A power-based metric therefore can't see a misplaced object, and a power-based filter can't move it back.

## Next steps

- **Larger video models (stretch goal).** Run the same tests on **Cosmos 3 Nano** (16B parameters) and **Mochi 1 preview** (10B), using GPUs
  on Stanford's FarmShare cluster. Cosmos can continue a real clip, so it gets the paired test. Mochi takes only text, so its
  statistics are compared with real video. **[Execution plan](docs/stretch_video_models.md)**
  - [ ] Phase 0: confirm the GPU, record 20 scenes, download the weights
  - [x] Phase 1: extend the toolkit beyond 64×64 frames; write and test the generation, analysis and cluster scripts
  - [ ] Phase 2: pilot one scene end to end
  - [ ] Phase 3: generate all clips and controls (roughly 12–19 GPU-hours in total)
  - [ ] Phase 4: analyse and write "Beyond Atari"
- **A monitor that needs no reference.** The current metrics compare against the real game, which isn't available when a model is
  actually in use.
- **Position-sensitive metrics.** Use phase as well as power, to catch the misplaced objects that spectral drift misses.

## Quick start

The analysis runs on a laptop from the committed `results/`:

```bash
pip install -e ".[dev]"
```

```bash
python scripts/04_figures_core.py && python scripts/08_readme_figure.py
```

<details>
<summary><b>Reproduce everything, including the rollouts</b></summary>

Needs Linux (x86-64) and [uv](https://docs.astral.sh/uv/). Generation takes about an hour on a 4-core CPU, and no GPU is needed.

```bash
bash setup_env.sh && source .venv/bin/activate
pytest
python scripts/00_validate_toolkit.py        # toolkit checks on synthetic images
python scripts/01_generate_rollouts.py       # paired DIAMOND/Atari rollouts, written to data/ (not committed)
python scripts/00_pairing_check.py           # frame alignment
python scripts/02_compute_metrics.py         # per-step metrics and mean spectra
python scripts/02b_chance_metrics.py         # chance levels, real against real
python scripts/03_label_breaks.py            # SSIM labels and contact sheets
python scripts/03b_object_breaks.py          # object tracking
python scripts/03c_controlled_breaks.py      # primary break labels
python scripts/07b_merge_manual_labels.py    # hand labels; rerun after 03
python scripts/04_figures_core.py            # figures 1–3 and summary_core.json
python scripts/05_aliasing_extension.py      # wagon-wheel extension
for g in Breakout Pong Boxing; do python scripts/06_spectral_correction.py --game $g --T 500; done
python scripts/06_spectral_correction.py --synthetic --T 200
python scripts/06b_correction_breaks.py      # question 3, scored with the object labels
python scripts/07_labeling_kit.py            # rebuild the hand-labelling page
python scripts/08_readme_figure.py           # the figure above
cd report && latexmk -pdf report-v2.tex
```

DIAMOND isn't bit-for-bit reproducible on a CPU, so new rollouts differ slightly. The committed results all come from the one set
of rollouts that was labelled by hand.
</details>

## Repository

| Path | Contents |
|---|---|
| [`report/`](report/) | The report and its LaTeX source. `make_overleaf.sh` packages it for Overleaf |
| [`spectral_forensics/`](spectral_forensics/) | Python package: spectra, metrics, object tracking, early warning, correction, aliasing |
| [`scripts/`](scripts/) | The pipeline, numbered in order |
| [`results/`](results/) | Metrics and labels behind every number in the report ([file formats](docs/data_format.md)) |
| [`figures/`](figures/) | All figures, plus a contact sheet for each rollout |
| [`labeling/`](labeling/) | Offline page for labelling breaks by hand, and the 80 labels |
| [`takes/`](takes/) | Filming guide, scene list and captions for the video models |
| [`slurm/`](slurm/) | Cluster jobs for the video models |
| [`tests/`](tests/) | Checks against images with known spectra, and independent reference implementations |

## Credits

By Jacob Melendez, for EE 102A at Stanford (autumn 2026). Developed with the help of Claude Code. The world model and its checkpoints are from
[DIAMOND](https://github.com/eloialonso/diamond) (Alonso et al., NeurIPS 2024). Released under the [MIT License](LICENSE).
