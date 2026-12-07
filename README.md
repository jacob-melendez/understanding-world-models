# Understanding World Models: Spectral Forensics of World-Model Rollouts

EE 102A final project. Learned world models (here [DIAMOND](https://github.com/eloialonso/diamond)) degrade over
long open-loop rollouts. We treat the rollouts as sampled 2D and 3D signals, use the DFT to see where they fail, and ask:

1. **RQ1:** which radial frequency bands drift from the ground truth first?
2. **RQ2:** does spectral drift give a warning before pixel MSE does?
3. **RQ3 (stretch):** does a zero-phase spectral correction filter extend the stable horizon?
4. **Extension:** temporal aliasing (the wagon-wheel effect) learned by a small next-frame CNN, with and without motion blur.

The final report is [`report/report-v2.pdf`](report/report-v2.pdf), built from `report/report-v2.tex`,
`report/refs-v2.bib` and `report/sections/*-v2.tex`. The earlier three-game version stays as `report/report.pdf`.

## Results in brief
The data are 80 paired 500-step rollouts: DIAMOND and the real ALE emulator get identical actions, 20 rollouts each for
Breakout, Pong, Boxing and Freeway, with 64×64 frames.
- **RQ1.** Where the model visibly fails, the spectrum fails from the top down.
  - Breakout blurs (mid/high-band power falls) and Boxing fades (every band). Pong's and Freeway's spectra stay close
    to the real ones.
  - In Pong and Boxing the high band (r ≥ 16) decorrelates first and the low band (r < 6) last: median step 9 vs 26 in
    Pong, 10.5 vs 19.5 in Boxing.
  - In Freeway the order is reversed. Its traffic is identical across episodes, so the low-band chance level is tiny.
  - Generated video is temporally *smoother* than real video.
  - Once the trajectories diverge, MSE and SSIM settle at or below the chance level. Spectral drift rises above it when
    the failure is blur or fading (Breakout, Boxing).
  - There are no upsampling peaks: DIAMOND upsamples by nearest-neighbour interpolation plus a conv, which nulls the
    spectral images.
- **RQ2.** A rollout counts as broken when the world model loses the object the actions control. The hand labels in
  `labeling/manual_labels.csv` confirm these automatic labels.
  - Spectral drift warns before MSE when the failure is degradation: Boxing 85% of rollouts (p = 1.4e-4), Breakout
    4 of 4.
  - It does not when the failure is misplacement (Pong). By the shift theorem, a moved sprite leaves its own power
    unchanged.
  - In Freeway, MSE never reaches the warning threshold at all.
- **RQ3.** A zero-phase spectral correction inside the loop never delayed the loss of the controlled object, and it made
  every pixel-level measure worse (e.g. Breakout SSIM 0.957 → 0.813).
- **Extension.** The CNN learns the folded motion exactly (correlation 1.000 with the aliased rate). Box motion blur
  attenuates the aliased motion by |sinc(ν)| but does not remove it.

## Layout
```
spectral_forensics/   python package
  spectra.py          Hann-windowed 2D DFT, radial P(r), bands, drift D(t), band-limited corr, temporal spectrum, peaks
  metrics.py          per-step metric table for a paired (real, gen) rollout
  early_warning.py    break labels, threshold crossings, lead times
  tracking.py         colour-mask object tracker and object-break rule (RQ2 labels)
  correction.py       zero-phase radial gain sqrt(P_ref/P_gen) (RQ3)
  diamond_io.py       DIAMOND checkpoint loading, ALE env, paired open-loop rollouts
  aliasing/           wagon-wheel renderer, rate estimator, next-frame CNN
  synth.py, plotting.py
scripts/              pipeline, run in numeric order (see below)
tests/                pytest (known-spectrum checks, integration cross-checks)
results/              small committed outputs (CSV / npz / json); summary_core.json holds the RQ1/RQ2 numbers
figures/              all figures (fig0–fig5, figS0–figS3, contact sheets)
report/               LaTeX report (report.tex, sections/, refs.bib → report.pdf)
docs/CONTRACT.md      interface contract between modules, plus a changelog of amendments
docs/sessions/        work-package prompts used for the parallel implementation sessions
```

## Reproduce
Generating the rollouts takes about 45 min on a 4-core CPU. The aliasing CNNs and RQ3 take minutes each.
```bash
bash setup_env.sh                            # uv venv (py3.11), CPU torch, DIAMOND clone @5bcd159, pip install -e .
source .venv/bin/activate
pytest
python scripts/00_validate_toolkit.py        # fig0: toolkit checks on synthetic images
python scripts/01_generate_rollouts.py       # paired DIAMOND/ALE rollouts → data/rollouts (gitignored)
python scripts/00_pairing_check.py           # frame alignment check, figS0
python scripts/02_compute_metrics.py         # results/metrics_{game}.csv, mean spectra
python scripts/02b_chance_metrics.py         # real-vs-real chance levels
python scripts/03_label_breaks.py            # SSIM labels and contact sheets
python scripts/03b_object_breaks.py          # object tracks and all-object breaks, figS3
python scripts/03c_controlled_breaks.py      # controlled-object breaks (primary RQ2 label)
python scripts/07b_merge_manual_labels.py    # hand labels (labeling/manual_labels.csv) into break_labels.csv; rerun after 03
python scripts/04_figures_core.py            # fig1–3, figS1–S2, results/summary_core.json
python scripts/05_aliasing_extension.py      # fig4
python scripts/06_spectral_correction.py --game Breakout --T 500   # fig5
python scripts/06_spectral_correction.py --game Pong --T 500       # fig5_correction_pong
python scripts/06_spectral_correction.py --synthetic --T 200       # toy blur+noise control, fig5_correction_synthetic
python scripts/06_spectral_correction.py --game Boxing --T 500     # fig5_correction_boxing
python scripts/06b_correction_breaks.py                            # RQ3 horizons with the object-tracking labels
python scripts/07_labeling_kit.py                                  # offline hand-labelling page (labeling/index.html)
cd report && latexmk -pdf report-v2.tex
```
Scripts 04–06 and the report need only the committed `results/`, apart from the DIAMOND runs inside 06.
Scripts 01–03b and 07 need the rollouts in `data/`, which are not committed. DIAMOND's CPU generation is not bit-for-bit
reproducible (some generated sequences diverge between runs after a few to a few hundred steps), so the committed `results/` come from one
fixed set of rollouts, the one that was hand-labelled.
