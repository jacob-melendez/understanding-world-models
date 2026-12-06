# S4: RQ3 spectral correction, stretch goal (branch `claude/sf-correction`)

RQ3: does a zero-phase spectral correction filter applied between world-model steps extend the stable horizon?
Proposal: "a zero-phase filter with gain √(P_ref(r) / P_gen(r)) from real-play statistics is applied between steps."

## You own
`spectral_forensics/correction.py`, `scripts/06_spectral_correction.py`, `tests/test_correction.py`,
`results/correction_*.csv`, `results/correction_metrics_*.csv`, `figures/fig5_correction.*`, `report/sections/rq3.tex`.

## Dependencies and timing
- The spectral toolkit (`radial_power`, `radial_bin_index`, …) comes from S1 on `claude/sf-toolkit`. Merge it into your branch as soon
  as it appears (`git fetch origin claude/sf-toolkit && git merge --no-edit FETCH_HEAD`; check every 20–30 min). Until then,
  write `correction.py` against the contract signatures and test it with small local helpers in your test file.
- The DIAMOND loader and the `rollout_world_model(post_step_hook=...)` come from S2 on `claude/sf-diamond`, together with
  `setup_env.sh`. Merge when `diamond_io.py` is pushed (check periodically). Then run `bash setup_env.sh` in your own container.
  Generation runs on your own CPUs, independently of S2.
- If neither dependency has arrived by about 8 h after you start, keep the filter, tests and a synthetic demonstration, write
  `rq3.tex` as a method plus a "not run" note, and stop. RQ3 is the first thing cut if time runs out.

## Tasks
1. `correction.py` per contract §3.5. The filter is real, non-negative and radially symmetric in frequency, so it is
   **zero-phase**: it doesn't move content, by the shift theorem. Clip the gain to [0.5, 2] to avoid amplifying noise. Leave DC untouched.
2. Tests:
   - gain = 1 when P_gen = P_ref, and the frame is unchanged up to clipping;
   - applying the filter to a Gaussian-blurred noise image with P_ref from the sharp image restores its P(r) closely (log error drops by more than 50%);
   - zero phase: the filtered image's centroid and its cross-correlation peak with the input stay at zero shift;
   - output in [0, 1], shape preserved, batch dims OK.
3. `scripts/06_spectral_correction.py`, on **Breakout**:
   - P_ref(r): the mean `radial_power` over real frames from **separate** sequences (seeds 2000–2004, collected with
     `diamond_io.collect_real`), so the reference never sees the test sequences.
   - Test set: 10 sequences (seeds 1000–1009, T = 300 or 500 depending on time), real frames and actions from `collect_real`. Then
     `rollout_world_model` twice, with `post_step_hook=None` (condition `none`) and with `make_spectral_hook(P_ref)`
     (condition `spectral`), using the same torch seed for both.
   - Compute `metrics.paired_metrics` for both, and `early_warning.auto_break(ssim)` per sequence and condition.
   - Write `results/correction_breakout.csv` (game, seq, condition, auto_break) and `results/correction_metrics_breakout.csv`.
   - Paired comparison: the mean and median change in break step, a Wilcoxon signed-rank p-value (scipy) for break steps and for the
     mean drift over t ∈ [4, T), and the number of sequences improved, unchanged and worse. Treat a missing break as T (censored) and say so.
   - If time permits, add Pong as a second game.
4. `figures/fig5_correction.pdf/png`: (a) median (IQR band) of D(t) and of MSE vs t for none and spectral; (b) paired break steps
   (a dot plot or slope graph); (c) the mean radial gain applied vs r, with the band edges shaded.
5. `report/sections/rq3.tex` (`\section{RQ3: Spectral Correction Between Steps}`): the filter as a frequency-domain
   multiplication (convolution theorem), zero phase, the gain clipping, the setup, results with real numbers, and an honest
   interpretation. A null or negative result is fine and should be reported as such. Discuss why: correcting the magnitude spectrum
   can't fix semantic errors (wrong ball position), and boosting high frequencies can amplify diffusion noise.
6. Adversarial review by a subagent: check the filter maths, that the hook is applied before feedback (not only before
   storage), the leakage of test data into P_ref, and the statistics.
