# S1: Spectral toolkit (branch `claude/sf-toolkit`)

**Priority: the other sessions depend on you.** Push a first correct, tested version of `spectra.py`, `metrics.py`
and `early_warning.py` **within about 2 hours**, then refine.

## You own
`spectral_forensics/spectra.py`, `spectral_forensics/synth.py`, `spectral_forensics/metrics.py`,
`spectral_forensics/early_warning.py`, `spectral_forensics/plotting.py`, `tests/test_spectra.py`,
`tests/test_metrics.py`, `tests/test_early_warning.py`, `scripts/00_validate_toolkit.py`,
`figures/fig0_validation.*`, `report/sections/toolkit.tex`.

## Tasks
1. Implement every function in contract §3.1–3.4 exactly as specified (vectorised numpy, batch dims `[...]` supported).
   Use system Python 3 with `pip install -e .[dev]` (numpy, scipy, pandas, matplotlib, scikit-image, pytest).
   You don't need torch or DIAMOND.
2. `plotting.py`: `setup_style()` (a clean, readable matplotlib style with a consistent colour-blind-safe palette, column-width
   figure sizes for an 11pt LaTeX article) and `savefig(fig, name)`, which writes `figures/<name>.pdf` and `figures/<name>.png` (dpi 200).
   Add colour constants: `COLORS = {"real": ..., "gen": ..., "low": ..., "mid": ..., "high": ...}` plus one colour per metric used in RQ2.
3. Tests with known answers (these double as the "validated first on test images with known spectra" step of the proposal):
   - a sinusoid at (kx, ky) gives a radial peak at r = round(hypot) holding most of the energy (Hann leakage only to neighbouring bins);
   - power-law noise with α ∈ {1, 2, 3} gives a log–log slope of P(r) over r ∈ [2, 24] equal to −α ± 0.2;
   - a circular shift leaves the **unwindowed** P(r) unchanged to 1e-10 relative (shift theorem). With the window, note
     (and test loosely) that it is only approximately invariant;
   - Gaussian blur with σ multiplies P(r) by ≈ exp(−(2πσ r/N)²) (convolution theorem), checked on white noise;
   - Parseval: with window=False, sum(ps2d) = N²·var(img)·... (derive the exact normalisation in a docstring and test it);
   - band shares sum to 1; drift(P, P) = 0; drift is symmetric; band_limited_corr(a, a) = 1; corr with a shifted copy drops in high bands first;
   - temporal_flicker: a pixel flickering at 0.5 cycles/step gives ≈1, a slow 0.05 cycles/step drift gives ≈0;
   - find_periodic_peaks finds injected checkerboard / period-2 and period-4 artefacts (Durall-style upsampling peaks) and returns
     nothing on clean 1/f² noise;
   - early_warning: synthetic metric series with a known step change, with crossing_step/auto_break/lead_times checked by hand,
     including NaN handling, both directions, and sequences that never break.
4. `scripts/00_validate_toolkit.py` → `figures/fig0_validation.pdf`: a 2×3 panel showing test images (sinusoid, 1/f² noise,
   blurred noise) and their measured P(r) against the theoretical curve on log–log axes, the Hann vs. no-window leakage for an
   off-bin sinusoid, and the band edges shaded. It should also print a short table of the measured vs. expected slopes.
5. Performance: `paired_metrics` for T=500 frames should run in a few seconds (vectorise the FFTs over t).
   `mean_spectra` should accept 20 sequences × 500 frames without blowing up memory.
6. `report/sections/toolkit.tex` (`\section{Spectral Toolkit}`): definitions with equations (windowed DFT, PSD estimate
   and its normalisation, radial averaging, the band definitions, D(t), band-limited correlation, the temporal flicker index, the
   early-warning rule), why P(r) is shift-invariant (shift theorem: phase only), why we window (leakage), Nyquist at r = 32,
   and the validation results with fig0 and real measured numbers.
7. Have an adversarial reviewer subagent check the spectral maths: the fftshift centre convention for even N, radial binning,
   whether DC is excluded everywhere, window normalisation, ddof in Pearson, NaNs, and the band edges, including r = 32.
