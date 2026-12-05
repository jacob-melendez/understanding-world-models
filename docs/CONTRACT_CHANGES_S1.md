# Contract notes / proposed changes from S1 (toolkit)

None of these change a binding signature; they document behaviour the contract leaves open.

1. **Flicker baseline (§3.4).** `METRIC_DIRECTION` includes `flicker_gen`, but `flicker_*` is NaN for t < 31 while
   `BASELINE_STEPS = (5, 25)`, so the literal baseline is empty. Implemented workaround in `baseline_stats`: if the
   window holds no finite values, use a window of the same length (21 steps) starting at the metric's first finite
   step (t = 31..51 for flicker). `lead_times` searches its crossings from that first defined step (t = 31). Proposed contract text:
   > `baseline_stats`: if no finite values fall in `steps`, use the same-length window starting at the first step where
   > the metric is finite; `lead_times` searches crossings from max(4, first step of the baseline window used).

2. **Extra keyword on `find_periodic_peaks`** (backward compatible): `min_ring: int = 64`. Ring median/MAD use the
   annulus |r_i − r| ≤ h with the smallest h ≥ 1 giving ≥ `min_ring` pixels (otherwise the corner ring holding a
   checkerboard peak is dominated by its own window side lobes). This deviates from the literal "median of their
   radial ring" (h = 0). `height` = map value minus ring median (log units). Non-finite input raises; robust std is
   floored at 1e-6·max(1, max|map|); a plateau of equal maxima is reported once.

3. **Additional helpers (not in contract, safe to ignore):** `spectra.band_limited_corr_all(a, b)` (all bands,
   shared FFT), `early_warning.baseline_start`, `early_warning.LEAD_COLUMNS`, `plotting.shade_bands`,
   `plotting.GAME_COLORS`, `plotting.METRIC_LABELS`, `plotting.COL_W/FULL_W`.

4. **Edge-case semantics chosen:** `auto_break`/`crossing_step` require the whole persist window inside the series;
   NaN never satisfies a condition. `band_energy` returns NaN when the total r ≥ 1 power is ≤ 1e-20 (constant frame).
   `temporal_flicker` returns NaN for a window with no temporal energy. `baseline_stats` uses ddof = 0.
   `lead_times` takes a sequence's break from `auto_break(ssim)` when it has no row in `labels`.

5. **`lead_times` input checks:** duplicate (game, seq) label rows raise; label rows with missing seq are ignored;
   a `UserWarning` lists metric sequences without a label row; t must be unique and non-negative per sequence.

6. **Suggestion for the integrator (no code change):** a blank generated frame gives drift ≈ 20 because of
   `EPS = 1e-10`, so summarise D(t) with medians. Periodic Hann is zero on row/column 0, so border-only changes
   (score bars) are attenuated in all windowed metrics.
