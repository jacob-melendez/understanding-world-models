# Contract notes / proposed changes from S2 (DIAMOND pipeline)

## 1. `auto_break` threshold 0.5 rarely fires on Atari (proposed: game-specific chance-level threshold)

`early_warning.auto_break(ssim, thresh=0.5)` is the contract's break detector. In these games most of the
64×64 frame is static: Breakout's bricks and walls, Pong's field and Boxing's ring. So SSIM between the generated
and real frame stays far above 0.5 even after the rollout has visibly lost the game state (wrong ball/paddle/boxer
positions, see `figures/contact_sheets/`). Observed (results/metrics_*.csv, t ≥ 4):

%SSIMTABLE%

**What S2 did (backward compatible):** `results/break_labels.csv` keeps the contract columns
`game, seq, auto_break, manual_break` exactly as specified (`auto_break` = `auto_break(ssim)` with the default 0.5),
and **appends** one column `auto_break_chance` = `auto_break(ssim, thresh=chance_g)`. Here `chance_g` is the game's
*chance-level SSIM*, the median SSIM between real frames of two *different* sequences at the same step t (pairs
(i, i+1 mod 20) and (i, i+7 mod 20), t = 4, 14, …, 494; 2000 pairs per game). A rollout counts as "broken" once its
frames are, for 10 consecutive steps, no more similar to the true frame than a realistic but unrelated frame of the
same game is. Thresholds are in `results/break_thresholds.json`.

**Proposed contract text (§2.2 break_labels.csv):**
> `results/break_labels.csv`: `game, seq, auto_break, manual_break, auto_break_chance`. `auto_break_chance` uses
> `auto_break(ssim, thresh=chance_g)` with `chance_g` from `results/break_thresholds.json`. Effective label =
> manual if present, else `auto_break` if present, else `auto_break_chance`.

Without this, `lead_times` gets almost no break steps (see the counts above). The integrator might instead prefer
`effective = manual ?? auto_break_chance`, using the chance-level rule for every game; that is a judgement call for RQ2.

## 2. Extra committed results files (not in contract §2.2)
* `results/rollout_manifest.csv`: `game, seq, seed, T, n_resampled, epsilon, rollout_seed` (listed in S2's work
  package; `epsilon` and `rollout_seed` appended).
* `results/pairing_check.json`: the alignment diagnostics quoted in `report/sections/data.tex`.
* `results/rollout_events.csv`: `game, seq, t, lives, reward, life_loss`, one row per step with a nonzero reward or a
  life loss (from deterministic replay of the real episode; the replay reproduces every stored real frame bit for bit).
  **Confound:** DIAMOND was trained with `done_on_life_loss=True`, so it never saw a Breakout life-loss transition
  (Pong and Boxing have no lives). Real Breakout sequences do lose lives within 500 steps, so RQ1/RQ2 analyses should check
  whether Breakout breaks coincide with life losses.
* `results/break_thresholds.json` (see 1).

## 3. Minor
* `diamond_io.rollout_world_model` also accepts a single sequence (`[T,64,64,3]`, `[T]`) and then returns `[T,64,64,3]`;
  it has an extra `progress=False` keyword. `collect_real` has an extra `return_resampled=False` keyword (adds the
  per-sequence number of discarded seeds). Torch threads default to `os.cpu_count()`, overridable with `SF_TORCH_THREADS`.
* Helpers `diamond_io.make_env`, `num_actions`, `collect_one`, `pairing_check` and `replay_events` are not in the
  contract; they are safe to ignore.
* The diffusion noise is drawn per batch (10 consecutive sequences, torch seed = 1000 + first index), so regenerating
  a single sequence alone gives a statistically equivalent but not identical rollout.
