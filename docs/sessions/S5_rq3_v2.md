# S5: complete RQ3, adding Boxing and object-tracking horizons (branch `claude/sf-correction-v2`)

Context: this is the EE 102A project "Spectral Forensics of World-Model Rollouts". Read `docs/CONTRACT.md`, including
the §4 changelog, plus `report/sections/rq3.tex`, `report/sections/data.tex` (the object-tracking break labels) and
`docs/sessions/COMMON.md`. RQ3 already works: `spectral_forensics/correction.py` and `scripts/06_spectral_correction.py`
have been run on Breakout and Pong (10 seqs, T=500), and the result is negative. Two gaps remain, and you close them today:
1. **Boxing** was never run, although it is the game whose failure is the most spectral (the boxers fade out).
2. The RQ3 horizon was measured **only with the SSIM<0.5 rule**, which never fires on this data. The report's primary
   failure label is the **controlled-object break** (`ctrl_break`): Breakout `paddle`, Pong `agent_paddle`, Boxing
   `white_boxer`; `tracking.object_break` with d=4 px, persist=10. See `scripts/03c_controlled_breaks.py`. The secondary
   labels are the all-object break and the chance-level SSIM break (`auto_break_chance`; per-game thresholds in
   `results/break_thresholds.json`).

## You own (do not edit other files)
`scripts/06b_correction_breaks.py` (new), `tests/test_correction_breaks.py` (new), `results/correction_*` (new or
updated), `figures/fig5_correction*` (new or updated), `report/sections/rq3.tex`. If `06_spectral_correction.py` needs a
small change (e.g. a `--game Boxing` path), you may edit it, but keep its existing outputs reproducible.

## Tasks
1. `bash setup_env.sh` (uv py3.11 venv, CPU torch, DIAMOND clone; HF access is allowed in this environment). Then
   `.venv/bin/python -m pytest -q`.
2. Rerun `.venv/bin/python scripts/06_spectral_correction.py --game Breakout --n-seq 10 --T 500` and the same with
   `--game Pong` (about 7 min per condition). Check that they reproduce the committed `results/correction_summary_{breakout,pong}.json`
   (SSIM means, MSE, drift). Report any difference; don't hide it.
3. Run `--game Boxing --n-seq 10 --T 500`. Outputs follow the existing naming (`correction_boxing.csv`,
   `correction_metrics_boxing.csv`, `correction_summary_boxing.json`, `correction_gain_boxing.csv`,
   `fig5_correction_boxing.*`).
4. `scripts/06b_correction_breaks.py`: for each game and condition (none/spectral), load the cached real and generated
   rollouts from `data/correction/` and track both with `spectral_forensics.tracking.track_pair`. Then compute:
   - `ctrl_break` (`object_break` on the controlled object only, d=4, plus d=3/6/8);
   - the all-object `object_break`;
   - `auto_break_chance` (SSIM below the per-game chance threshold for 10 steps).

   Write `results/correction_breaks_{game}.csv` (game, seq, condition, label columns) and
   `results/correction_breaks_summary.json`. Per game and label, report:
   - the number broken per condition;
   - the paired horizon change (spectral − none; a missing break is censored at T=500, and say so);
   - n improved/unchanged/worse;
   - the paired Wilcoxon p.

   Add a figure `figures/fig5_correction_horizons.{pdf,png}` (paired horizons per game for ctrl_break, as a slope graph or
   dot plot; use `spectral_forensics.plotting.setup_style/savefig/COLORS`). Add tests on a tiny synthetic example.
5. Rewrite `report/sections/rq3.tex` so it covers all three games and the object-tracking horizons. Use real numbers and
   an honest interpretation; a negative result is fine. Keep `\label{sec:rq3}` and the existing figure labels. Keep each
   paragraph and figure caption consistent with the numbers in the JSON files.
6. Adversarial self-review by a subagent: that numbers match the JSON, the censoring, that the hook is applied before
   feedback, and no leakage into P_ref (reference seeds 2000+).
7. Commit and push to `claude/sf-correction-v2` only. End your final message with a short summary of the numbers and the
   files changed. Deadline: finish within about 3 h. If Boxing can't finish, push what you have and say so.
