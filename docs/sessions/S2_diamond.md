# S2: DIAMOND paired-rollout pipeline (branch `claude/sf-diamond`)

You are on the critical path for the core results (RQ1, RQ2). **Order: environment → smoke test → pairing correctness →
generate all games in the background → metrics (once S1's toolkit is on `claude/sf-toolkit`) → labels → commit results.**

## You own
`setup_env.sh`, `spectral_forensics/diamond_io.py`, `scripts/01_generate_rollouts.py`, `scripts/02_compute_metrics.py`,
`scripts/03_label_breaks.py`, `tests/test_diamond_io.py`, `results/metrics_*.csv`, `results/break_labels.csv`,
`results/mean_spectra_*.npz`, `results/rollout_manifest.csv`, `figures/figS0_alignment.png`,
`figures/contact_sheets/`, `report/sections/data.tex`.

## Facts already established (by the integrator)
- DIAMOND repo: `https://github.com/eloialonso/diamond`, main branch, commit `5bcd1599755b4f2fae8e5e079e02f0728e174965`.
  Clone it to `third_party/diamond` (gitignored) and add `third_party/diamond/src` to `sys.path` inside `diamond_io.py`.
- Checkpoints (verified downloadable from this environment, about 54 MB each):
  `https://huggingface.co/eloialonso/diamond/resolve/main/atari_100k/models/{Breakout,Pong,Boxing}.pt`, and the configs
  `atari_100k/config/agent/default.yaml` and `atari_100k/config/env/atari.yaml`. See `src/play.py::prepare_play_mode`
  for how DIAMOND builds `Agent(instantiate(cfg.agent, num_actions=...))` and loads the checkpoint, and `config/trainer.yaml` for
  `world_model_env.diffusion_sampler` (3 denoising steps for Atari).
- The world model conditions on `num_steps_conditioning = 4` frames and actions. `src/envs/world_model_env.py`: in
  `step(act)` it sets `act_buffer[:, -1] = act`, then calls `DiffusionSampler.sample(obs_buffer, act_buffer)`, then rolls the buffers.
  So frame t+1 is predicted from frames t-3..t and actions a_{t-3}..a_t. **Check this against the contract's convention**
  (`actions[t]` produces frame t+1; gen[t] for t ≥ 4 is predicted from frames t-4..t-1 and actions[t-4..t-1]).
  Call the `DiffusionSampler` directly rather than `WorldModelEnv`, which pulls initial conditions from a dataset and resets
  on predicted episode ends.
- DIAMOND's observations are float tensors in [-1, 1], [B, 3, 64, 64]. The real env is
  `gymnasium.make("{Game}NoFrameskip-v4", frameskip=1, full_action_space=False, repeat_action_probability=0.0)` followed by
  DIAMOND's `envs/atari_preprocessing.AtariPreprocessing(noop_max=30, frame_skip=4, screen_size=64)`. Use exactly
  DIAMOND's preprocessing so real frames match the training distribution. Seed resets with `1000 + i` so noops are reproducible.
- DIAMOND pins `torch==2.4.1, numpy==1.26.0, gymnasium==0.29.1, ale-py==0.9.0` (ale-py bundles the ROMs), plus `hydra-core==1.3`,
  `huggingface-hub`, `opencv-python`, `h5py`. The system Python is 3.13, so use `uv venv --python 3.11 .venv` (uv is installed at
  `~/.local/bin/uv`) and CPU torch from `https://download.pytorch.org/whl/cpu`. Skip wandb/pygame unless an import needs them
  (stub them if necessary).

## Tasks
1. `setup_env.sh` (idempotent, non-interactive): venv, dependencies, DIAMOND clone at the pinned commit, `pip install -e .[dev]`.
2. `diamond_io.py`, implementing contract §3.6:
   - `load_diamond`: download via `huggingface_hub.hf_hub_download` (cache under `data/hf_cache` or the default), build the agent,
     load weights, `.eval()`, and return `(agent, sampler)`. Use `torch.set_num_threads(os.cpu_count())`.
   - `collect_real`: run B envs in a simple Python loop (no AsyncVectorEnv needed). Act with DIAMOND's actor-critic (it has an LSTM
     hidden state; see how `src/coroutines/env_loop.py::make_env_loop` calls it), ε-greedy with ε = 0.05 using a numpy RNG seeded per sequence.
     Record T frames and actions with the contract's convention. Use `done_on_life_loss=False` semantics (play through lives).
     If an episode terminates before T, discard it and use the next seed; log this in `results/rollout_manifest.csv`
     (game, seq, seed, T, n_resampled).
   - `rollout_world_model`: batched over B, open loop, with the `post_step_hook` contract (S4 relies on it). Seed torch for reproducibility.
3. `tests/test_diamond_io.py` (marked to skip when the venv or checkpoints are absent) plus an explicit **pairing check**:
   - `gen[:4] == real[:4]`;
   - the first generated frame (t = 4) has low MSE against real[4], **much lower than against real[3] or real[5]**
     (this catches off-by-one action or frame alignment);
   - feeding wrong (shuffled) actions gives worse early-step MSE than the true actions, at least on Breakout/Pong where the paddle moves.
   - Save `figures/figS0_alignment.png`: real vs gen strips for the first 50 steps of one sequence per game.
   Have an adversarial reviewer subagent check the alignment logic and the preprocessing match.
4. Benchmark one batch step on CPU. Then `scripts/01_generate_rollouts.py --games Breakout Pong Boxing --n-seq 20 --T 500`
   writes the contract §2.1 npz files. **Run it in the background** (nohup, log to `data/logs/`), game by game, resumable
   (skip existing files). If the projected runtime exceeds about 6 h total, reduce to 20 × 300 or 10 × 500 and record that in the
   manifest and `data.tex`.
5. While it runs: merge `claude/sf-toolkit` as soon as S1 pushes (check with `git fetch origin claude/sf-toolkit` every so
   often; if it isn't there yet, keep going with steps 3–4). Then:
   - `scripts/02_compute_metrics.py` → `results/metrics_{game}.csv` (via `metrics.paired_metrics`) and
     `results/mean_spectra_{game}.npz` (via `metrics.mean_spectra`);
   - `scripts/03_label_breaks.py` → `results/break_labels.csv` with `auto_break` from
     `early_warning.auto_break(ssim)` and an empty `manual_break` (preserve existing manual entries if the file exists), plus
     `figures/contact_sheets/{game}_seq{XX}.png`: a real row over a gen row, every 20 steps, with the auto break marked, so Jacob can
     optionally hand-label.
6. Commit and push the results, the contact sheets (keep them small: 64 px tiles, PNG), the scripts and `report/sections/data.tex`
   (`\section{Data: Paired DIAMOND Rollouts}`): the setup, the action policy, sticky actions off, the pairing/alignment check
   with numbers, the dataset size, runtime, any resampling, and a frame-strip figure.
7. Push `diamond_io.py` **as soon as `rollout_world_model` passes the pairing check**, before the long generation finishes,
   because S4 merges it to run the RQ3 experiment.

Fallback (only if DIAMOND cannot be made to run within about 2 h): train a small next-frame CNN on recorded ALE play
of the same games and produce the same npz format. Say so clearly in `data.tex` and the final message.
