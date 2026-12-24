"""DIAMOND world model + real Atari env, paired rollouts. File layout: docs/data_format.md.

torch / DIAMOND imports stay inside functions.

Alignment (verified against DIAMOND @ 5bcd159):
* DIAMOND's dataset stores (obs_t, act_t) with act_t chosen after observing obs_t (coroutines/env_loop.py), and
  ``Denoiser.forward`` predicts obs[i+n] from obs[i:i+n] and act[i:i+n] with n = 4. So frame t is predicted from
  frames t-4..t-1 and actions t-4..t-1, which is exactly the convention of docs/data_format.md (actions[t] produces frame t+1).
* Real frames come from gymnasium ``{Game}NoFrameskip-v4`` (frameskip=1, sticky actions off, minimal action set)
  wrapped in DIAMOND's own ``AtariPreprocessing(noop_max=30, frame_skip=4, screen_size=64)``.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np

GAMES = ["Breakout", "Pong", "Boxing", "Freeway"]

REPO_ROOT = Path(__file__).resolve().parents[1]
DIAMOND_SRC = REPO_ROOT / "third_party" / "diamond" / "src"
HF_REPO = "eloialonso/diamond"
HF_CACHE = REPO_ROOT / "data" / "hf_cache"

# Sampler settings of DIAMOND's config/trainer.yaml (world_model_env.diffusion_sampler) for Atari.
SAMPLER_CFG = dict(num_steps_denoising=3, sigma_min=2e-3, sigma_max=5.0, rho=7, order=1,
                   s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0)

_MODEL_CACHE: dict = {}


def _setup_diamond_path() -> None:
    if not DIAMOND_SRC.is_dir():
        raise FileNotFoundError(f"DIAMOND source not found at {DIAMOND_SRC}; run ./setup_env.sh")
    if str(DIAMOND_SRC) not in sys.path:
        sys.path.insert(0, str(DIAMOND_SRC))
    try:  # DIAMOND's utils.py imports wandb at module level; we never log, so a stub is enough.
        import wandb  # noqa: F401
    except ImportError:
        sys.modules["wandb"] = types.ModuleType("wandb")


def _set_threads() -> None:
    """Torch threads = number of cores, overridable with SF_TORCH_THREADS (avoid oversubscription when running
    several jobs at once)."""
    import torch
    torch.set_num_threads(int(os.environ.get("SF_TORCH_THREADS", os.cpu_count() or 1)))


def _hf_download(filename: str) -> Path:
    from huggingface_hub import hf_hub_download
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=HF_REPO, filename=filename, cache_dir=str(HF_CACHE)))


def make_env(game: str):
    """Real env exactly as DIAMOND builds it (envs/env.py::make_atari_env), minus the vector wrapper; sticky actions off."""
    _setup_diamond_path()
    import gymnasium
    import ale_py  # noqa: F401  (registers the ALE envs)
    from envs.atari_preprocessing import AtariPreprocessing
    env = gymnasium.make(f"{game}NoFrameskip-v4", full_action_space=False, frameskip=1,
                         repeat_action_probability=0.0, render_mode="rgb_array", max_episode_steps=None)
    return AtariPreprocessing(env=env, noop_max=30, frame_skip=4, screen_size=64)


def num_actions(game: str) -> int:
    env = make_env(game)
    n = int(env.action_space.n)
    env.close()
    return n


def load_diamond(game: str, device: str = "cpu"):
    """Download (HF eloialonso/diamond, atari_100k) and return (agent, sampler) on device."""
    key = (game, str(device))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}")
    _setup_diamond_path()
    _set_threads()
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from agent import Agent
    from models.diffusion import DiffusionSampler, DiffusionSamplerConfig

    ckpt = _hf_download(f"atari_100k/models/{game}.pt")
    cfg = OmegaConf.create({
        "agent": OmegaConf.load(_hf_download("atari_100k/config/agent/default.yaml")),
        "env": OmegaConf.load(_hf_download("atari_100k/config/env/atari.yaml")),
    })
    agent = Agent(instantiate(cfg.agent, num_actions=num_actions(game))).to(torch.device(device)).eval()
    agent.load(ckpt)
    sampler = DiffusionSampler(agent.denoiser, DiffusionSamplerConfig(**SAMPLER_CFG))
    _MODEL_CACHE[key] = (agent, sampler)
    return agent, sampler


def _to_model(frames_u8: np.ndarray, device):
    """uint8 [..., 64, 64, 3] → float32 tensor [..., 3, 64, 64] in [-1, 1] (DIAMOND's TorchEnv._to_tensor)."""
    import torch
    x = torch.as_tensor(np.ascontiguousarray(frames_u8), device=device).float().div(255).mul(2).sub(1)
    return x.movedim(-1, -3).contiguous()


def collect_one(game: str, T: int, seed: int, epsilon: float = 0.05, device: str = "cpu"):
    """Play one episode of T agent steps from env seed ``seed``. Returns (frames uint8 [T,64,64,3], actions int64 [T])
    or None if the episode terminated (or was truncated) before T frames were recorded."""
    import torch
    agent, _ = load_diamond(game, device)
    ac = agent.actor_critic
    env = make_env(game)
    n_act = int(env.action_space.n)
    rng = np.random.default_rng(seed)                  # ε-greedy coin flips + random actions
    gen = torch.Generator(device="cpu").manual_seed(seed)  # policy sampling
    obs, _ = env.reset(seed=seed)
    frames = np.empty((T, 64, 64, 3), dtype=np.uint8)
    actions = np.zeros(T, dtype=np.int64)
    hx = torch.zeros(1, ac.lstm_dim, device=device)
    cx = torch.zeros(1, ac.lstm_dim, device=device)
    try:
        with torch.no_grad():
            for t in range(T):
                frames[t] = obs
                logits, _, (hx, cx) = ac.predict_act_value(_to_model(obs[None], device), (hx, cx))
                probs = torch.softmax(logits.float().cpu(), dim=-1)
                a = int(torch.multinomial(probs, 1, generator=gen).item())
                if rng.random() < epsilon:
                    a = int(rng.integers(n_act))
                actions[t] = a
                if t == T - 1:
                    break  # actions[T-1] is recorded but its outcome (frame T) is not needed
                obs, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    return None
    finally:
        env.close()
    return frames, actions


def collect_real(game: str, n_seq: int, T: int = 500, seed0: int = 1000, epsilon: float = 0.05,
                 device: str = "cpu", return_resampled: bool = False):
    """Play the real env (sticky actions off) with DIAMOND's actor-critic (ε-greedy).
    Returns real uint8 [B, T, 64, 64, 3], actions int64 [B, T], seeds used.

    Sequence i nominally uses seed seed0 + i. If that episode ends before T, it is discarded and the next unused seed
    (seed0 + n_seq, seed0 + n_seq + 1, ...) is tried. With ``return_resampled`` a 4th element lists, per sequence,
    the number of discarded seeds."""
    real = np.empty((n_seq, T, 64, 64, 3), dtype=np.uint8)
    acts = np.empty((n_seq, T), dtype=np.int64)
    seeds: list[int] = []
    n_res: list[int] = []
    next_spare = seed0 + n_seq
    for i in range(n_seq):
        seed, k = seed0 + i, 0
        while True:
            out = collect_one(game, T, seed, epsilon, device)
            if out is not None:
                break
            k += 1
            seed, next_spare = next_spare, next_spare + 1
            if k >= 50:
                raise RuntimeError(f"{game}: could not get a {T}-step episode after 50 seeds")
        real[i], acts[i] = out
        seeds.append(seed)
        n_res.append(k)
    if return_resampled:
        return real, acts, seeds, n_res
    return real, acts, seeds


def rollout_world_model(game: str, real: np.ndarray, actions: np.ndarray, ctx: int = 4,
                        post_step_hook=None, seed: int = 0, device: str = "cpu",
                        progress: bool = False) -> np.ndarray:
    """Open-loop DIAMOND rollout. gen[:, :ctx] = real[:, :ctx]; for t ≥ ctx, predict from the previous ctx frames
    and actions[:, t-ctx:t]. post_step_hook(frames float32 [B,64,64,3] in [0,1]) -> same is applied to every
    generated frame before it is stored and fed back. Returns gen uint8 [B, T, 64, 64, 3].

    Accepts a single sequence too (real [T,64,64,3], actions [T]); the output then has no batch axis."""
    import torch
    real = np.asarray(real)
    actions = np.asarray(actions)
    single = real.ndim == 4
    if single:
        real, actions = real[None], actions[None]
    if real.dtype != np.uint8 or real.shape[2:] != (64, 64, 3):
        raise ValueError(f"real must be uint8 [B,T,64,64,3], got {real.dtype} {real.shape}")
    B, T = real.shape[:2]
    if actions.shape != (B, T):
        raise ValueError(f"actions must be [B,T]={B, T}, got {actions.shape}")
    agent, sampler = load_diamond(game, device)
    n_cond = agent.denoiser.cfg.inner_model.num_steps_conditioning
    if ctx != n_cond:
        raise ValueError(f"DIAMOND conditions on {n_cond} frames; ctx={ctx} is not supported")
    torch.manual_seed(seed)

    gen = np.empty_like(real)
    gen[:, :ctx] = real[:, :ctx]
    obs_buf = _to_model(real[:, :ctx], device)                       # [B, ctx, 3, 64, 64]
    act_t = torch.as_tensor(actions, dtype=torch.long, device=device)
    it = range(ctx, T)
    if progress:
        from tqdm import tqdm
        it = tqdm(it, desc=f"{game} rollout", mininterval=30)
    with torch.no_grad():
        for t in it:
            x, _ = sampler.sample(obs_buf, act_t[:, t - ctx:t])        # [B, 3, 64, 64] in [-1, 1], 8-bit quantized
            frame = x.add(1).div(2).clamp(0, 1).permute(0, 2, 3, 1)    # [B, 64, 64, 3] in [0, 1]
            if post_step_hook is not None:
                out = post_step_hook(frame.cpu().numpy().astype(np.float32))
                frame = torch.as_tensor(np.asarray(out, dtype=np.float32), device=device)
            u8 = frame.mul(255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            gen[:, t] = u8
            # feed back exactly what was stored
            obs_buf = torch.cat([obs_buf[:, 1:], _to_model(u8[:, None], device)], dim=1)
    return gen[0] if single else gen


def _mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-leading-index MSE of uint8 frames scaled to [0, 1]; reduces the last 3 axes."""
    d = a.astype(np.float64) / 255.0 - b.astype(np.float64) / 255.0
    return (d ** 2).mean(axis=(-3, -2, -1))


def pairing_check(game: str, real: np.ndarray, actions: np.ndarray, starts=(0, 50, 100, 150), L: int = 12,
                  n_rep: int = 3, ctx: int = 4, device: str = "cpu") -> dict:
    """Alignment diagnostics on windows of length L cut from long real sequences (real [B,T,...], actions [B,T]).

    Rolls out open-loop from each window with (a) the true actions, (b) actions shifted by +1 / -1 step (what an
    off-by-one in the action convention would look like) and (c) uniformly random actions, n_rep torch seeds each.
    Returns mean MSEs: gen[ctx] vs real[ctx-1], real[ctx], real[ctx+1]; and mean MSE over steps ctx..L-1 per condition."""
    wr = np.concatenate([real[:, s:s + L] for s in starts])
    wa = np.concatenate([actions[:, s:s + L] for s in starts])
    n_act = num_actions(game)
    rng = np.random.default_rng(0)
    # shifted actions are edge-padded (not wrapped): shift+1 feeds a[t-5..t-2], shift-1 feeds a[t-3..t]
    sp1 = np.concatenate([wa[:, :1], wa[:, :-1]], axis=1)
    sm1 = np.concatenate([wa[:, 1:], wa[:, -1:]], axis=1)
    conds = {"true": wa, "shift+1": sp1, "shift-1": sm1,
             "random": rng.integers(0, n_act, size=wa.shape)}
    out: dict = {"game": game, "n_windows": int(len(wr)), "L": L, "n_rep": n_rep}
    first = {k: [] for k in ("gen4_vs_real3", "gen4_vs_real4", "gen4_vs_real5")}
    for name, acts in conds.items():
        vals, ctx_ok = [], True
        for rep in range(n_rep):
            g = rollout_world_model(game, wr, acts, ctx=ctx, seed=rep, device=device)
            ctx_ok &= bool((g[:, :ctx] == wr[:, :ctx]).all())
            vals.append(_mse(g[:, ctx:], wr[:, ctx:]).mean())
            if name == "true":
                for k, dt in zip(first, (-1, 0, 1)):
                    first[k].append(_mse(g[:, ctx], wr[:, ctx + dt]).mean())
        out[f"mse_{name}"] = float(np.mean(vals))
        out["ctx_equal"] = out.get("ctx_equal", True) and ctx_ok
    out.update({k: float(np.mean(v)) for k, v in first.items()})
    # baseline: how different consecutive real frames are at the same position
    out["real4_vs_real3"] = float(_mse(wr[:, ctx], wr[:, ctx - 1]).mean())
    return out


def replay_events(game: str, seed: int, actions: np.ndarray) -> dict[str, np.ndarray]:
    """Replay a recorded real episode (deterministic given seed and actions) and return per-step events aligned with
    the frames: ``lives[t]`` (lives shown in frame t), ``reward[t]`` and ``life_loss[t]`` (reward / life loss incurred
    on the transition into frame t; 0 for t = 0), plus the replayed ``frames`` [T,64,64,3]. No torch needed."""
    env = make_env(game)
    T = len(actions)
    frames = np.empty((T, 64, 64, 3), dtype=np.uint8)
    lives = np.zeros(T, dtype=np.int64)
    reward = np.zeros(T, dtype=np.float64)
    life_loss = np.zeros(T, dtype=bool)
    try:
        frames[0], _ = env.reset(seed=int(seed))
        lives[0] = env.unwrapped.ale.lives()
        for t in range(1, T):
            frames[t], r, term, trunc, info = env.step(int(actions[t - 1]))
            if term or trunc:
                raise RuntimeError(f"{game} seed {seed}: episode ended at step {t} during replay")
            reward[t], life_loss[t] = r, bool(info["life_loss"])
            lives[t] = env.unwrapped.ale.lives()
    finally:
        env.close()
    return {"lives": lives, "reward": reward, "life_loss": life_loss, "frames": frames}
