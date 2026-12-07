#!/usr/bin/env python
"""RQ3 (S4): does a zero-phase spectral correction filter between world-model steps extend the stable horizon?

Experiment (per game, default Breakout):
  1. P_ref(r) = mean radial_power over real frames of *separate* reference sequences (seeds 2000..), so the reference never
     sees the test sequences (seeds 1000..).
  2. Test set: real frames + actions from diamond_io.collect_real (seeds 1000..1000+n-1).
  3. Two open-loop DIAMOND rollouts with the same torch seed: post_step_hook=None ("none") and
     make_spectral_hook(P_ref) ("spectral"). The hook is applied to every generated frame before it is stored AND fed back.
  4. metrics.paired_metrics + early_warning.auto_break(ssim) per (seq, condition); paired statistics.

Outputs: results/correction_{game}.csv, results/correction_metrics_{game}.csv, results/correction_summary_{game}.json,
results/correction_gain_{game}.csv, figures/fig5_correction.{pdf,png}. Intermediate arrays are cached in data/correction/.

Usage:
  python scripts/06_spectral_correction.py --game Breakout --n-seq 10 --T 300
  python scripts/06_spectral_correction.py --plot-only --game Breakout
  python scripts/06_spectral_correction.py --synthetic          # toy demo without DIAMOND (no torch needed)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spectral_forensics.correction import (  # noqa: E402
    _radial_power,
    apply_radial_gain,
    make_spectral_hook,
    radial_gain,
)
from spectral_forensics.spectra import BANDS, EPS  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "correction"
CONDITIONS = ["none", "spectral"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# Data generation (DIAMOND)
# ----------------------------------------------------------------------------------------------------------------------
def _cached(path: Path, fn, keys):
    if path.exists():
        z = np.load(path, allow_pickle=False)
        log(f"loaded cache {path.name}")
        return tuple(z[k] for k in keys)
    out = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dict(zip(keys, out)))
    log(f"saved cache {path.name}")
    return out


def generate(args) -> dict:
    from spectral_forensics import diamond_io

    game, T = args.game, args.T
    tag = f"{game}_T{T}"

    def ref():
        real, actions, seeds = diamond_io.collect_real(game, args.n_ref, T=T, seed0=args.ref_seed0, device=args.device)
        return real, actions, np.asarray(seeds)

    def test():
        real, actions, seeds = diamond_io.collect_real(game, args.n_seq, T=T, seed0=args.seed0, device=args.device)
        return real, actions, np.asarray(seeds)

    t0 = time.time()
    ref_real, _, ref_seeds = _cached(CACHE / f"{tag}_ref_n{args.n_ref}_s{args.ref_seed0}.npz", ref,
                                     ["real", "actions", "seeds"])
    real, actions, seeds = _cached(CACHE / f"{tag}_test_n{args.n_seq}_s{args.seed0}.npz", test,
                                   ["real", "actions", "seeds"])
    overlap = set(ref_seeds.tolist()) & set(seeds.tolist())
    assert not overlap, f"reference/test seed overlap: {overlap}"
    log(f"real data ready ({time.time() - t0:.0f}s): ref seeds {ref_seeds.tolist()}, test seeds {seeds.tolist()}")

    # P_ref from the reference sequences only (all frames, luminance, Hann-windowed radial power)
    P_ref = _radial_power(ref_real.reshape(-1, *ref_real.shape[-3:])).mean(axis=0)

    gens, gains, runtimes = {}, None, {}
    for cond in CONDITIONS:
        key = f"{tag}_gen_{cond}_n{args.n_seq}_s{args.seed0}_ts{args.torch_seed}"
        if cond == "spectral":
            key += f"_ref{args.n_ref}s{args.ref_seed0}_g{args.gmin:g}-{args.gmax:g}"
        path = CACHE / f"{key}.npz"
        hook = make_spectral_hook(P_ref, args.gmin, args.gmax) if cond == "spectral" else None
        if path.exists():
            z = np.load(path)
            gens[cond] = z["gen"]
            if cond == "spectral":
                gains = z["gains"]
            runtimes[cond] = float(z["runtime_s"])
            log(f"loaded cache {path.name}")
            continue
        log(f"rolling out DIAMOND, condition={cond}, B={len(real)}, T={T}")
        t0 = time.time()
        gen = diamond_io.rollout_world_model(
            game, real, actions, ctx=4, post_step_hook=hook, seed=args.torch_seed, device=args.device
        )
        rt = time.time() - t0
        # all per-frame gains actually applied, [n_frames, 33] (robust to the rollout chunking the batch)
        g = np.concatenate(hook.gains, axis=0) if hook is not None else np.zeros((0, 33))
        if hook is not None:
            n_exp = len(real) * (T - 4)
            if len(g) != n_exp:
                log(f"WARNING: hook saw {len(g)} frames, expected {n_exp}")
            gains = g
        np.savez_compressed(path, gen=gen, gains=g, runtime_s=rt)
        gens[cond] = gen
        runtimes[cond] = rt
        log(f"  done in {rt / 60:.1f} min")
    return dict(real=real, actions=actions, seeds=seeds, ref_seeds=ref_seeds, P_ref=P_ref, gens=gens, gains=gains,
                runtimes=runtimes)


# ----------------------------------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------------------------------
def wilcoxon_p(d: np.ndarray) -> float:
    from scipy.stats import wilcoxon

    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.all(d == 0):
        return float("nan")
    try:
        return float(wilcoxon(d, zero_method="wilcox").pvalue)
    except ValueError:
        return float("nan")


def analyse(game: str, real, gens, seeds, T: int, P_ref, gains, extra: dict) -> dict:
    from spectral_forensics.early_warning import auto_break
    from spectral_forensics.metrics import paired_metrics

    rows, mrows = [], []
    for cond in CONDITIONS:
        for i in range(len(real)):
            df = paired_metrics(real[i], gens[cond][i], game, i)
            df["condition"] = cond
            mrows.append(df)
            rows.append(dict(game=game, seq=i, condition=cond, auto_break=auto_break(df["ssim"].to_numpy())))
    brk = pd.DataFrame(rows, columns=["game", "seq", "condition", "auto_break"])
    met = pd.concat(mrows, ignore_index=True)
    brk.to_csv(RESULTS / f"correction_{game.lower()}.csv", index=False)
    met.to_csv(RESULTS / f"correction_metrics_{game.lower()}.csv", index=False, float_format="%.6g")
    log(f"wrote results/correction_{game.lower()}.csv and correction_metrics_{game.lower()}.csv")

    if gains is not None and np.size(gains):
        g = np.asarray(gains).reshape(-1, 33)  # [n_frames, 33]
        gdf = pd.DataFrame(dict(r=np.arange(33), gain_mean=g.mean(axis=0),
                                gain_q25=np.quantile(g, 0.25, axis=0), gain_q75=np.quantile(g, 0.75, axis=0),
                                frac_clipped_hi=(g >= extra.get("gmax", 2.0) - 1e-12).mean(axis=0),
                                frac_clipped_lo=(g <= extra.get("gmin", 0.5) + 1e-12).mean(axis=0), P_ref=P_ref))
        gdf.to_csv(RESULTS / f"correction_gain_{game.lower()}.csv", index=False, float_format="%.6g")

    summary = summarise(brk, met, T)
    # Cost of the filter itself: apply the hook once to real test frames (t >= 4) and measure SSIM / MSE to the original.
    summary["filter_on_real"] = filter_cost_on_real(real, P_ref)
    summary["filter_only_control"] = filter_only_control(game, real, P_ref, T, extra.get("gmin", 0.5),
                                                         extra.get("gmax", 2.0))
    summary["drift_floor_Pref_vs_real"] = drift_floor(real, P_ref)
    summary["note"] = ("drift is a manipulation check, not an outcome: the hook pushes each frame's spectrum toward "
                       "P_ref ~ P_real by construction. The stable horizon (auto_break on SSIM) and MSE are the outcomes.")
    summary.update(extra)
    write_json(RESULTS / f"correction_summary_{game.lower()}.json", summary)
    log(json.dumps({k: v for k, v in summary.items() if k != "per_seq"}, indent=1, default=float))
    return summary


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_json(path: Path, obj) -> None:
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=2)


def drift_floor(real: np.ndarray, P_ref: np.ndarray) -> float:
    """mean over test frames t >= 4 of drift(P_ref, P_real(t)): roughly the lowest drift a perfect P_ref-matcher gets."""
    from spectral_forensics.spectra import spectral_drift

    P = _radial_power(real[:, 4:].reshape(-1, *real.shape[-3:]))
    return float(spectral_drift(np.broadcast_to(P_ref, P.shape), P).mean())


def filter_only_control(game: str, real: np.ndarray, P_ref, T: int, gmin: float, gmax: float) -> dict:
    """Control that isolates the filter's own effect under feedback: a *perfect* world model that knows the true
    frame-to-frame change, gen[t] = quantise(hook(gen[t-1] + real[t] - real[t-1])). Without the hook this reproduces
    `real` exactly, so any degradation (and any auto_break) is caused by the filter alone."""
    from spectral_forensics.early_warning import auto_break
    from spectral_forensics.metrics import paired_metrics

    x = real.astype(np.float64) / 255.0
    hook = make_spectral_hook(P_ref, gmin, gmax)
    gen = x.copy()
    prev = x[:, 3]
    for t in range(4, T):
        nxt = np.clip(prev + x[:, t] - x[:, t - 1], 0, 1).astype(np.float32)
        nxt = np.round(hook(nxt).astype(np.float64) * 255) / 255
        gen[:, t] = nxt
        prev = nxt
    gen8 = np.round(gen * 255).astype(np.uint8)
    brks, ssim, mse, bright = [], [], [], []
    for i in range(len(real)):
        df = paired_metrics(real[i], gen8[i], game, i)
        brks.append(auto_break(df["ssim"].to_numpy()))
        w = df[df.t >= 4]
        ssim.append(w.ssim.mean())
        mse.append(w.mse.mean())
        bright.append(float(gen8[i, 4:].mean() / 255 - real[i, 4:].mean() / 255))
    b = np.where(np.isnan(brks), T, brks)
    return dict(description="perfect model (true frame deltas) + hook in the feedback loop, uint8 each step",
                break_median=float(np.median(b)), break_mean=float(np.mean(b)),
                n_censored=int(np.isnan(brks).sum()), ssim_mean=float(np.mean(ssim)), mse_mean=float(np.mean(mse)),
                brightness_shift_mean=float(np.mean(bright)))


def summarise(brk: pd.DataFrame, met: pd.DataFrame, T: int) -> dict:
    piv = brk.pivot(index="seq", columns="condition", values="auto_break")
    censored = piv.isna()
    b = piv.fillna(T)  # missing break = never broke within T → censored at T
    d = (b["spectral"] - b["none"]).to_numpy()
    win = met[(met.t >= 4) & (met.t < T)]
    md = win.groupby(["condition", "seq"]).agg(drift=("drift", "mean"), mse=("mse", "mean"), ssim=("ssim", "mean"))
    dd = (md.loc["spectral"]["drift"] - md.loc["none"]["drift"]).to_numpy()
    dm = (md.loc["spectral"]["mse"] - md.loc["none"]["mse"]).to_numpy()
    # early-window (t in [4, 30]) drift, before most rollouts break
    early = met[(met.t >= 4) & (met.t <= 30)].groupby(["condition", "seq"])["drift"].mean()
    de = (early.loc["spectral"] - early.loc["none"]).to_numpy()
    # sensitivity of the horizon to the SSIM threshold (the contract's auto_break uses 0.5)
    from spectral_forensics.early_warning import auto_break

    sens = {}
    for th in (0.9, 0.8, 0.7, 0.6):
        res = {}
        for c in CONDITIONS:
            bs = np.array([auto_break(g.sort_values("t")["ssim"].to_numpy(), thresh=th)
                           for _, g in met[met.condition == c].groupby("seq")])
            res[c] = dict(n_broke=int(np.isfinite(bs).sum()), median_censored=float(np.median(np.where(np.isnan(bs), T, bs))))
        sens[f"ssim<{th}"] = res
    return dict(
        T=T,
        n_seq=int(len(piv)),
        horizon_threshold_sensitivity=sens,
        censoring=("a missing auto_break (never broke within T) is set to T; note auto_break can only fire at "
                   "t <= T-10 (10-step persistence window), and Wilcoxon on censored data is approximate"),
        n_nonzero_break_pairs=int((d != 0).sum()),
        n_censored={c: int(censored[c].sum()) for c in CONDITIONS},
        break_none_mean=float(b["none"].mean()), break_spectral_mean=float(b["spectral"].mean()),
        break_none_median=float(b["none"].median()), break_spectral_median=float(b["spectral"].median()),
        delta_break_mean=float(np.mean(d)), delta_break_median=float(np.median(d)),
        wilcoxon_p_break=wilcoxon_p(d),
        n_improved=int((d > 0).sum()), n_unchanged=int((d == 0).sum()), n_worse=int((d < 0).sum()),
        mean_drift_none=float(md.loc["none"]["drift"].mean()), mean_drift_spectral=float(md.loc["spectral"]["drift"].mean()),
        delta_mean_drift_mean=float(np.mean(dd)), wilcoxon_p_drift=wilcoxon_p(dd),
        n_drift_lower=int((dd < 0).sum()),
        mean_mse_none=float(md.loc["none"]["mse"].mean()), mean_mse_spectral=float(md.loc["spectral"]["mse"].mean()),
        delta_mean_mse_mean=float(np.mean(dm)), wilcoxon_p_mse=wilcoxon_p(dm),
        early_drift_none=float(early.loc["none"].mean()), early_drift_spectral=float(early.loc["spectral"].mean()),
        wilcoxon_p_early_drift=wilcoxon_p(de),
        per_seq=dict(break_none=b["none"].tolist(), break_spectral=b["spectral"].tolist(),
                     mean_drift_none=md.loc["none"]["drift"].tolist(),
                     mean_drift_spectral=md.loc["spectral"]["drift"].tolist()),
    )


def filter_cost_on_real(real: np.ndarray, P_ref: np.ndarray) -> dict:
    from skimage.metrics import structural_similarity

    from spectral_forensics.correction import _radial_power as rp

    allx = real[:, 4:].reshape(-1, *real.shape[-3:])
    idx = np.linspace(0, len(allx) - 1, min(len(allx), 300)).astype(int)
    x = allx[idx].astype(np.float64) / 255.0
    g = radial_gain(P_ref, rp(x))
    y = apply_radial_gain(x, g)
    yq = np.round(y * 255) / 255
    lum = lambda a: 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]  # noqa: E731
    ss = [structural_similarity(lum(x[i]), lum(yq[i]), data_range=1.0) for i in range(len(x))]
    return dict(ssim_mean=float(np.mean(ss)), ssim_min=float(np.min(ss)), mse_mean=float(np.mean((yq - x) ** 2)),
                gain_mean_by_band={k: float(g[:, lo:hi].mean()) for k, (lo, hi) in BANDS.items()})


# ----------------------------------------------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------------------------------------------
def plot(game: str, out_name: str | None = None, met=None, brk=None, gdf=None, T=None, title_note=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        from spectral_forensics.plotting import setup_style

        setup_style()
    except Exception:
        pass
    g = game.lower()
    out_name = out_name or ("fig5_correction" if g == "breakout" else f"fig5_correction_{g}")
    met = met if met is not None else pd.read_csv(RESULTS / f"correction_metrics_{g}.csv")
    brk = brk if brk is not None else pd.read_csv(RESULTS / f"correction_{g}.csv")
    if gdf is None and (RESULTS / f"correction_gain_{g}.csv").exists():
        gdf = pd.read_csv(RESULTS / f"correction_gain_{g}.csv")
    T = T or int(met.t.max()) + 1
    from spectral_forensics.plotting import COLORS
    colors = {c: COLORS[c] for c in ("none", "spectral")}  # shared with fig5_correction_horizons

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    for ax, metric, lab in [(axes[0], "drift", "spectral drift $D(t)$"), (axes[1], "mse", "pixel MSE")]:
        for cond in CONDITIONS:
            m = met[met.condition == cond].pivot(index="t", columns="seq", values=metric)
            m = m[m.index >= 4]
            med, q1, q3 = m.median(axis=1), m.quantile(0.25, axis=1), m.quantile(0.75, axis=1)
            ax.plot(m.index, med, color=colors[cond], label=cond, lw=1.5)
            ax.fill_between(m.index, q1, q3, color=colors[cond], alpha=0.25, lw=0)
        ax.set_xlabel("step $t$")
        ax.set_ylabel(lab)
        ax.legend(frameon=False)
    axes[0].set_title("(a) drift: median, IQR band")
    axes[1].set_title("(a′) MSE: median, IQR band")

    ax = axes[2]
    piv = brk.pivot(index="seq", columns="condition", values="auto_break")
    cens = piv.isna()
    all_censored = bool(cens.to_numpy().all())
    if all_censored:  # break step carries no information: show paired mean SSIM over t in [4, T) instead
        b = met[met.t >= 4].groupby(["seq", "condition"])["ssim"].mean().unstack("condition")
        ylab, ttl = "mean SSIM, $t\\in[4,T)$", f"(b) no SSIM<0.5 break in any run (all censored at T={T});\npaired mean SSIM"
    else:
        b = piv.fillna(T)
        ylab, ttl = "SSIM<0.5 break step", "(b) paired SSIM<0.5 break steps (▲ = censored at T)"
    for s in b.index:
        d = b.loc[s, "spectral"] - b.loc[s, "none"]
        c = "#2a9d47" if d > 0 else ("#c03030" if d < 0 else "0.5")
        ax.plot([0, 1], [b.loc[s, "none"], b.loc[s, "spectral"]], color=c, lw=1, alpha=0.8)
        for x, cond in enumerate(CONDITIONS):
            ax.scatter([x], [b.loc[s, cond]], color=colors[cond], s=18, zorder=3,
                       marker="^" if (cens.loc[s, cond] and not all_censored) else "o")
    ax.set_xticks([0, 1], CONDITIONS)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel(ylab)
    ax.set_title(ttl, fontsize=9 if all_censored else None)

    ax = axes[3]
    for name, (lo, hi) in BANDS.items():
        ax.axvspan(lo - 0.5, hi - 0.5, color={"low": "0.93", "mid": "0.86", "high": "0.79"}[name], lw=0)
        ax.text((lo + hi) / 2 - 0.5, 0.02, name, ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=8)
    if gdf is not None:
        ax.plot(gdf.r[1:], gdf.gain_mean[1:], color=colors["spectral"], lw=1.5, label="mean gain")
        ax.fill_between(gdf.r[1:], gdf.gain_q25[1:], gdf.gain_q75[1:], color=colors["spectral"], alpha=0.25, lw=0)
    ax.axhline(1.0, color="k", lw=0.7, ls=":")
    ax.set_yscale("log", base=2)
    ax.set_ylim(0.45, 2.2)
    ax.set_xlim(0.5, 32.5)
    ax.set_xlabel("radial frequency $r$ (cycles / 64 px)")
    ax.set_ylabel(r"gain $\sqrt{P_{ref}/P_{gen}}$ (clipped)")
    ax.set_title("(c) applied radial gain")
    if title_note:
        fig.suptitle(title_note, fontsize=9)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{out_name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote figures/{out_name}.pdf/png")


# ----------------------------------------------------------------------------------------------------------------------
# Synthetic demonstration (no DIAMOND): a toy autoregressive "world model" that knows the true motion but blurs and adds
# noise at each step, so its errors compound through feedback, like an open-loop rollout.
# ----------------------------------------------------------------------------------------------------------------------
def toy_game(T: int, rng) -> np.ndarray:
    """Breakout-like 64x64 RGB uint8 video: brick rows, a paddle tracking a bouncing ball."""
    frames = np.zeros((T, 64, 64, 3), np.float64)
    by, bx = rng.uniform(30, 40), rng.uniform(10, 54)
    vy, vx = rng.choice([-1.5, 1.5]), rng.choice([-1.2, 1.2])
    brick_cols = [(200, 72, 72), (198, 108, 58), (180, 122, 48), (162, 162, 42), (72, 160, 72), (66, 72, 200)]
    for t in range(T):
        f = np.zeros((64, 64, 3)) + 0.0
        f[:, :2] = f[:, -2:] = f[:2, :] = 142 / 255
        for k, c in enumerate(brick_cols):
            f[10 + 2 * k: 12 + 2 * k, 2:-2] = np.array(c) / 255
        px = int(np.clip(bx - 4, 2, 54))
        f[58:60, px: px + 8] = np.array((200, 72, 72)) / 255
        f[int(by): int(by) + 2, int(bx): int(bx) + 1] = np.array((200, 72, 72)) / 255
        frames[t] = f
        by, bx = by + vy, bx + vx
        if by < 23 or by > 56:
            vy = -vy
        if bx < 3 or bx > 60:
            vx = -vx
    return np.round(frames * 255).astype(np.uint8)


def toy_rollout(real: np.ndarray, rng, hook=None, sigma=0.35, noise=0.002, semantic_p=0.0) -> np.ndarray:
    """gen[t] = clip(blur(gen[t-1] + (real[t] - real[t-1])) + noise), optionally with a 'semantic' error (the motion
    update applied at a wrong offset) with probability semantic_p. The hook is applied before storage and feedback."""
    from scipy.ndimage import gaussian_filter

    x = real.astype(np.float64) / 255.0
    gen = x.copy()
    prev = x[3].copy()
    off = np.zeros(2, int)
    for t in range(4, len(x)):
        delta = x[t] - x[t - 1]
        if semantic_p and rng.random() < semantic_p:
            off += rng.integers(-1, 2, size=2)
        delta = np.roll(delta, tuple(off), axis=(0, 1))
        nxt = gaussian_filter(prev + delta, sigma=(sigma, sigma, 0), mode="wrap")
        nxt = np.clip(nxt + noise * rng.standard_normal(nxt.shape), 0, 1)
        if hook is not None:
            nxt = hook(nxt[None].astype(np.float32))[0].astype(np.float64)
        gen[t] = nxt
        prev = nxt
    return np.round(gen * 255).astype(np.uint8)


def synthetic(args) -> None:
    from skimage.metrics import structural_similarity

    T, n = args.T, args.n_seq
    rng = np.random.default_rng(0)
    ref = np.stack([toy_game(T, np.random.default_rng(2000 + i)) for i in range(args.n_ref)])
    P_ref = _radial_power(ref.reshape(-1, 64, 64, 3)).mean(axis=0)
    lum = lambda a: 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]  # noqa: E731
    rows, mrows, gains = [], [], []
    for scen, sem in [("blur+noise", 0.0), ("blur+noise+semantic", 0.03)]:
        for i in range(n):
            real = toy_game(T, np.random.default_rng(1000 + i))
            for cond in CONDITIONS:
                hook = make_spectral_hook(P_ref, args.gmin, args.gmax) if cond == "spectral" else None
                gen = toy_rollout(real, np.random.default_rng(10_000 + i), hook=hook, semantic_p=sem)
                if hook is not None and scen == "blur+noise":
                    gains.append(np.concatenate(hook.gains))
                rf, gf = real / 255.0, gen / 255.0
                Pr, Pg = _radial_power(rf), _radial_power(gf)
                drift = np.mean(np.abs(np.log(Pg[:, 1:] + EPS) - np.log(Pr[:, 1:] + EPS)), axis=1)
                ssim = np.array([structural_similarity(lum(rf[t]), lum(gf[t]), data_range=1.0) for t in range(T)])
                mse = np.mean((gf - rf) ** 2, axis=(1, 2, 3))
                brk = next((t for t in range(4, T - 9) if np.all(ssim[t: t + 10] < 0.5)), np.nan)
                rows.append(dict(scenario=scen, seq=i, condition=cond, auto_break=brk))
                mrows.append(pd.DataFrame(dict(scenario=scen, seq=i, condition=cond, t=np.arange(T), mse=mse,
                                               ssim=ssim, drift=drift)))
    brk = pd.DataFrame(rows)
    met = pd.concat(mrows, ignore_index=True)
    brk.to_csv(RESULTS / "correction_synthetic.csv", index=False)
    met.to_csv(RESULTS / "correction_synthetic_metrics.csv", index=False, float_format="%.5g")
    g = np.concatenate(gains)
    gdf = pd.DataFrame(dict(r=np.arange(33), gain_mean=g.mean(0), gain_q25=np.quantile(g, 0.25, 0),
                            gain_q75=np.quantile(g, 0.75, 0)))
    out = {}
    for scen in brk.scenario.unique():
        s = summarise(brk[brk.scenario == scen].drop(columns="scenario"), met[met.scenario == scen], T)
        s.pop("per_seq")
        out[scen] = s
    out["filter_on_real"] = filter_cost_on_real(np.stack([toy_game(T, np.random.default_rng(1000 + i)) for i in range(n)]),
                                                P_ref)
    out["filter_only_control"] = filter_only_control(
        "Synthetic", np.stack([toy_game(T, np.random.default_rng(1000 + i)) for i in range(n)]), P_ref, T,
        args.gmin, args.gmax)
    out["toy_model"] = "gen[t] = clip(blur_0.35px(gen[t-1] + real[t]-real[t-1]) + N(0, 0.002^2)); semantic: p=0.03 offset"
    write_json(RESULTS / "correction_synthetic_summary.json", out)
    log(json.dumps(out, indent=1, default=float))
    plot("synthetic", "fig5_correction_synthetic", met=met[met.scenario == "blur+noise"],
         brk=brk[brk.scenario == "blur+noise"].drop(columns="scenario"), gdf=gdf, T=T,
         title_note="Synthetic demo: toy autoregressive model (blur σ=0.35 px + noise σ=0.002 per step), no DIAMOND")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", default="Breakout")
    ap.add_argument("--n-seq", type=int, default=10)
    ap.add_argument("--n-ref", type=int, default=5)
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--ref-seed0", type=int, default=2000)
    ap.add_argument("--torch-seed", type=int, default=0)
    ap.add_argument("--gmin", type=float, default=0.5)
    ap.add_argument("--gmax", type=float, default=2.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    if args.synthetic:
        synthetic(args)
        return
    if args.plot_only:
        plot(args.game)
        return
    d = generate(args)
    extra = dict(game=args.game, test_seeds=d["seeds"].tolist(), ref_seeds=d["ref_seeds"].tolist(),
                 torch_seed=args.torch_seed, gmin=args.gmin, gmax=args.gmax,
                 runtime_min={k: v / 60 for k, v in d["runtimes"].items()}, cpu_count=os.cpu_count())
    analyse(args.game, d["real"], d["gens"], d["seeds"], args.T, d["P_ref"], d["gains"], extra)
    plot(args.game)


if __name__ == "__main__":
    main()
