#!/usr/bin/env python
"""RQ3 horizons with the report's break labels (owner: S5).

`scripts/06_spectral_correction.py` measured the RQ3 horizon only with the contract's SSIM < 0.5 rule, which never fires
on DIAMOND rollouts. This script re-measures the horizon of every cached RQ3 rollout (data/correction/) with the labels
the rest of the report uses (docs/CONTRACT.md §4):

* ``ctrl_break`` (primary): ``tracking.object_break`` restricted to the object the actions drive (Breakout ``paddle``,
  Pong ``agent_paddle``, Boxing ``white_boxer``), d = 4 px, 10-step persistence; plus ``ctrl_break_d3/_d6/_d8``.
* ``object_break`` (secondary): the same rule over all key objects, d = 4 px.
* ``auto_break_chance`` (secondary): ``early_warning.auto_break(ssim, thresh=chance_g)``, with the per-game chance SSIM
  from results/break_thresholds.json (SSIM on luminance, data_range 1, as in metrics.paired_metrics).

Real and generated videos are tracked independently with ``tracking.track_pair`` (no pixel-similarity metric is used for
the object labels). A missing break (never broke within T) is censored at T for the paired statistics; because of the
10-step persistence window a break can only start at t <= T - 10, so T is a strict upper bound for an observed break.

Outputs: results/correction_breaks_{game}.csv (game, seq, condition, label columns), results/correction_breaks_summary.json,
figures/fig5_correction_horizons.{pdf,png}, figures/fig5_correction_boxing_frames.{pdf,png} (frame strip, Boxing seq 0).

Usage:
  python scripts/06b_correction_breaks.py                      # all games with cached rollouts
  python scripts/06b_correction_breaks.py --games Boxing --T 500
  python scripts/06b_correction_breaks.py --plot-only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spectral_forensics.early_warning import auto_break  # noqa: E402
from spectral_forensics.tracking import object_break, track_pair  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "correction"
GAMES = ["Breakout", "Pong", "Boxing"]
CONDITIONS = ["none", "spectral"]
CONTROLLED = {"Breakout": ["paddle"], "Pong": ["agent_paddle"], "Boxing": ["white_boxer"]}  # = scripts/03c
CTRL_DS = {"ctrl_break": 4.0, "ctrl_break_d3": 3.0, "ctrl_break_d6": 6.0, "ctrl_break_d8": 8.0}
LABELS = list(CTRL_DS) + ["object_break", "auto_break_chance"]
PERSIST = 10


# ----------------------------------------------------------------------------------------------------------------------
# Labels for one paired sequence
# ----------------------------------------------------------------------------------------------------------------------
def ssim_series(real: np.ndarray, gen: np.ndarray) -> np.ndarray:
    """Per-step SSIM on luminance (data_range 1.0, default window), as in metrics.paired_metrics."""
    from skimage.metrics import structural_similarity

    from spectral_forensics.spectra import to_luma

    a, b = to_luma(real), to_luma(gen)
    return np.array([structural_similarity(a[t], b[t], data_range=1.0) for t in range(len(a))])


def sequence_labels(real: np.ndarray, gen: np.ndarray, game: str, seq: int, chance_ssim: float,
                    tracks: pd.DataFrame | None = None) -> dict:
    """All break labels for one (real, gen) pair, uint8 [T, 64, 64, 3]. NaN = no break within T."""
    tr = tracks if tracks is not None else track_pair(real, gen, game, seq)
    ctrl = tr[tr.obj.isin(CONTROLLED[game])]
    out = {c: object_break(ctrl, d=d, persist=PERSIST)[0] for c, d in CTRL_DS.items()}
    ob, obj = object_break(tr, d=4.0, persist=PERSIST)
    out["object_break"] = ob
    out["object_break_obj"] = obj if obj is not None else ""
    out["auto_break_chance"] = auto_break(ssim_series(real, gen), thresh=chance_ssim, persist=PERSIST)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Paired statistics
# ----------------------------------------------------------------------------------------------------------------------
def wilcoxon_p(d: np.ndarray) -> float | None:
    """Two-sided Wilcoxon signed-rank p over paired differences (zero differences dropped, 'wilcox'); None if all zero."""
    from scipy.stats import wilcoxon

    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.all(d == 0):
        return None
    try:
        return float(wilcoxon(d, zero_method="wilcox").pvalue)
    except ValueError:
        return None


def paired_summary(df: pd.DataFrame, label: str, T: int) -> dict:
    """df: rows (seq, condition, label) for one game. Missing breaks are censored at T."""
    piv = df.pivot(index="seq", columns="condition", values=label)[CONDITIONS]
    cens = piv.isna()
    b = piv.fillna(T).astype(float)
    d = (b["spectral"] - b["none"]).to_numpy()
    both_cens = (cens["none"] & cens["spectral"]).to_numpy()
    return {
        "n_seq": int(len(piv)),
        "n_broken": {c: int((~cens[c]).sum()) for c in CONDITIONS},
        "median_break_observed": {c: (float(piv[c].median()) if (~cens[c]).any() else None) for c in CONDITIONS},
        "median_censored": {c: float(b[c].median()) for c in CONDITIONS},
        "mean_censored": {c: float(b[c].mean()) for c in CONDITIONS},
        "delta_median": float(np.median(d)),
        "delta_mean": float(np.mean(d)),
        "n_improved": int((d > 0).sum()),
        "n_unchanged": int((d == 0).sum()),
        "n_worse": int((d < 0).sum()),
        "n_both_censored": int(both_cens.sum()),
        "wilcoxon_p": wilcoxon_p(d),
        "per_seq": {"none": b["none"].tolist(), "spectral": b["spectral"].tolist(),
                    "censored_none": cens["none"].tolist(), "censored_spectral": cens["spectral"].tolist()},
    }


# ----------------------------------------------------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------------------------------------------------
def cache_paths(game: str, T: int, n_seq: int, seed0: int = 1000, torch_seed: int = 0, n_ref: int = 5,
                ref_seed0: int = 2000, gmin: float = 0.5, gmax: float = 2.0) -> dict[str, Path]:
    """File names written by scripts/06_spectral_correction.py:generate()."""
    tag = f"{game}_T{T}"
    base = f"{tag}_gen_{{}}_n{n_seq}_s{seed0}_ts{torch_seed}"
    return {
        "test": CACHE / f"{tag}_test_n{n_seq}_s{seed0}.npz",
        "ref": CACHE / f"{tag}_ref_n{n_ref}_s{ref_seed0}.npz",
        "none": CACHE / f"{base.format('none')}.npz",
        "spectral": CACHE / f"{base.format('spectral')}_ref{n_ref}s{ref_seed0}_g{gmin:g}-{gmax:g}.npz",
    }


def run_game(game: str, T: int, n_seq: int, chance: float) -> pd.DataFrame:
    p = cache_paths(game, T, n_seq)
    missing = [str(v) for k, v in p.items() if k != "ref" and not v.exists()]
    if missing:
        raise FileNotFoundError(f"{game}: missing cached rollouts {missing}; run 06_spectral_correction.py first")
    z = np.load(p["test"])
    real, seeds = z["real"], z["seeds"]
    ref_seeds = np.load(p["ref"])["seeds"] if p["ref"].exists() else np.array([])
    assert not set(ref_seeds.tolist()) & set(seeds.tolist()), "reference/test seed overlap"
    rows = []
    for cond in CONDITIONS:
        gen = np.load(p[cond])["gen"]
        assert gen.shape == real.shape, (gen.shape, real.shape)
        assert np.array_equal(gen[:, :4], real[:, :4]), f"{game}/{cond}: context frames differ"
        for i in range(len(real)):
            lab = sequence_labels(real[i], gen[i], game, i, chance)
            rows.append({"game": game, "seq": i, "seed": int(seeds[i]), "condition": cond, **lab})
            print(f"  {game} seq {i} {cond}: " + ", ".join(f"{k}={lab[k]}" for k in ("ctrl_break", "object_break",
                                                                                    "auto_break_chance")), flush=True)
    cols = ["game", "seq", "seed", "condition"] + LABELS + ["object_break_obj"]
    return pd.DataFrame(rows)[cols]


def main_rollout_agreement(df: pd.DataFrame, game: str) -> dict | None:
    """Compare the 'none' labels with the main RQ1/RQ2 rollouts (results/break_labels.csv, same seeds 1000..).
    Different torch seeds/batches, so exact agreement is not expected; this is a consistency check only."""
    path = RESULTS / "break_labels.csv"
    if not path.exists():
        return None
    bl = pd.read_csv(path)
    bl = bl[bl.game == game].set_index("seq")
    none = df[df.condition == "none"].set_index("seq")
    out = {}
    for lab in ("ctrl_break", "object_break", "auto_break_chance"):
        if lab not in bl.columns:
            continue
        common = none.index.intersection(bl.index)
        a, b = none.loc[common, lab], bl.loc[common, lab]
        out[lab] = {"n_broken_here": int(a.notna().sum()), "n_broken_main": int(b.notna().sum()),
                    "n_same_broken_status": int((a.notna() == b.notna()).sum()), "n": int(len(common))}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------------------------------------------
def plot(summary: dict, label: str = "ctrl_break", out_name: str = "fig5_correction_horizons") -> None:
    import matplotlib.pyplot as plt

    from spectral_forensics.plotting import COLORS, FULL_W, savefig, setup_style

    setup_style()
    games = [g for g in GAMES if g in summary["games"]]
    fig, axes = plt.subplots(1, len(games), figsize=(FULL_W, 2.3), squeeze=False)
    T = summary["T"]
    for ax, g in zip(axes[0], games):
        s = summary["games"][g]["labels"][label]
        ps = s["per_seq"]
        rng = np.random.default_rng(0)
        for i in range(s["n_seq"]):
            y0, y1 = ps["none"][i], ps["spectral"][i]
            jit = rng.uniform(-0.008, 0.008) * max(ps["none"] + ps["spectral"]) if (y0 == y1) else 0.0
            c = "#2a9d47" if y1 > y0 else ("#c03030" if y1 < y0 else "0.6")
            ax.plot([0, 1], [y0 + jit, y1 + jit], color=c, lw=0.9, alpha=0.85)
            for x, cond, y in ((0, "none", y0), (1, "spectral", y1)):
                cen = ps[f"censored_{cond}"][i]
                ax.scatter([x], [y + jit], s=16 if not cen else 22, marker="^" if cen else "o", zorder=3,
                           facecolor="white" if cen else COLORS[cond], edgecolor=COLORS[cond], linewidth=0.8)
        for x, cond in enumerate(CONDITIONS):
            ax.plot([x - 0.18, x + 0.18], [s["median_censored"][cond]] * 2, color="k", lw=1.6, zorder=4)
        p = s["wilcoxon_p"]
        ptxt = "p = n/a" if p is None else f"p = {p:.3g}"
        ax.set_title(f"{g}: broken {s['n_broken']['none']}/{s['n_seq']} → {s['n_broken']['spectral']}/{s['n_seq']}\n"
                     f"↑{s['n_improved']} ={s['n_unchanged']} ↓{s['n_worse']}, {ptxt}", fontsize=7.5)
        ax.set_xticks([0, 1], CONDITIONS)
        ax.set_xlim(-0.35, 1.35)
        ymax = max(ps["none"] + ps["spectral"])
        if ymax >= T:
            ax.axhline(T, color="0.5", lw=0.6, ls=":")
        ax.set_ylim(0, ymax * 1.08)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("controlled-object break step" if label == "ctrl_break" else f"{label} step")
    fig.tight_layout()
    savefig(fig, out_name)
    plt.close(fig)
    print(f"wrote figures/{out_name}.pdf/png")


def plot_frames(game: str = "Boxing", seq: int = 0, T: int = 500, n_seq: int = 10,
                ts=(4, 15, 30, 45, 60, 100, 200, 400), out_name: str = "fig5_correction_boxing_frames") -> None:
    """Contact strip of real / none / spectral frames for one cached sequence."""
    import matplotlib.pyplot as plt

    from spectral_forensics.plotting import FULL_W, savefig, setup_style

    p = cache_paths(game, T, n_seq)
    if not p["spectral"].exists():
        return
    vids = [("real", np.load(p["test"])["real"]), ("none", np.load(p["none"])["gen"]),
            ("spectral", np.load(p["spectral"])["gen"])]
    setup_style()
    fig, ax = plt.subplots(3, len(ts), figsize=(FULL_W, 2.6))
    for j, t in enumerate(ts):
        for i, (lab, v) in enumerate(vids):
            a = ax[i, j]
            a.imshow(v[seq, t], interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
            if j == 0:
                a.set_ylabel(lab)
        ax[0, j].set_title(f"t = {t}")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    savefig(fig, out_name)
    plt.close(fig)
    print(f"wrote figures/{out_name}.pdf/png")


# ----------------------------------------------------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def filter_pass_below_chance(game: str, T: int, n_seq: int, chance: float, every: int = 5) -> dict | None:
    """One filter pass on real test frames (t >= 4, every `every`-th frame), P_ref from the reference cache, uint8
    re-quantised: the fraction of frames whose luma SSIM to the original is already below the chance threshold. This is
    how much of an early auto_break_chance in the spectral condition the filter's own ringing can explain."""
    from spectral_forensics.correction import _radial_power, apply_radial_gain, radial_gain

    p = cache_paths(game, T, n_seq)
    if not p["ref"].exists():
        return None
    real = np.load(p["test"])["real"][:, 4:].reshape(-1, 64, 64, 3)[::every]
    P_ref = _radial_power(np.load(p["ref"])["real"].reshape(-1, 64, 64, 3)).mean(axis=0)
    x = real / 255.0
    y = np.round(apply_radial_gain(x, radial_gain(P_ref, _radial_power(x))) * 255) / 255
    s = ssim_series(x, y)
    return {"n_frames": int(len(s)), "frac_below_chance": float((s < chance).mean()), "ssim_mean": float(s.mean())}


def summarise(frames: dict[str, pd.DataFrame], T: int, thresholds: dict) -> dict:
    out = {
        "T": T,
        "persist": PERSIST,
        "controlled_object": {g: CONTROLLED[g][0] for g in frames},
        "censoring": (f"A missing break (no break within T={T}) is censored at T={T} for the medians, the paired "
                      f"difference (spectral - none) and the Wilcoxon test. A break needs {PERSIST} persistent steps, "
                      f"so an observed break is always < T; a censored value is a lower bound on the horizon, and "
                      f"Wilcoxon on censored data is approximate."),
        "test": "two-sided Wilcoxon signed-rank on spectral - none, zero differences dropped (zero_method='wilcox')",
        "games": {},
    }
    for g, df in frames.items():
        out["games"][g] = {
            "chance_ssim": thresholds[g]["chance_ssim"],
            "labels": {lab: paired_summary(df, lab, T) for lab in LABELS},
            "object_break_trigger": {c: df[df.condition == c].object_break_obj.replace("", np.nan).dropna()
                                     .value_counts().to_dict() for c in CONDITIONS},
            "none_vs_main_rollouts": main_rollout_agreement(df, g),
            "filter_one_pass_on_real": filter_pass_below_chance(g, T, int(df.seq.nunique()),
                                                                thresholds[g]["chance_ssim"]),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", default=GAMES)
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--n-seq", type=int, default=10)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        plot(json.loads((RESULTS / "correction_breaks_summary.json").read_text()))
        plot_frames()
        return
    thresholds = json.loads((RESULTS / "break_thresholds.json").read_text())
    frames = {}
    for g in args.games:
        if not cache_paths(g, args.T, args.n_seq)["spectral"].exists():
            print(f"skip {g}: no cached rollouts")
            continue
        print(f"{g}: tracking {args.n_seq} seqs x {len(CONDITIONS)} conditions", flush=True)
        df = run_game(g, args.T, args.n_seq, thresholds[g]["chance_ssim"])
        df.to_csv(RESULTS / f"correction_breaks_{g.lower()}.csv", index=False)
        frames[g] = df
    summary = summarise(frames, args.T, thresholds)
    (RESULTS / "correction_breaks_summary.json").write_text(json.dumps(_clean(summary), indent=2))
    for g, s in summary["games"].items():
        for lab in ("ctrl_break", "object_break", "auto_break_chance"):
            x = s["labels"][lab]
            print(f"{g:9s} {lab:18s} broken {x['n_broken']}  median(cens) {x['median_censored']}  "
                  f"d_med {x['delta_median']:+.1f}  +{x['n_improved']}/={x['n_unchanged']}/-{x['n_worse']}  "
                  f"p={x['wilcoxon_p']}")
    plot(summary)
    plot_frames()


if __name__ == "__main__":
    main()
