#!/usr/bin/env python
"""Core figures and summary numbers for RQ1 / RQ2 (owner: integrator).

Inputs (docs/CONTRACT.md §2.2): results/metrics_{game}.csv, results/break_labels.csv,
results/mean_spectra_{game}.npz.
Outputs:
  figures/fig1_drift_vs_horizon.{pdf,png}   RQ1: P_gen/P_real by radius over horizon + D(t) vs MSE
  figures/fig2_band_corr_map.{pdf,png}      RQ1: band x horizon correlation map + band-share log ratio
  figures/fig3_lead_times.{pdf,png}         RQ2: early-warning lead times per metric (+ k sweep)
  figures/figS1_temporal_spectrum.{pdf,png} temporal flicker index gen vs real
  figures/figS2_upsampling_peaks.{pdf,png}  mean 2D log spectra and gen-real difference with detected peaks
  results/summary_core.json                 every number quoted in the RQ1/RQ2 report sections
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

from spectral_forensics import early_warning as ew
from spectral_forensics.plotting import COLORS, savefig, setup_style
from spectral_forensics.spectra import BANDS, find_periodic_peaks

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BAND_NAMES = ["low", "mid", "high"]
RQ2_METRICS = ["mse", "ssim", "drift", "corr_low", "corr_mid", "corr_high", "share_high_gen", "flicker_gen"]
METRIC_LABELS = {
    "mse": "pixel MSE", "ssim": "SSIM", "drift": "spectral drift $D(t)$",
    "corr_low": "corr (low band)", "corr_mid": "corr (mid band)", "corr_high": "corr (high band)",
    "share_high_gen": "high-band share", "flicker_gen": "flicker index",
}
BAND_FAIL_CORR = 0.5      # band "fails" when its correlation stays below this ...
BAND_FAIL_PERSIST = 5     # ... for this many consecutive steps


def _color(key: str, i: int = 0) -> str:
    if key in COLORS:
        return COLORS[key]
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return cyc[i % len(cyc)]


def load(games: list[str]):
    metrics = {g: pd.read_csv(RES / f"metrics_{g}.csv") for g in games}
    labels = pd.read_csv(RES / "break_labels.csv")
    spectra = {g: dict(np.load(RES / f"mean_spectra_{g}.npz")) for g in games}
    return metrics, labels, spectra


def effective_break(labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels.copy()
    lab["break"] = lab["manual_break"].where(lab["manual_break"].notna(), lab["auto_break"])
    lab["label_source"] = np.where(lab["manual_break"].notna(), "manual", "auto")
    return lab


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else float("nan")


def per_t_quantiles(df: pd.DataFrame, col: str):
    g = df.groupby("t")[col]
    return g.median().index.values, g.median().values, g.quantile(0.25).values, g.quantile(0.75).values


def first_persistent(mask: np.ndarray, persist: int, start: int = 4) -> float:
    m = np.asarray(mask, bool)
    for t in range(start, len(m) - persist + 1):
        if m[t:t + persist].all():
            return float(t)
    return float("nan")


# --------------------------------------------------------------------------------------------- RQ1
def ew_eps():
    from spectral_forensics.spectra import EPS
    return EPS


def fig1_drift(games, metrics, spectra, lab, summary):
    n = len(games)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.4), squeeze=False)
    horizons = [4, 25, 50, 100, 200, 300, 499]
    cmap = plt.get_cmap("viridis")
    for j, g in enumerate(games):
        sp = spectra[g]
        Pg, Pr = sp["P_gen_t"], sp["P_real_t"]
        T = Pg.shape[0]
        hs = [h for h in horizons if h < T]
        r = np.arange(1, Pg.shape[1])
        ax = axes[0, j]
        for i, h in enumerate(hs):
            ratio = np.log10((Pg[h, 1:] + ew_eps()) / (Pr[h, 1:] + ew_eps()))
            ax.plot(r, ratio, color=cmap(i / max(1, len(hs) - 1)), lw=1.2, label=f"t={h}")
        for b, (lo, hi) in BANDS.items():
            ax.axvspan(lo - 0.5, hi - 0.5, color=_color(b), alpha=0.08, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_title(g)
        ax.set_xlabel("radial frequency $r$ (cycles / 64 px)")
        if j == 0:
            ax.set_ylabel(r"$\log_{10} \bar P_{gen}(r) / \bar P_{real}(r)$")
        if j == n - 1:
            ax.legend(fontsize=6, ncol=1, loc="best")

        # bottom: D(t) and MSE, each normalised by its own baseline (z-score) so they share an axis
        df = metrics[g]
        ax = axes[1, j]
        for k, col in enumerate(["drift", "mse"]):
            mu, sd = ew.baseline_stats(df, col)
            z = df.assign(z=(df[col] - mu) / sd)
            t, med, lo, hi = per_t_quantiles(z, "z")
            ax.plot(t, med, color=_color(col, k), lw=1.3, label=METRIC_LABELS[col])
            ax.fill_between(t, lo, hi, color=_color(col, k), alpha=0.2, lw=0)
        brk = lab.loc[lab.game == g, "break"]
        if brk.notna().any():
            ax.axvline(brk.median(), color="k", ls="--", lw=0.9, label="median break")
        ax.axhline(ew.K_DEFAULT, color="0.5", ls=":", lw=0.8, label=f"{ew.K_DEFAULT:g}σ threshold")
        ax.set_yscale("symlog", linthresh=3)
        ax.set_xlabel("rollout step $t$")
        if j == 0:
            ax.set_ylabel("baseline z-score (median, IQR)")
        if j == n - 1:
            ax.legend(fontsize=6, loc="upper left")

        # numbers: mean log-ratio per band at a few horizons
        band_ratio = {}
        for h in hs:
            band_ratio[str(h)] = {
                b: float(np.mean(np.log10((Pg[h, lo:hi] + ew_eps()) / (Pr[h, lo:hi] + ew_eps()))))
                for b, (lo, hi) in BANDS.items()
            }
        summary["rq1"][g]["band_log10_ratio_by_t"] = band_ratio
        summary["rq1"][g]["drift_median_at_t"] = {
            str(h): float(df.loc[df.t == h, "drift"].median()) for h in hs
        }
        summary["rq1"][g]["mse_median_at_t"] = {str(h): float(df.loc[df.t == h, "mse"].median()) for h in hs}
    fig.tight_layout()
    savefig(fig, "fig1_drift_vs_horizon")
    plt.close(fig)


def fig2_band_map(games, metrics, lab, summary, tbin=10):
    n = len(games)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 4.6), squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1.1]})
    for j, g in enumerate(games):
        df = metrics[g].copy()
        df["tb"] = (df.t // tbin) * tbin
        mat = np.stack([df.groupby("tb")[f"corr_{b}"].median().values for b in BAND_NAMES])
        tbs = df.groupby("tb").size().index.values
        ax = axes[0, j]
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=1,
                       extent=[tbs[0], tbs[-1] + tbin, -0.5, len(BAND_NAMES) - 0.5])
        ax.set_yticks(range(len(BAND_NAMES)), BAND_NAMES)
        ax.set_title(g)
        ax.set_xlabel("rollout step $t$")
        if j == n - 1:
            fig.colorbar(im, ax=ax, label="median band-limited corr")

        ax = axes[1, j]
        for b in BAND_NAMES:
            lr = np.log2((df[f"share_{b}_gen"] + 1e-12) / (df[f"share_{b}_real"] + 1e-12))
            t, med, lo, hi = per_t_quantiles(df.assign(lr=lr), "lr")
            ax.plot(t, med, color=_color(b), lw=1.2, label=b)
            ax.fill_between(t, lo, hi, color=_color(b), alpha=0.15, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("rollout step $t$")
        if j == 0:
            ax.set_ylabel(r"$\log_2$ band share gen / real")
        if j == n - 1:
            ax.legend(fontsize=7)

        # band failure step per sequence: corr_b < BAND_FAIL_CORR for BAND_FAIL_PERSIST steps
        fails = {b: [] for b in BAND_NAMES}
        for _, s in df.groupby("seq"):
            s = s.sort_values("t")
            for b in BAND_NAMES:
                fails[b].append(first_persistent(s[f"corr_{b}"].values < BAND_FAIL_CORR, BAND_FAIL_PERSIST))
        out = {b: {"median": q(v, 50), "q25": q(v, 25), "q75": q(v, 75),
                   "n_failed": int(np.isfinite(v).sum()), "n": len(v)} for b, v in fails.items()}
        # paired test: does the high band fail before the low band?
        T = int(df.t.max()) + 1
        hi_, lo_ = np.nan_to_num(fails["high"], nan=T), np.nan_to_num(fails["low"], nan=T)
        try:
            p = float(stats.wilcoxon(hi_, lo_, alternative="less").pvalue) if np.any(hi_ != lo_) else float("nan")
        except ValueError:
            p = float("nan")
        out["wilcoxon_high_before_low_p"] = p
        out["frac_seq_high_fails_first"] = float(np.mean(hi_ < lo_))
        order = sorted(BAND_NAMES, key=lambda b: (np.isnan(out[b]["median"]), out[b]["median"]))
        out["order_by_median_fail_step"] = order
        summary["rq1"][g]["band_fail_step"] = out
    fig.tight_layout()
    savefig(fig, "fig2_band_corr_map")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- RQ2
def fig3_leads(games, metrics, labels, lab, summary):
    all_df = pd.concat([metrics[g] for g in games], ignore_index=True)
    metric_names = [m for m in RQ2_METRICS if m in all_df.columns]
    leads = {k: ew.lead_times(all_df, labels, metric_names, k=k) for k in (2.0, 3.0, 4.0)}
    L = leads[ew.K_DEFAULT]
    L.to_csv(RES / "lead_times.csv", index=False)
    pd.concat(leads.values(), ignore_index=True).to_csv(RES / "lead_times_k_sweep.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    rng = np.random.default_rng(0)
    for i, m in enumerate(metric_names):
        v = L.loc[L.metric == m, "lead"].dropna().values
        if v.size:
            ax.boxplot(v, positions=[i], widths=0.55, showfliers=False,
                       medianprops={"color": "k"}, boxprops={"color": _color(m, i)})
            ax.scatter(i + rng.uniform(-0.18, 0.18, v.size), v, s=6, color=_color(m, i), alpha=0.6, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(metric_names)), [METRIC_LABELS[m] for m in metric_names], rotation=35, ha="right")
    ax.set_ylabel("lead time (steps before break)")
    ax.set_title(f"threshold = baseline + {ew.K_DEFAULT:g}σ, {ew.PERSIST} steps")

    ax = axes[1]
    for i, m in enumerate(metric_names):
        meds = [leads[k].loc[leads[k].metric == m, "lead"].median() for k in sorted(leads)]
        ax.plot(sorted(leads), meds, marker="o", ms=3, color=_color(m, i), label=METRIC_LABELS[m])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("threshold $k$ (σ)")
    ax.set_ylabel("median lead (steps)")
    ax.legend(fontsize=5.5, loc="best")
    fig.tight_layout()
    savefig(fig, "fig3_lead_times")
    plt.close(fig)

    # summary numbers
    out = {"n_rollouts": int(lab["break"].notna().sum()), "n_total": int(len(lab)),
           "label_source_counts": lab["label_source"].value_counts().to_dict(), "by_k": {}}
    for k, Lk in leads.items():
        d = {}
        for m in metric_names:
            s = Lk.loc[Lk.metric == m]
            v = s["lead"].dropna()
            d[m] = {"median_lead": q(v, 50), "q25": q(v, 25), "q75": q(v, 75),
                    "frac_warn_before_break": float((v > 0).mean()) if len(v) else float("nan"),
                    "frac_never_cross": float(s["cross_step"].isna().mean()) if len(s) else float("nan"),
                    "n": int(len(v))}
        # paired comparison vs MSE: lead(metric) - lead(mse) on rollouts where both defined
        for m in metric_names:
            if m == "mse":
                continue
            a = Lk.loc[Lk.metric == m, ["game", "seq", "lead"]]
            b = Lk.loc[Lk.metric == "mse", ["game", "seq", "lead"]]
            jn = a.merge(b, on=["game", "seq"], suffixes=("", "_mse")).dropna()
            diff = jn["lead"] - jn["lead_mse"]
            try:
                p = float(stats.wilcoxon(diff, alternative="greater").pvalue) if (diff != 0).any() else float("nan")
            except ValueError:
                p = float("nan")
            d[m]["median_lead_minus_mse"] = q(diff, 50)
            d[m]["frac_earlier_than_mse"] = float((diff > 0).mean()) if len(diff) else float("nan")
            d[m]["wilcoxon_earlier_than_mse_p"] = p
            d[m]["n_paired_with_mse"] = int(len(diff))
        out["by_k"][str(k)] = d
    out["by_game_k3"] = {
        g: {m: q(L.loc[(L.metric == m) & (L.game == g), "lead"], 50) for m in metric_names} for g in games
    }
    out["note"] = ("Auto labels are SSIM-based, so SSIM's own lead is near zero by construction and "
                   "is not a fair competitor when labels are auto.")
    summary["rq2"] = out


# --------------------------------------------------------------------------------------------- supplementary
def figS1_flicker(games, metrics, summary):
    n = len(games)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 2.6), squeeze=False)
    for j, g in enumerate(games):
        df = metrics[g]
        ax = axes[0, j]
        for col, key in (("flicker_real", "real"), ("flicker_gen", "gen")):
            t, med, lo, hi = per_t_quantiles(df.dropna(subset=[col]), col)
            ax.plot(t, med, color=_color(key), lw=1.2, label=key)
            ax.fill_between(t, lo, hi, color=_color(key), alpha=0.2, lw=0)
        ax.set_title(g)
        ax.set_xlabel("rollout step $t$")
        if j == 0:
            ax.set_ylabel("flicker index (energy > $f_s/4$)")
        if j == n - 1:
            ax.legend(fontsize=7)
        summary["supp"].setdefault(g, {})["flicker_median"] = {
            "gen": float(df["flicker_gen"].median()), "real": float(df["flicker_real"].median())}
        gm = df.groupby("seq")[["flicker_gen", "flicker_real"]].mean().dropna()
        try:
            p = float(stats.wilcoxon(gm.flicker_gen, gm.flicker_real).pvalue)
        except ValueError:
            p = float("nan")
        summary["supp"][g]["flicker_wilcoxon_p"] = p
    fig.tight_layout()
    savefig(fig, "figS1_temporal_spectrum")
    plt.close(fig)


def figS2_peaks(games, spectra, summary):
    n = len(games)
    fig, axes = plt.subplots(n, 3, figsize=(7.0, 2.3 * n), squeeze=False)
    for i, g in enumerate(games):
        sp = spectra[g]
        R, G = sp["real_log2d"], sp["gen_log2d"]
        D = G - R
        H, W = D.shape
        ext = [-W // 2 - 0.5, W - W // 2 - 0.5, H - H // 2 - 0.5, -H // 2 - 0.5]
        vmin, vmax = np.percentile(np.r_[R.ravel(), G.ravel()], [1, 99.5])
        for k, (img, title) in enumerate(((R, "real: mean log $|F|^2$"), (G, "generated"))):
            axes[i, k].imshow(img, cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
            axes[i, k].set_title(f"{g} – {title}", fontsize=7)
        lim = np.percentile(np.abs(D), 99)
        axes[i, 2].imshow(D, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), extent=ext)
        peaks = find_periodic_peaks(D)
        if peaks:
            ky, kx, _ = zip(*peaks)
            axes[i, 2].scatter(kx, ky, s=30, facecolors="none", edgecolors="k", lw=0.8)
        axes[i, 2].set_title(f"{g} – gen − real ({len(peaks)} peaks)", fontsize=7)
        for ax in axes[i]:
            ax.set_xlabel("$k_x$", fontsize=7)
            ax.set_ylabel("$k_y$", fontsize=7)
        summary["supp"].setdefault(g, {})["periodic_peaks"] = [
            {"ky": int(a), "kx": int(b), "height": float(c)} for a, b, c in peaks]
        summary["supp"][g]["mean_abs_logdiff"] = float(np.mean(np.abs(D)))
    fig.tight_layout()
    savefig(fig, "figS2_upsampling_peaks")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=None)
    ap.add_argument("--results", default=str(RES), help="results directory (default: results/)")
    args = ap.parse_args()
    global RES
    RES = Path(args.results)
    games = args.games or sorted(p.stem.removeprefix("metrics_") for p in RES.glob("metrics_*.csv")
                                 if not p.stem.startswith("metrics_correction"))
    preferred = ["Breakout", "Pong", "Boxing"]
    games = [g for g in preferred if g in games] + [g for g in games if g not in preferred]
    setup_style()
    metrics, labels, spectra = load(games)
    lab = effective_break(labels)
    summary = {"games": games, "rq1": {g: {} for g in games}, "supp": {}}
    for g in games:
        brk = lab.loc[lab.game == g, "break"]
        summary["rq1"][g]["break_step"] = {"median": q(brk, 50), "q25": q(brk, 25), "q75": q(brk, 75),
                                           "n_broken": int(brk.notna().sum()), "n": int(len(brk)),
                                           "T": int(metrics[g].t.max()) + 1,
                                           "n_seq": int(metrics[g].seq.nunique())}
    fig1_drift(games, metrics, spectra, lab, summary)
    fig2_band_map(games, metrics, lab, summary)
    fig3_leads(games, metrics, labels, lab, summary)
    figS1_flicker(games, metrics, summary)
    figS2_peaks(games, spectra, summary)
    (RES / "summary_core.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary["rq2"]["by_k"][str(ew.K_DEFAULT)], indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
