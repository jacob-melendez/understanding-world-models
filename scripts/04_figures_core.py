#!/usr/bin/env python
"""Core figures and summary numbers for RQ1 / RQ2 (owner: integrator).

Inputs (docs/CONTRACT.md §2.2):
  results/metrics_{game}.csv, results/break_labels.csv, results/mean_spectra_{game}.npz
  optional: results/chance_metrics_{game}.csv (real-vs-real pairs → chance-level calibration),
            results/object_tracks_{game}.csv  (object position error, the semantic reference)
Outputs:
  figures/fig1_drift_vs_horizon.{pdf,png}   RQ1: P_gen/P_real by radius over horizon + degradation curves
  figures/fig2_band_corr_map.{pdf,png}      RQ1: band x horizon correlation map + band-share log ratio
  figures/fig3_lead_times.{pdf,png}         RQ2: early-warning lead times, threshold sweep, AUROC
  figures/figS1_temporal_spectrum.{pdf,png} temporal flicker index gen vs real
  figures/figS2_upsampling_peaks.{pdf,png}  mean 2D log spectra and gen-real difference with detected peaks
  results/lead_times_all.csv                every (label source, calibration, threshold, game, seq, metric) lead
  results/summary_core.json                 every number quoted in the RQ1/RQ2 report sections

Error form of each metric (0 = perfect):  mse; 1-ssim; drift; 1-corr_b; |log2 share_b gen/real|;
|flicker_gen - flicker_real|; obj (max key-object centroid error, px).

Calibrations for the warning threshold:
  * "chance" (primary, when chance files exist): u_m(t) = err_m(t) / c_m(t), where c_m(t) is the median error between
    real frames of two *different* episodes at step t (rolling median over 21 steps). A metric warns at the first
    t >= 4 with u > theta for PERSIST consecutive steps (theta = 0.5; sweep 0.25/0.5/0.75). u = 1 means "no closer to
    the truth than an unrelated real frame of the same game".
  * "baseline" (secondary): early_warning.lead_times, i.e. per-game baseline mean + k*sigma over t in 5..25 (k = 2/3/4).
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
from spectral_forensics.plotting import COLORS, GAME_COLORS, savefig, setup_style
from spectral_forensics.spectra import BANDS, EPS, find_periodic_peaks

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GAMES_ORDER = ["Breakout", "Pong", "Boxing", "Freeway"]
BAND_NAMES = ["low", "mid", "high"]
RQ2_METRICS = ["mse", "ssim", "drift", "corr_low", "corr_mid", "corr_high", "share_high", "flicker"]
METRIC_LABELS = {
    "mse": "pixel MSE", "ssim": "SSIM", "drift": "spectral drift $D$",
    "corr_low": "corr, low band", "corr_mid": "corr, mid band", "corr_high": "corr, high band",
    "share_low": "low-band share", "share_mid": "mid-band share", "share_high": "high-band share",
    "flicker": "flicker index", "obj": "object pos. (ref.)",
}
METRIC_COLORS = {"mse": COLORS["mse"], "ssim": COLORS["ssim"], "drift": COLORS["drift"],
                 "corr_low": COLORS["low"], "corr_mid": COLORS["mid"], "corr_high": COLORS["high"],
                 "share_high": COLORS["share_high_gen"], "flicker": COLORS["flicker_gen"], "obj": "#555555"}
THETAS = (0.25, 0.5, 0.75)
THETA = 0.5
KS = (2.0, 3.0, 4.0)
LABEL_SOURCES = {"ctrl": "ctrl_break", "ctrl_d3": "ctrl_break_d3", "ctrl_d6": "ctrl_break_d6",
                 "ctrl_d8": "ctrl_break_d8",
                 "object": "object_break", "chance_ssim": "auto_break_chance", "ssim05": "auto_break",
                 "object_d3": "object_break_d3", "object_d6": "object_break_d6", "object_d8": "object_break_d8",
                 "manual": "manual_break"}
CONTROLLED = {"Breakout": ["paddle"], "Pong": ["agent_paddle"], "Boxing": ["white_boxer"], "Freeway": ["chicken"]}
ROLL = 21


# ============================================================================================ data
def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else float("nan")


def error_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Error form (0 = perfect) of every metric, one row per (game, seq, t)."""
    out = df[["game", "seq", "t"]].copy()
    out["mse"] = df["mse"]
    out["ssim"] = 1.0 - df["ssim"]
    out["drift"] = df["drift"]
    for b in BAND_NAMES:
        out[f"corr_{b}"] = 1.0 - df[f"corr_{b}"]
        out[f"share_{b}"] = np.abs(np.log2((df[f"share_{b}_gen"] + 1e-12) / (df[f"share_{b}_real"] + 1e-12)))
    out["flicker"] = np.abs(df["flicker_gen"] - df["flicker_real"])
    if "obj_err" in df.columns:
        out["obj"] = df["obj_err"]
    return out


def object_error(tracks: pd.DataFrame, game: str) -> pd.DataFrame:
    """Per (seq, t): obj_err = max centroid error over all key objects; ctrl_err = error of the action-controlled
    object. Both are NaN when no object is present in both frames (absence is handled by the label rule, not imputed)."""
    e = tracks.groupby(["seq", "t"])["err_px"].max().rename("obj_err")
    c = tracks[tracks.obj.isin(CONTROLLED.get(game, []))].groupby(["seq", "t"])["err_px"].max().rename("ctrl_err")
    return pd.concat([e, c], axis=1).reset_index()


def load(games):
    metrics, chance, spectra = {}, {}, {}
    for g in games:
        m = pd.read_csv(RES / f"metrics_{g}.csv")
        trk = RES / f"object_tracks_{g}.csv"
        if trk.exists():
            m = m.merge(object_error(pd.read_csv(trk), g), on=["seq", "t"], how="left")
        metrics[g] = m
        spectra[g] = dict(np.load(RES / f"mean_spectra_{g}.npz"))
        cf = RES / f"chance_metrics_{g}.csv"
        if cf.exists():
            chance[g] = pd.read_csv(cf)
    labels = pd.read_csv(RES / "break_labels.csv")
    return metrics, labels, spectra, chance


def chance_curves(chance_df: pd.DataFrame, cols) -> pd.DataFrame:
    """Per-t median real-vs-real error, smoothed by a centred rolling median; index = t."""
    e = error_frame(chance_df)
    med = e.groupby("t")[[c for c in cols if c in e.columns]].median()
    sm = med.rolling(ROLL, center=True, min_periods=1).median()
    # floor: a chance level must be meaningfully > 0 (static pre-serve frames are identical across episodes)
    floor = sm.where(sm > 0).median() * 0.05
    return sm.clip(lower=floor, axis=1)


def normalised(err: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    u = err[["game", "seq", "t"]].copy()
    c = curves.reindex(err["t"].values)
    for col in curves.columns:
        if col in err.columns:
            u[col] = err[col].values / c[col].values
    return u


def effective_break(labels: pd.DataFrame, source: str) -> pd.DataFrame:
    """Break step per rollout under one label source (the column LABEL_SOURCES[source]); NaN = never broke.

    Hand labels are their own source ("manual", from labeling/index.html via 07b) and do not override the automatic
    sources. For "manual", only reviewed rollouts are returned (manual_status 'break' or 'no_break'); 'unsure' and
    unlabelled rollouts are left out, so they count neither as broken nor as never broken."""
    col = LABEL_SOURCES[source]
    lab = labels[["game", "seq"]].copy()
    if source == "manual":
        st = labels["manual_status"] if "manual_status" in labels.columns else pd.Series(np.nan, index=labels.index)
        keep = st.isin(["break", "no_break"])
        lab["break"] = pd.to_numeric(labels[col].where(st.eq("break")), errors="coerce")
        lab["label_source"] = source
        return lab[keep.values].reset_index(drop=True)
    auto = labels[col] if col in labels.columns else pd.Series(np.nan, index=labels.index)
    lab["break"] = pd.to_numeric(auto, errors="coerce")
    lab["label_source"] = np.where(auto.notna(), source, "none")
    return lab


def manual_agreement(labels: pd.DataFrame, games) -> dict:
    """Agreement of the hand labels with the automatic ones, per game and pooled (reviewed rollouts only)."""
    if "manual_status" not in labels.columns or not labels["manual_status"].isin(["break", "no_break"]).any():
        return {}
    out = {}
    for g in list(games) + ["all"]:
        d = labels if g == "all" else labels[labels.game == g]
        d = d[d["manual_status"].isin(["break", "no_break"])]
        n_unsure = int((labels if g == "all" else labels[labels.game == g])["manual_status"].eq("unsure").sum())
        hb = pd.to_numeric(d["manual_break"], errors="coerce").where(d["manual_status"].eq("break"))
        row = {"n_reviewed": int(len(d)), "n_unsure": n_unsure, "n_hand_broken": int(hb.notna().sum())}
        for src in ("ctrl", "object"):
            col = LABEL_SOURCES[src]
            if col not in d.columns:
                continue
            ab = pd.to_numeric(d[col], errors="coerce")
            both = hb.notna() & ab.notna()
            diff = (hb - ab)[both]
            r = {"n_auto_broken": int(ab.notna().sum()), "n_both_broken": int(both.sum()),
                 "frac_agree_broken_or_not": float((hb.notna() == ab.notna()).mean()) if len(d) else float("nan"),
                 "median_hand_minus_auto": q(diff, 50), "median_abs_diff": q(diff.abs(), 50),
                 "frac_within_10_steps": float((diff.abs() <= 10).mean()) if both.any() else float("nan")}
            if both.sum() >= 4:
                rho, p = stats.spearmanr(hb[both], ab[both])
                r.update({"spearman_rho": float(rho), "spearman_p": float(p)})
            row[src] = r
        out[g] = row
    return out


# ============================================================================================ RQ2 machinery
def crossings_chance(u: pd.DataFrame, metric_names, theta) -> pd.DataFrame:
    rows = []
    for (g, s), d in u.groupby(["game", "seq"]):
        d = d.sort_values("t")
        for m in metric_names:
            if m not in d.columns:
                continue
            x = d[m].values
            c = ew.crossing_step(x, 0.0, 1.0, +1, k=theta, persist=ew.PERSIST, start=4)
            rows.append((g, s, m, d.t.values[int(c)] if np.isfinite(c) else np.nan))
    return pd.DataFrame(rows, columns=["game", "seq", "metric", "cross_step"])


def crossings_baseline(metrics_all: pd.DataFrame, metric_names, k) -> pd.DataFrame:
    """Baseline-k-sigma crossings via early_warning.lead_times (labels irrelevant here: break set NaN)."""
    raw_map = {"mse": "mse", "ssim": "ssim", "drift": "drift", "corr_low": "corr_low", "corr_mid": "corr_mid",
               "corr_high": "corr_high", "share_high": "share_high_gen", "flicker": "flicker_gen"}
    names = [raw_map[m] for m in metric_names if m in raw_map]
    keys = metrics_all[["game", "seq"]].drop_duplicates()
    lab = keys.assign(auto_break=np.nan, manual_break=np.nan)
    L = ew.lead_times(metrics_all, lab, names, k=k)
    inv = {v: k_ for k_, v in raw_map.items()}
    L["metric"] = L["metric"].map(inv)
    return L[["game", "seq", "metric", "cross_step"]]


def attach_breaks(cross: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    d = cross.merge(lab[["game", "seq", "break"]], on=["game", "seq"], how="left")
    d = d.rename(columns={"break": "break_step"})
    d["lead"] = d["break_step"] - d["cross_step"]
    return d


def lead_stats(L: pd.DataFrame, metric_names) -> dict:
    out = {}
    br = L.dropna(subset=["break_step"])
    for m in metric_names:
        s = br[br.metric == m]
        if s.empty:
            continue
        v = s["lead"].dropna()
        d = {"n_broken": int(len(s)), "n_cross": int(len(v)),
             "frac_missed": float(s["cross_step"].isna().mean()),
             "median_lead": q(v, 50), "q25": q(v, 25), "q75": q(v, 75),
             "frac_warn_before_break": float((s["lead"] > 0).mean())}
        if m != "mse":
            a = s[["game", "seq", "cross_step"]]
            b = br[br.metric == "mse"][["game", "seq", "cross_step"]]
            jn = a.merge(b, on=["game", "seq"], suffixes=("", "_mse"))
            # censor "never crosses" at T so a miss counts as late, not as missing
            T = 500
            ca = jn["cross_step"].fillna(T).values
            cb = jn["cross_step_mse"].fillna(T).values
            diff = cb - ca  # > 0: metric crosses earlier than MSE
            try:
                p = float(stats.wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else float("nan")
            except ValueError:
                p = float("nan")
            d.update({"median_steps_earlier_than_mse": q(diff, 50),
                      "frac_earlier_than_mse": float(np.mean(diff > 0)),
                      "frac_later_than_mse": float(np.mean(diff < 0)),
                      "wilcoxon_earlier_than_mse_p": p, "n_paired": int(len(diff))})
        out[m] = d
    return out


def auroc_table(err_all: pd.DataFrame, lab: pd.DataFrame, metric_names) -> pd.DataFrame:
    """Per game: AUROC of each metric's error for separating post-break frames (t >= break) from pre-break frames
    (t < break, or any t >= 4 of a rollout that never breaks). Threshold-free complement to lead times."""
    rows = []
    d = err_all.merge(lab[["game", "seq", "break"]], on=["game", "seq"], how="left")
    d = d[d.t >= 4]
    d["y"] = (d["break"].notna() & (d.t >= d["break"])).astype(int)
    for g, dg in d.groupby("game"):
        for m in metric_names + (["obj"] if "obj" in dg.columns else []):
            if m not in dg.columns:
                continue
            x = dg[[m, "y"]].dropna()
            pos, neg = x[x.y == 1][m].values, x[x.y == 0][m].values
            if len(pos) < 5 or len(neg) < 5:
                auc = np.nan
            else:
                U = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
                auc = U / (len(pos) * len(neg))
            rows.append((g, m, auc, len(pos), len(neg)))
    return pd.DataFrame(rows, columns=["game", "metric", "auroc", "n_pos", "n_neg"])


# ============================================================================================ figures
def per_t(df, col):
    g = df.groupby("t")[col]
    return g.median().index.values, g.median().values, g.quantile(0.25).values, g.quantile(0.75).values


def fig1_drift(games, metrics, spectra, lab, U, summary):
    n = len(games)
    fig, axes = plt.subplots(2, n, figsize=(2.45 * n, 4.6), squeeze=False)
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
            ax.plot(r, np.log10((Pg[h, 1:] + EPS) / (Pr[h, 1:] + EPS)), color=cmap(i / max(1, len(hs) - 1)),
                    lw=1.0, label=f"t={h}")
        for b, (lo, hi) in BANDS.items():
            ax.axvspan(max(lo - 0.5, 0.9), hi - 0.5, color=COLORS[b], alpha=0.10, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlim(0.9, 33)
        ax.set_title(g)
        ax.set_xlabel("radial frequency $r$")
        if j == 0:
            ax.set_ylabel(r"$\log_{10}\,\bar P_{gen}(r)/\bar P_{real}(r)$")
        if j == n - 1:
            ax.legend(fontsize=5.5, loc="lower left", ncol=2)
        summary["rq1"][g]["band_log10_ratio_by_t"] = {
            str(h): {b: float(np.mean(np.log10((Pg[h, lo:hi] + EPS) / (Pr[h, lo:hi] + EPS))))
                     for b, (lo, hi) in BANDS.items()} for h in hs}

        ax = axes[1, j]
        df = metrics[g]
        if U is not None:
            ug = U[U.game == g]
            summary["rq1"][g]["u_median_t_ge_100"] = {
                m: float(ug.loc[ug.t >= 100, m].median()) for m in RQ2_METRICS if m in ug.columns}
            summary["rq1"][g]["frac_steps_u_gt_1_t_ge_100"] = {
                m: float((ug.loc[ug.t >= 100].groupby("t")[m].median() > 1).mean()) for m in ["drift", "mse", "ssim"]}
            for m in ["drift", "mse", "ssim"]:
                t, med, lo, hi = per_t(ug.dropna(subset=[m]), m)
                ls = "-." if m == "obj" else "-"
                ax.plot(t, med, color=METRIC_COLORS[m], lw=1.1, ls=ls, label=METRIC_LABELS[m])
                if m != "obj":
                    ax.fill_between(t, lo, hi, color=METRIC_COLORS[m], alpha=0.15, lw=0)
            ax.axhline(THETA, color="0.5", ls=":", lw=0.8, label=rf"warning $\theta={THETA}$")
            ax.axhline(1.0, color="0.7", ls="--", lw=0.6, label="chance level")
            ax.set_yscale("log")
            ax.set_ylim(0.01, 60)
            if j == 0:
                ax.set_ylabel("error / chance level")
        else:
            for k_, col in enumerate(["drift", "mse"]):
                mu, sd = ew.baseline_stats(df, col)
                t, med, lo, hi = per_t(df.assign(z=(df[col] - mu) / sd), "z")
                ax.plot(t, med, color=METRIC_COLORS[col], lw=1.1, label=METRIC_LABELS[col])
                ax.fill_between(t, lo, hi, color=METRIC_COLORS[col], alpha=0.15, lw=0)
            ax.set_yscale("symlog", linthresh=3)
            if j == 0:
                ax.set_ylabel("baseline z-score")
        brk = lab.loc[lab.game == g, "break"]
        if brk.notna().any():
            ax.axvline(brk.median(), color="k", ls="--", lw=0.8, label="median break")
        ax.set_xlabel("rollout step $t$")
        summary["rq1"][g]["drift_median_at_t"] = {str(h): float(df.loc[df.t == h, "drift"].median()) for h in hs}
        summary["rq1"][g]["mse_median_at_t"] = {str(h): float(df.loc[df.t == h, "mse"].median()) for h in hs}
    h, l_ = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=len(l_), fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    savefig(fig, "fig1_drift_vs_horizon")
    plt.close(fig)


def fig2_band_map(games, metrics, err, U, summary, tbin=10):
    n = len(games)
    fig, axes = plt.subplots(2, n, figsize=(2.45 * n, 4.2), squeeze=False, gridspec_kw={"height_ratios": [1, 1.1]})
    allmed = np.concatenate([metrics[g].groupby("t")[[f"corr_{b}" for b in BAND_NAMES]].median().values.ravel()
                             for g in games])
    vmin = min(np.floor(np.nanmin(allmed) * 10) / 10, 0.9)
    for j, g in enumerate(games):
        df = metrics[g].copy()
        df["tb"] = (df.t // tbin) * tbin
        mat = np.stack([df.groupby("tb")[f"corr_{b}"].median().values for b in BAND_NAMES])
        tbs = df.groupby("tb").size().index.values
        ax = axes[0, j]
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=1,
                       extent=[tbs[0], tbs[-1] + tbin, -0.5, len(BAND_NAMES) - 0.5], interpolation="nearest")
        ax.set_yticks(range(len(BAND_NAMES)), BAND_NAMES)
        ax.set_title(g)
        ax.set_xlabel("rollout step $t$")
        if j == n - 1:
            fig.colorbar(im, ax=ax, label="median band corr", fraction=0.05)
        ax = axes[1, j]
        for b in BAND_NAMES:
            lr = np.log2((df[f"share_{b}_gen"] + 1e-12) / (df[f"share_{b}_real"] + 1e-12))
            t, med, lo, hi = per_t(df.assign(lr=lr), "lr")
            ax.plot(t, med, color=COLORS[b], lw=1.0, label=b)
            ax.fill_between(t, lo, hi, color=COLORS[b], alpha=0.15, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("rollout step $t$")
        if j == 0:
            ax.set_ylabel(r"$\log_2$ band share gen/real")
        if j == n - 1:
            ax.legend(fontsize=6)

        # which band departs first: crossing rule per band on (a) 1-corr_b and (b) |log2 share ratio|
        out = {}
        # only the band-limited correlation: the low-band share is ~0.99 in every frame, so its chance level is ~0
        # and a chance-normalised share error is ill-conditioned (the share log-ratio is shown descriptively instead)
        for kind in ("corr",):
            cols = [f"{kind}_{b}" for b in BAND_NAMES]
            if U is not None:
                C = crossings_chance(U[U.game == g], cols, THETA)
            else:
                e = err[err.game == g]
                rows = []
                for c in cols:
                    mu, sd = ew.baseline_stats(e, c)
                    for s_, d in e.groupby("seq"):
                        d = d.sort_values("t")
                        rows.append((g, s_, c, ew.crossing_step(d[c].values, mu, sd, +1)))
                C = pd.DataFrame(rows, columns=["game", "seq", "metric", "cross_step"])
            T = int(df.t.max()) + 1
            fails = {b: C[C.metric == f"{kind}_{b}"].sort_values("seq")["cross_step"].values for b in BAND_NAMES}
            res = {b: {"median": q(v, 50), "q25": q(v, 25), "q75": q(v, 75), "n_cross": int(np.isfinite(v).sum()),
                       "n": int(len(v))} for b, v in fails.items()}
            hi_, lo_ = np.nan_to_num(fails["high"], nan=T), np.nan_to_num(fails["low"], nan=T)
            try:
                p = float(stats.wilcoxon(hi_, lo_).pvalue) if np.any(hi_ != lo_) else float("nan")
            except ValueError:
                p = float("nan")
            res["wilcoxon_high_vs_low_two_sided_p"] = p
            res["frac_seq_high_first"] = float(np.mean(hi_ < lo_))
            res["frac_seq_low_first"] = float(np.mean(lo_ < hi_))
            res["order_by_median"] = sorted(BAND_NAMES, key=lambda b: (np.isnan(res[b]["median"]), res[b]["median"]))
            out[kind] = res
        summary["rq1"][g]["band_departure_step"] = out
        # share of energy lost/gained per band at the end of the horizon
        last = df[df.t >= int(df.t.max()) - 49]
        summary["rq1"][g]["log2_share_ratio_last50"] = {
            b: float(np.median(np.log2((last[f"share_{b}_gen"] + 1e-12) / (last[f"share_{b}_real"] + 1e-12))))
            for b in BAND_NAMES}
    fig.tight_layout()
    savefig(fig, "fig2_band_corr_map")
    plt.close(fig)


def fig3_leads(games, L_primary, sweep, auc, calib, summary):
    metric_names = [m for m in RQ2_METRICS if m in set(L_primary.metric)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [2.0, 1.0, 1.3]})
    ax = axes[0]
    br = L_primary.dropna(subset=["break_step"])
    rng = np.random.default_rng(0)
    missed = {}
    for i, m in enumerate(metric_names):
        s = br[br.metric == m]
        v = s["lead"].dropna().values
        if v.size:
            ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, medianprops={"color": "k"},
                       boxprops={"color": METRIC_COLORS[m]}, whiskerprops={"color": METRIC_COLORS[m]},
                       capprops={"color": METRIC_COLORS[m]})
        for g in games:
            vg = s[s.game == g]["lead"].dropna().values
            ax.scatter(i + rng.uniform(-0.2, 0.2, vg.size), vg, s=5, color=GAME_COLORS.get(g, "k"), alpha=0.7,
                       lw=0, label=g if i == 0 else None)
        miss = s["cross_step"].isna().mean() if len(s) else np.nan
        missed[m] = miss
    ax.axhline(0, color="k", lw=0.6)
    for i, m in enumerate(metric_names):
        if np.isfinite(missed[m]) and missed[m] > 0:
            ax.text(i, 0.015, f"{missed[m]:.0%}\nnever", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=4.8, color="0.25", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4))
    ax.set_xticks(range(len(metric_names)), [METRIC_LABELS[m] for m in metric_names], rotation=40, ha="right",
                  fontsize=6.5)
    ax.set_ylabel("lead time (steps before break)")
    ax.legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(games), markerscale=2,
              frameon=False, handletextpad=0.2, columnspacing=0.8)
    ax.set_title("(a) lead time", fontsize=8, loc="left", pad=16)

    ax = axes[1]
    for m in metric_names:
        xs, ys = [], []
        for thr, Lt in sorted(sweep.items()):
            v = Lt.dropna(subset=["break_step"])
            xs.append(thr)
            ys.append(v[v.metric == m]["lead"].median())
        ax.plot(xs, ys, marker="o", ms=2.5, lw=1.0, color=METRIC_COLORS[m], label=METRIC_LABELS[m])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel(r"threshold $\theta$ (× chance)" if calib == "chance" else r"threshold $k$ (σ)")
    ax.set_ylabel("median lead (steps)")
    ax.set_title("(b) threshold sweep", fontsize=8, loc="left")
    # metric legend (line colours = box colours in (a), not the game colours); room made below the curves
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.9 * (hi - lo), hi)
    ax.legend(fontsize=4.3, loc="lower left", ncol=2, handlelength=1.2, columnspacing=0.6, framealpha=0.9,
              borderpad=0.3, labelspacing=0.25)

    ax = axes[2]
    names = metric_names + (["obj"] if "obj" in set(auc.metric) else [])
    for gi, g in enumerate(games):
        a = auc[auc.game == g].set_index("metric").reindex(names)["auroc"].values
        ax.scatter(a, np.arange(len(names)) + (gi - 1) * 0.18, s=10, color=GAME_COLORS.get(g, "k"), label=g)
    ax.axvline(0.5, color="0.6", lw=0.6, ls=":")
    ax.set_yticks(range(len(names)), [METRIC_LABELS[m] for m in names], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("AUROC (post-break vs all other frames)")
    ax.set_title("(c) separability", fontsize=8, loc="left")
    fig.tight_layout()
    savefig(fig, "fig3_lead_times")
    plt.close(fig)


def figS1_flicker(games, metrics, summary):
    n = len(games)
    fig, axes = plt.subplots(1, n, figsize=(2.45 * n, 2.3), squeeze=False)
    for j, g in enumerate(games):
        df = metrics[g]
        ax = axes[0, j]
        for col, key in (("flicker_real", "real"), ("flicker_gen", "gen")):
            t, med, lo, hi = per_t(df.dropna(subset=[col]), col)
            ax.plot(t, med, color=COLORS[key], lw=1.1, label=key)
            ax.fill_between(t, lo, hi, color=COLORS[key], alpha=0.2, lw=0)
        ax.set_title(g)
        ax.set_xlabel("rollout step $t$")
        if j == 0:
            ax.set_ylabel(r"flicker index ($f > f_s/4$)")
        if j == n - 1:
            ax.legend(fontsize=7)
        gm = df.groupby("seq")[["flicker_gen", "flicker_real"]].mean().dropna()
        try:
            p = float(stats.wilcoxon(gm.flicker_gen, gm.flicker_real).pvalue)
        except ValueError:
            p = float("nan")
        summary["supp"].setdefault(g, {})["flicker"] = {
            "median_gen": float(df["flicker_gen"].median()), "median_real": float(df["flicker_real"].median()),
            "frac_seq_gen_gt_real": float((gm.flicker_gen > gm.flicker_real).mean()), "wilcoxon_p": p}
    fig.tight_layout()
    savefig(fig, "figS1_temporal_spectrum")
    plt.close(fig)


def quantization_floor(games, spectra, summary):
    """8-bit quantisation noise floor of the luminance periodogram vs the measured mean P(r).

    Each RGB channel is quantised with step Delta = 1/255; modelled as independent uniform errors of variance Delta^2/12,
    the luminance Y = 0.299R + 0.587G + 0.114B carries noise of variance (0.299^2 + 0.587^2 + 0.114^2) Delta^2/12. That
    noise is white, so (with the toolkit's window normalisation) its expected periodogram is that variance in every bin.
    If P(r) stays far above it, the measured high-band losses are not quantisation artefacts."""
    var_y = (0.299 ** 2 + 0.587 ** 2 + 0.114 ** 2) * (1 / 255) ** 2 / 12
    out = {"floor": var_y}
    for g in games:
        sp = spectra[g]
        Pr, Pg = sp["P_real_t"][4:].mean(0), sp["P_gen_t"][4:].mean(0)
        out[g] = {"min_P_real": float(Pr[1:].min()), "min_P_gen": float(Pg[1:].min()),
                  "P_real_r32": float(Pr[32]), "P_gen_r32": float(Pg[32]),
                  "min_ratio_real": float(Pr[1:].min() / var_y), "min_ratio_gen": float(Pg[1:].min() / var_y)}
    summary["supp"]["quantization_floor"] = out


def figS2_peaks(games, spectra, summary):
    n = len(games)
    fig, axes = plt.subplots(n, 3, figsize=(6.0, 2.0 * n), squeeze=False)
    for i, g in enumerate(games):
        sp = spectra[g]
        R, G = sp["real_log2d"], sp["gen_log2d"]
        D = G - R
        H, W = D.shape
        ext = [-W // 2 - 0.5, W - W // 2 - 0.5, H - H // 2 - 0.5, -H // 2 - 0.5]
        vmin, vmax = np.percentile(np.r_[R.ravel(), G.ravel()], [1, 99.5])
        for k, (img, title) in enumerate(((R, "real: mean log PSD"), (G, "generated"))):
            axes[i, k].imshow(img, cmap="inferno", vmin=vmin, vmax=vmax, extent=ext)
            axes[i, k].set_title(f"{g}: {title}", fontsize=7)
        lim = np.percentile(np.abs(D), 99)
        im = axes[i, 2].imshow(D, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), extent=ext)
        peaks = find_periodic_peaks(D)
        if peaks:
            ky, kx, _ = zip(*peaks)
            axes[i, 2].scatter(kx, ky, s=25, facecolors="none", edgecolors="k", lw=0.7)
        axes[i, 2].set_title(f"{g}: gen − real ({len(peaks)} peaks)", fontsize=7)
        fig.colorbar(im, ax=axes[i, 2], fraction=0.046)
        for ax in axes[i]:
            ax.set_xlabel("$k_x$", fontsize=7)
            ax.set_ylabel("$k_y$", fontsize=7)
        r = np.hypot(*np.meshgrid(np.arange(H) - H // 2, np.arange(W) - W // 2, indexing="ij"))
        summary["supp"].setdefault(g, {})["upsampling"] = {
            "n_peaks": len(peaks),
            "peaks": [{"ky": int(a), "kx": int(b), "height": float(c), "r": float(np.hypot(a, b))} for a, b, c in peaks],
            "mean_abs_logdiff": float(np.mean(np.abs(D))),
            "mean_logdiff_r_ge_16": float(D[r >= 16].mean()), "mean_logdiff_r_lt_6": float(D[(r < 6) & (r > 0)].mean())}
    fig.tight_layout()
    savefig(fig, "figS2_upsampling_peaks")
    plt.close(fig)


# ============================================================================================ main
def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=None)
    ap.add_argument("--results", default=str(RES), help="results directory (default: results/)")
    args = ap.parse_args()
    RES = Path(args.results)
    found = sorted(p.stem.removeprefix("metrics_") for p in RES.glob("metrics_*.csv"))
    games = args.games or [g for g in GAMES_ORDER if g in found] + [g for g in found if g not in GAMES_ORDER]
    setup_style()
    metrics, labels, spectra, chance = load(games)
    metrics_all = pd.concat([metrics[g] for g in games], ignore_index=True)
    err = error_frame(metrics_all)

    calib = "chance" if len(chance) == len(games) else "baseline"
    if calib == "chance":
        cols = RQ2_METRICS + [f"corr_{b}" for b in BAND_NAMES] + [f"share_{b}" for b in BAND_NAMES] + ["obj"]
        cols = list(dict.fromkeys(cols))
        U = pd.concat([normalised(err[err.game == g], chance_curves(chance[g], cols)) for g in games],
                      ignore_index=True)
        if "obj" in U.columns and U["obj"].isna().all():
            U = U.drop(columns="obj")
    else:
        U = None
        print("NOTE: no chance_metrics files; using the baseline-k-sigma calibration only")
    primary = next(s_ for s_ in ("ctrl", "object", "chance_ssim") if LABEL_SOURCES[s_] in labels.columns)
    lab = effective_break(labels, primary)
    summary = {"games": games, "primary_label": primary, "primary_calibration": calib,
               "theta": THETA, "persist": ew.PERSIST, "rq1": {g: {} for g in games}, "rq2": {}, "supp": {}}
    for g in games:
        brk = lab.loc[lab.game == g, "break"]
        summary["rq1"][g]["break_step"] = {"median": q(brk, 50), "q25": q(brk, 25), "q75": q(brk, 75),
                                           "n_broken": int(brk.notna().sum()), "n": int(len(brk)),
                                           "T": int(metrics[g].t.max()) + 1}
    if "near_life_loss" in labels.columns and "object_break" in labels.columns:
        b = labels[(labels.game == "Breakout") & labels["object_break"].notna()]
        summary["rq1"]["Breakout"]["object_breaks_near_life_loss"] = {
            "n": int(b["near_life_loss"].astype(str).str.lower().isin(["true", "1", "1.0"]).sum()), "of": int(len(b))}
    if "object_break" in labels.columns:
        summary["rq1"]["serve_floor"] = {
            g: {"n_object_break": int(labels.loc[labels.game == g, "object_break"].notna().sum()),
                "n_at_t_le_25": int((labels.loc[labels.game == g, "object_break"] <= 25).sum()),
                "median_object_break": q(labels.loc[labels.game == g, "object_break"], 50)} for g in games}
    if "object_break_obj" in labels.columns:
        summary["rq1"]["trigger_objects"] = labels.dropna(subset=["object_break"]).groupby(
            ["game", "object_break_obj"]).size().unstack(fill_value=0).to_dict(orient="index")

    # ---------------------------------------------------------------- RQ1 figures
    fig1_drift(games, metrics, spectra, lab, U, summary)
    fig2_band_map(games, metrics, err, U, summary)

    # ---------------------------------------------------------------- RQ2: every label x calibration x threshold
    crosses = {}
    if U is not None:
        for th in THETAS:
            crosses[("chance", th)] = crossings_chance(U, RQ2_METRICS, th)
    for k in KS:
        crosses[("baseline", k)] = crossings_baseline(metrics_all, RQ2_METRICS, k)
    all_rows = []
    for src in LABEL_SOURCES:
        if LABEL_SOURCES[src] not in labels.columns:
            continue
        if src == "manual" and not labels.get("manual_status", pd.Series(dtype=object)).isin(["break", "no_break"]).any():
            continue
        lab_s = effective_break(labels, src)
        for (cal, thr), C in crosses.items():
            Ls = attach_breaks(C, lab_s).assign(label=src, calibration=cal, threshold=thr)
            all_rows.append(Ls)
            summary["rq2"].setdefault(src, {}).setdefault(cal, {})[str(thr)] = lead_stats(Ls, RQ2_METRICS)
    LA = pd.concat(all_rows, ignore_index=True)
    LA.to_csv(RES / "lead_times_all.csv", index=False)

    thr0 = THETA if calib == "chance" else ew.K_DEFAULT
    sel = (LA.label == primary) & (LA.calibration == calib)
    L_primary = LA[sel & (LA.threshold == thr0)]
    sweep = {thr: LA[sel & (LA.threshold == thr)] for thr in (THETAS if calib == "chance" else KS)}
    auc = auroc_table(err, lab, RQ2_METRICS)
    auc.to_csv(RES / "auroc.csv", index=False)
    summary["rq2"]["auroc"] = {g: auc[auc.game == g].set_index("metric")["auroc"].round(4).to_dict() for g in games}
    if "manual" in summary["rq2"]:
        lab_m = effective_break(labels, "manual")
        auc_m = auroc_table(err.merge(lab_m[["game", "seq"]], on=["game", "seq"]), lab_m, RQ2_METRICS)
        auc_m.to_csv(RES / "auroc_manual.csv", index=False)
        summary["rq2"]["auroc_manual"] = {g: auc_m[auc_m.game == g].set_index("metric")["auroc"].round(4).to_dict()
                                          for g in games if (auc_m.game == g).any()}
        summary["rq2"]["manual_agreement"] = manual_agreement(labels, games)
    summary["rq2"]["primary_by_game"] = {
        g: {m: q(L_primary[(L_primary.game == g) & (L_primary.metric == m)]["lead"], 50) for m in RQ2_METRICS}
        for g in games}
    fig3_leads(games, L_primary, sweep, auc, calib, summary)

    # ---------------------------------------------------------------- supplementary
    figS1_flicker(games, metrics, summary)
    figS2_peaks(games, spectra, summary)
    quantization_floor(games, spectra, summary)
    (RES / "summary_core.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"primary label={primary}, calibration={calib}")
    print(json.dumps(summary["rq2"][primary][calib][str(thr0)], indent=1, default=float)[:2500])
    print(json.dumps(summary["rq2"]["auroc"], indent=1))


if __name__ == "__main__":
    main()
