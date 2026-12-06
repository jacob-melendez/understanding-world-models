#!/usr/bin/env python3
"""Validate the spectral toolkit on test images with known spectra → figures/fig0_validation.{pdf,png}.

Panels
  (a) on-bin sinusoid image, (b) 1/f² noise image, (c) the same noise Gaussian-blurred (σ = 1.5 px);
  (d) measured P(r) of power-law noise (α = 1, 2, 3, Hann window) vs. the theoretical r^-α;
  (e) measured blur transfer P_blur/P_white on white noise vs. exp(-(2πσr/N)²) (convolution theorem);
  (f) spectral leakage of an off-bin sinusoid (k = 8.5): rectangular vs. Hann window.
Band edges (low/mid/high) are shaded on (d)–(f).

Also prints a table of measured vs. expected slopes and writes the numbers to results/validation_toolkit.json.
Run:  python scripts/00_validate_toolkit.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from spectral_forensics import spectra as S
from spectral_forensics import synth as Y
from spectral_forensics.plotting import COLORS, FULL_W, OI, savefig, setup_style, shade_bands

N = 64
N_IMG = 200  # realisations averaged per curve
FIT_R = np.arange(2, 25)  # slope-fit range r ∈ [2, 24]
ROOT = Path(__file__).resolve().parent.parent


def slope(P):
    return float(np.polyfit(np.log(FIT_R), np.log(P[FIT_R]), 1)[0])


def far_leak(P2d_energy):
    """Fraction of (r ≥ 1) energy more than 3 bins from the tone at r = 8.5."""
    E = P2d_energy
    return float(E[np.r_[1:6, 12:33]].sum() / E[1:].sum())


def energy_per_bin(ps2d):
    r = S.radial_bin_index(N, N)
    return np.array([ps2d[r == k].sum() for k in range(S.RMAX + 1)])


def main():
    rng = np.random.default_rng(2026)
    setup_style()
    r = np.arange(1, S.RMAX + 1)
    out = {"n_images_per_curve": N_IMG, "fit_range": [int(FIT_R[0]), int(FIT_R[-1])]}

    # ---- power-law slopes -------------------------------------------------------------------------
    alphas = [1, 2, 3]
    P_alpha = {}
    rows = []
    for a in alphas:
        imgs = np.stack([Y.power_law_noise(N, a, rng) for _ in range(N_IMG)])
        P_w = S.radial_profile(S.power_spectrum_2d(imgs, window=True)).mean(0)
        P_nw = S.radial_profile(S.power_spectrum_2d(imgs, window=False)).mean(0)
        P_alpha[a] = P_w
        rows.append({"alpha": a, "expected": -a, "slope_hann": slope(P_w), "slope_rect": slope(P_nw)})
    out["power_law"] = rows

    # ---- blur transfer (white noise, unwindowed and windowed) -------------------------------------
    sigmas = [0.7, 1.5]
    white = rng.standard_normal((N_IMG, N, N))
    P0 = S.radial_profile(S.power_spectrum_2d(white, window=False)).mean(0)
    P0w = S.radial_profile(S.power_spectrum_2d(white, window=True)).mean(0)
    blur_ratio, blur_rows = {}, []
    for s in sigmas:
        bl = Y.gaussian_blur(white, s)
        P1 = S.radial_profile(S.power_spectrum_2d(bl, window=False)).mean(0)
        P1w = S.radial_profile(S.power_spectrum_2d(bl, window=True)).mean(0)
        theory = np.exp(-(2 * np.pi * s * r / N) ** 2)
        ratio = P1[1:] / P0[1:]
        ratio_w = P1w[1:] / P0w[1:]
        ok = theory > 1e-3
        blur_ratio[s] = (ratio, theory)
        blur_rows.append({
            "sigma": s,
            "max_abs_log_err_rect": float(np.max(np.abs(np.log(ratio[ok] / theory[ok])))),
            "max_abs_log_err_hann": float(np.max(np.abs(np.log(ratio_w[ok] / theory[ok])))),
            "r_max_compared": int(r[ok].max()),
        })
    out["blur"] = blur_rows

    # ---- shift theorem ------------------------------------------------------------------------------
    img = Y.power_law_noise(N, 2, rng)
    sh = Y.circular_shift(img, 13, -21)
    Pa = S.radial_profile(S.power_spectrum_2d(img, window=False))
    Pb = S.radial_profile(S.power_spectrum_2d(sh, window=False))
    Pa_w = S.radial_profile(S.power_spectrum_2d(img))
    Pb_w = S.radial_profile(S.power_spectrum_2d(sh))
    out["shift"] = {
        "shift": [13, -21],
        "max_rel_change_rect": float(np.max(np.abs(Pb[1:] - Pa[1:]) / Pa[1:])),
        "max_rel_change_hann": float(np.max(np.abs(Pb_w[1:] - Pa_w[1:]) / Pa_w[1:])),
        "drift_hann": float(S.spectral_drift(Pb_w, Pa_w)),
    }

    # ---- drift noise floor: two independent realisations of the same 1/f^2 process ---------------
    A = np.stack([Y.power_law_noise(N, 2, rng) for _ in range(N_IMG)])
    B = np.stack([Y.power_law_noise(N, 2, rng) for _ in range(N_IMG)])
    d_ind = S.spectral_drift(S.radial_profile(S.power_spectrum_2d(A)), S.radial_profile(S.power_spectrum_2d(B)))
    d_sh = S.spectral_drift(S.radial_profile(S.power_spectrum_2d(Y.circular_shift(A, 13, -21))),
                            S.radial_profile(S.power_spectrum_2d(A)))
    out["drift_floor"] = {"independent_mean": float(d_ind.mean()), "independent_std": float(d_ind.std()),
                          "shift_hann_mean": float(d_sh.mean()), "shift_hann_std": float(d_sh.std())}

    # ---- Parseval -----------------------------------------------------------------------------------
    ps = S.power_spectrum_2d(img, window=False)
    out["parseval_rel_err"] = float(abs(ps.sum() - N * N * img.var()) / (N * N * img.var()))

    # ---- sinusoid peak + leakage -------------------------------------------------------------------
    sin_img = Y.sinusoid(N, 5, 3)
    E_on = energy_per_bin(S.power_spectrum_2d(sin_img))
    r0 = int(round(np.hypot(5, 3)))
    off = Y.sinusoid(N, 8.5, 0)
    E_rect = energy_per_bin(S.power_spectrum_2d(off, window=False))
    E_hann = energy_per_bin(S.power_spectrum_2d(off, window=True))
    P_rect = S.radial_profile(S.power_spectrum_2d(off, window=False))
    P_hann = S.radial_profile(S.power_spectrum_2d(off, window=True))
    out["sinusoid"] = {
        "k": [5, 3], "r0": r0, "argmax_r": int(np.argmax(E_on[1:]) + 1),
        "energy_share_r0": float(E_on[r0] / E_on[1:].sum()),
        "energy_share_r0pm2": float(E_on[r0 - 2:r0 + 3].sum() / E_on[1:].sum()),
    }
    out["leakage_offbin_k8.5"] = {"far_fraction_rect": far_leak(E_rect), "far_fraction_hann": far_leak(E_hann)}

    # ---- flicker known answers ---------------------------------------------------------------------
    t = np.arange(100)[:, None, None]
    fast = np.zeros((100, 8, 8)) + 0.5 + 0.5 * np.cos(np.pi * t)
    slow = np.zeros((100, 8, 8)) + 0.5 + 0.3 * np.sin(2 * np.pi * 0.05 * t)
    out["flicker"] = {"f0.5": float(np.nanmean(S.temporal_flicker(fast))),
                      "f0.05": float(np.nanmean(S.temporal_flicker(slow)))}

    # ---- print table --------------------------------------------------------------------------------
    print(f"Power-law slopes of P(r) over r in [{FIT_R[0]}, {FIT_R[-1]}], mean of {N_IMG} images:")
    print(f"{'alpha':>6} {'expected':>9} {'Hann':>8} {'rect':>8}")
    for row in rows:
        print(f"{row['alpha']:>6} {row['expected']:>9.2f} {row['slope_hann']:>8.3f} {row['slope_rect']:>8.3f}")
    for b in blur_rows:
        print(f"blur sigma={b['sigma']}: max |log(measured/theory)| rect {b['max_abs_log_err_rect']:.3f}, "
              f"Hann {b['max_abs_log_err_hann']:.3f} (r <= {b['r_max_compared']})")
    print(f"shift theorem: max rel change of P(r), rect {out['shift']['max_rel_change_rect']:.1e}, "
          f"Hann {out['shift']['max_rel_change_hann']:.2f}")
    df_ = out["drift_floor"]
    print(f"drift floor (1/f^2, single frames): independent realisations {df_['independent_mean']:.3f} "
          f"± {df_['independent_std']:.3f}; circular shift (13,-21) with Hann {df_['shift_hann_mean']:.3f} "
          f"± {df_['shift_hann_std']:.3f}")
    print(f"Parseval rel err: {out['parseval_rel_err']:.1e}")
    print(f"on-bin sinusoid (5,3): argmax r={out['sinusoid']['argmax_r']} (expected {r0}), share in r0: "
          f"{out['sinusoid']['energy_share_r0']:.3f}, in r0±2: {out['sinusoid']['energy_share_r0pm2']:.6f}")
    lk = out["leakage_offbin_k8.5"]
    print(f"off-bin k=8.5 leakage (>3 bins away): rect {lk['far_fraction_rect']:.4f}, Hann {lk['far_fraction_hann']:.2e}")
    print(f"flicker: 0.5 cyc/step -> {out['flicker']['f0.5']:.4f}, 0.05 cyc/step -> {out['flicker']['f0.05']:.2e}")

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "validation_toolkit.json", "w") as f:
        json.dump(out, f, indent=2)

    # ---- figure -------------------------------------------------------------------------------------
    fig = plt.figure(figsize=(FULL_W, 4.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.8, 1.2], hspace=0.32, wspace=0.38)
    blur_img = Y.gaussian_blur(img, 1.5)
    titles = [f"(a) sinusoid $(k_x,k_y)=(5,3)$", r"(b) $1/f^2$ noise ($\alpha=2$)", r"(c) image (b) blurred, $\sigma=1.5$ px"]
    for i, (im, ttl) in enumerate(zip([sin_img, img, blur_img], titles)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im, cmap="gray", vmin=im.min(), vmax=im.max(), interpolation="nearest")
        ax.set_title(ttl, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)

    # (d) power-law
    ax = fig.add_subplot(gs[1, 0])
    alpha_col = {1: OI["blue"], 2: OI["vermillion"], 3: OI["green"]}
    for a, row in zip(alphas, rows):
        P = P_alpha[a]
        c = np.exp(np.mean(np.log(P[FIT_R]) + a * np.log(FIT_R)))  # fit amplitude in log space
        ax.loglog(r, P[1:], "o", ms=2.5, color=alpha_col[a], label=rf"$\alpha={a}$: slope {row['slope_hann']:.2f}")
        ax.loglog(r, c * r.astype(float) ** -a, "-", lw=0.8, color=COLORS["theory"])
    ax.set_xlim(0.9, 34)
    shade_bands(ax)
    ax.set_xlabel("radial frequency $r$ (cycles / 64 px)")
    ax.set_ylabel("$P(r)$")
    ax.set_title(r"(d) power law vs. $r^{-\alpha}$", loc="left")
    ax.legend(loc="lower left", handlelength=0.8, borderaxespad=0.2)

    # (e) blur transfer
    ax = fig.add_subplot(gs[1, 1])
    sig_col = {0.7: OI["blue"], 1.5: OI["vermillion"]}
    for s in sigmas:
        ratio, theory = blur_ratio[s]
        ax.semilogy(r, ratio, "o", ms=2.5, color=sig_col[s], label=rf"$\sigma={s}$ measured")
        ax.semilogy(r, theory, "-", lw=0.8, color=COLORS["theory"])
    ax.plot([], [], "-", lw=0.8, color=COLORS["theory"], label=r"$e^{-(2\pi\sigma r/N)^2}$")
    ax.set_ylim(1e-6, 12)
    ax.set_xlim(0, 33)
    shade_bands(ax)
    ax.set_xlabel("radial frequency $r$")
    ax.set_ylabel(r"$P_\mathrm{blur}(r)/P_\mathrm{white}(r)$")
    ax.set_title("(e) blur: convolution theorem", loc="left")
    ax.legend(loc="lower left", handlelength=1.0, borderaxespad=0.2)

    # (f) leakage
    ax = fig.add_subplot(gs[1, 2])
    ax.semilogy(r, P_rect[1:], "-o", ms=2.2, lw=0.9, color=OI["vermillion"], label="no window")
    ax.semilogy(r, P_hann[1:], "-o", ms=2.2, lw=0.9, color=OI["blue"], label="Hann")
    ax.axvline(8.5, color=COLORS["theory"], lw=0.7, ls="--")
    ax.set_ylim(1e-9, 10)
    ax.set_xlim(0, 33)
    shade_bands(ax)
    ax.set_xlabel("radial frequency $r$")
    ax.set_ylabel("$P(r)$")
    ax.set_title(r"(f) leakage, off-bin tone $k=8.5$", loc="left")
    ax.legend(loc="lower left", borderaxespad=0.2)

    savefig(fig, "fig0_validation")
    print("wrote figures/fig0_validation.pdf/.png and results/validation_toolkit.json")


if __name__ == "__main__":
    main()
