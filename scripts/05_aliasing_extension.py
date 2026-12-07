#!/usr/bin/env python
"""Temporal-aliasing (wagon-wheel) extension, end to end (owner: S3).

    python scripts/05_aliasing_extension.py            # full run (~15 min on 4 CPUs)
    python scripts/05_aliasing_extension.py --quick    # smoke test (~1 min)

Generates impulse-sampled and motion-blurred wheel videos, trains one small CNN next-frame predictor per condition
(same architecture, same seed), sweeps the normalised rate nu = N f_r / f_s over [0, 1.5], estimates the rotation
implied by each prediction and writes results/aliasing.json and figures/fig4_aliasing_fold.{pdf,png}.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from spectral_forensics.aliasing.cnn import n_params, predict, train_model
from spectral_forensics.aliasing.rate_estimate import estimate_rotation, spoke_contrast
from spectral_forensics.aliasing.wheel import (WheelLUT, box_sinc, fold, make_dataset, render_video,
                                               render_wheel)

ROOT = Path(__file__).resolve().parents[1]
SPOKES = (3, 4, 5, 6, 8)
COL = {"impulse": "#257de0", "blur": "#f47230"}  # categorical slots 1, 2 (validated palette)


def wrap(x):
    return x - np.floor(x + 0.5)


def circ_mean_std(x):
    """Circular mean and std (in spoke periods, period 1) of the finite entries of x."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan
    z = np.mean(np.exp(2j * np.pi * x))
    R = min(abs(z), 1.0)
    return float(wrap(np.angle(z) / (2 * np.pi))), float(np.sqrt(-2 * np.log(max(R, 1e-12))) / (2 * np.pi))


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def load_or_train(cond, X, Y, Xv, Yv, args):
    """Train (or, with --reuse, load the cached data/aliasing/*.pt model and its saved history)."""
    import torch
    from spectral_forensics.aliasing.cnn import build_model
    tag = f"{cond}_n{args.n_train}_e{args.epochs}_s{args.seed}"
    path = ROOT / "data" / "aliasing" / f"model_{tag}.pt"
    if args.reuse and path.exists():
        ck = torch.load(path, weights_only=False)
        model = build_model()
        model.load_state_dict(ck["state"])
        print(f"[{cond}] loaded cached model {path.name}", flush=True)
        return model, ck["hist"]
    model, hist = train_model(X, Y, Xv, Yv, epochs=args.epochs, seed=args.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "hist": hist}, path)
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-train", type=int, default=24000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true", help="load cached models from data/aliasing if present")
    args = ap.parse_args()
    if args.quick:
        args.n_train, args.n_val, args.epochs = 3000, 500, 2
    t_start = time.time()

    nu_grid = np.round(np.linspace(0.0, 1.5, 61), 6)
    # theta0 stepped by an irrational fraction of 2*pi, so no two are equivalent under any N-fold symmetry
    thetas = (0.1 + 2 * np.pi * 0.6180339887 * np.arange(4)) % (2 * np.pi)
    lut = WheelLUT(SPOKES)
    ref_fund = {n: spoke_contrast(render_wheel(n, 0.0), n)["fund"] for n in SPOKES}

    # Evaluation clips: identical (N, nu, theta0) design for both conditions.
    design = [(n, nu, th) for nu in nu_grid for n in SPOKES for th in thetas]

    out = {"nu": nu_grid.tolist(), "nu_alias": fold(nu_grid).tolist(), "conditions": {},
           "corr_pred_vs_alias": {}, "corr_pred_vs_true": {}, "corr_pred_vs_alias_all": {},
           "mae_vs_alias": {}, "train_loss": {}, "val_loss": {}, "train_curve": {}}
    for cond in ("impulse", "blur"):
        blur = cond == "blur"
        print(f"[{cond}] generating data", flush=True)
        rng = np.random.default_rng(args.seed + 1)          # same clip parameters for both conditions
        X, Y, *_ = make_dataset(lut, args.n_train, blur, rng)
        Xv, Yv, *_ = make_dataset(lut, args.n_val, blur, rng)
        print(f"[{cond}] training ({len(X)} samples, {args.epochs} epochs)", flush=True)
        model, hist = load_or_train(cond, X, Y, Xv, Yv, args)
        out["train_loss"][cond] = hist["train_loss"][-1]
        out["val_loss"][cond] = hist["val_loss"][-1]
        out["train_curve"][cond] = {"train": hist["train_loss"], "val": hist["val_loss"],
                                    "seconds": hist["seconds"]}
        del X, Y

        # Sweep. The evaluation clips are rendered directly (exact renderer, not the LUT).
        vids = np.stack([render_video(n, nu, 5, th, blur) for n, nu, th in design]).astype(np.float32)
        P = predict(model, vids[:, :4])
        est_pred = np.array([estimate_rotation(v[3], p, n) for v, p, (n, _, _) in zip(vids, P, design)])
        est_true = np.array([estimate_rotation(v[3], v[4], n) for v, (n, _, _) in zip(vids, design)])
        c_pred = np.array([spoke_contrast(p, n)["fund"] / ref_fund[n] for p, (n, _, _) in zip(P, design)])
        c_true = np.array([spoke_contrast(v[4], n)["fund"] / ref_fund[n] for v, (n, _, _) in zip(vids, design)])
        cs_pred = np.array([spoke_contrast(p, n)["std"] for p, (n, _, _) in zip(P, design)])
        mse_pred = np.mean((P - vids[:, 4]) ** 2, axis=(1, 2))
        nus = np.array([d[1] for d in design])

        res = {k: [] for k in ("pred_nu", "pred_nu_std", "contrast", "contrast_std_profile", "true_frame_nu",
                               "true_frame_contrast", "mse", "frac_match_alias")}
        for nu in nu_grid:
            sel = nus == nu
            m, s = circ_mean_std(est_pred[sel])
            res["pred_nu"].append(m)
            res["pred_nu_std"].append(s)
            res["contrast"].append(float(np.mean(c_pred[sel])))
            res["contrast_std_profile"].append(float(np.mean(cs_pred[sel])))
            res["true_frame_nu"].append(circ_mean_std(est_true[sel])[0])
            res["true_frame_contrast"].append(float(np.mean(c_true[sel])))
            res["mse"].append(float(np.mean(mse_pred[sel])))
            res["frac_match_alias"].append(float(np.mean(np.abs(wrap(est_pred[sel] - fold(nu))) < 0.05)))
        out["conditions"][cond] = res

        pa = np.array(res["pred_nu"])
        al = fold(nu_grid)
        ok = np.abs(al) < 0.45                                     # leave out the +/-0.5 ambiguity band
        out["corr_pred_vs_alias"][cond] = pearson(pa[ok], al[ok])
        out["corr_pred_vs_alias_all"][cond] = pearson(pa, al)
        out["corr_pred_vs_true"][cond] = pearson(pa[ok], nu_grid[ok])
        okb = ok & (np.abs(nu_grid - 1.0) > 0.1)                   # also away from the blur null at nu = 1
        out["mae_vs_alias"][cond] = {
            "all_abs_alias_lt_0.45": float(np.nanmean(np.abs(wrap(pa[ok] - al[ok])))),
            "excluding_nu_near_1": float(np.nanmean(np.abs(wrap(pa[okb] - al[okb])))),
            "nu_lt_0.45": float(np.nanmean(np.abs(wrap(pa[nu_grid < 0.45] - al[nu_grid < 0.45])))),
            "nu_0.55_to_0.9": float(np.nanmean(np.abs(wrap(pa[(nu_grid > 0.55) & (nu_grid < 0.9)]
                                                       - al[(nu_grid > 0.55) & (nu_grid < 0.9)])))),
        }
        print(f"[{cond}] train {out['train_loss'][cond]:.5f} val {out['val_loss'][cond]:.5f} "
              f"corr(pred, alias) {out['corr_pred_vs_alias'][cond]:.3f} "
              f"corr(pred, true) {out['corr_pred_vs_true'][cond]:.3f}", flush=True)

    out["sinc"] = box_sinc(nu_grid).tolist()
    above = nu_grid > 0.5
    out["mean_contrast_above_nyquist"] = {c: float(np.mean(np.array(out["conditions"][c]["contrast"])[above]))
                                          for c in out["conditions"]}
    out["mean_contrast_above_nyquist"]["sinc"] = float(np.mean(box_sinc(nu_grid[above])))
    out["config"] = {
        "image_size": 32, "supersample": 4, "ctx": 4, "n_spokes": list(SPOKES), "train_nu_range": [0.0, 1.5],
        "n_train": args.n_train, "n_val": args.n_val, "epochs": args.epochs, "batch": 128, "lr_max": 2e-3,
        "optimizer": "Adam + one-cycle LR", "loss": "MSE", "seed": args.seed, "blur_subrenders": 16,
        "shutter": 1.0, "eval_thetas": thetas.tolist(), "eval_clips_per_nu": len(SPOKES) * len(thetas),
        "n_params": n_params(model), "lut_size": lut.L,
        "pred_nu": "circular mean over clips of estimate_rotation(last input frame, CNN prediction)",
        "contrast": "N-th angular-harmonic amplitude of the prediction / that of a static impulse frame",
        "corr_note": "corr_pred_vs_alias / corr_pred_vs_true use grid points with |nu_alias| < 0.45; "
                     "corr_pred_vs_alias_all uses all 61 points",
        "runtime_s": None, "reused_cached_models": bool(args.reuse),
        "train_seconds": {c: round(out["train_curve"][c]["seconds"], 1) for c in out["train_curve"]},
    }
    out["config"]["runtime_s"] = round(time.time() - t_start, 1)
    rpath = ROOT / "results" / ("aliasing_quick.json" if args.quick else "aliasing.json")
    rpath.parent.mkdir(exist_ok=True)
    rpath.write_text(json.dumps(out, indent=1))
    print("wrote", rpath)
    make_figure(out, quick=args.quick)
    print(f"total {time.time() - t_start:.0f}s")


def make_figure(out, quick=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": "#222222", "xtick.color": "#555555",
                         "ytick.color": "#555555", "legend.frameon": False})
    nu = np.array(out["nu"])
    fig = plt.figure(figsize=(7.0, 4.6))
    gs = GridSpec(2, 2, height_ratios=[1.0, 0.62], hspace=0.55, wspace=0.26, figure=fig)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    nu_f = np.linspace(0, 1.5, 1201)
    al_f = fold(nu_f)
    al_f[np.abs(np.diff(al_f, prepend=al_f[0])) > 0.5] = np.nan   # break the sawtooth at its jumps

    # (a) predicted vs true rate
    ax1.plot(nu_f, nu_f, color="#bbbbbb", lw=1.2, ls=":", label=r"true $\nu$")
    ax1.plot(nu_f, al_f, color="#222222", lw=0.9, ls="--", label=r"fold $\nu_{\rm alias}$", zorder=5)
    for cond, mk in (("impulse", "o"), ("blur", "s")):
        r = out["conditions"][cond]
        ax1.errorbar(nu, r["pred_nu"], yerr=r["pred_nu_std"], fmt=mk, ms=3.2, lw=0.8, color=COL[cond],
                     mec="white", mew=0.5, capsize=0, label=f"CNN, {cond}")
    for x in (0.5, 1.0):
        ax1.axvline(x, color="#999999", lw=0.8)
    ax1.text(0.51, 1.42, "Nyquist\n" r"$\nu=\frac{1}{2}$", fontsize=7, color="#555555", va="top")
    ax1.set_xlabel(r"true rate $\nu = L f_r / f_s$ (spoke periods / frame)")
    ax1.set_ylabel("rate in CNN prediction")
    ax1.set_ylim(-0.6, 1.5)
    ax1.set_xlim(0, 1.5)
    ax1.legend(loc="upper left", fontsize=6.5, bbox_to_anchor=(0.0, 0.83))
    ax1.set_title("(a) predicted vs true rotation rate", loc="left", fontsize=8.5)

    # (b) spoke contrast
    ax2.plot(nu_f, box_sinc(nu_f), color="#222222", lw=1.2, ls="--", label=r"$|\mathrm{sinc}(\nu)|$ (box filter)")
    for cond, mk in (("impulse", "o"), ("blur", "s")):
        r = out["conditions"][cond]
        ax2.plot(nu, r["contrast"], mk + "-", ms=3.2, lw=1.0, color=COL[cond], mec="white", mew=0.5,
                 label=f"CNN, {cond}")
    ax2.plot(nu, out["conditions"]["blur"]["true_frame_contrast"], color=COL["blur"], lw=0.8, ls=":",
             label="true blurred frame")
    ax2.axvline(0.5, color="#999999", lw=0.8)
    ax2.axvline(1.0, color="#999999", lw=0.8)
    ax2.set_xlim(0, 1.5)
    ax2.set_ylim(0, 1.15)
    ax2.set_xlabel(r"true rate $\nu$")
    ax2.set_ylabel("relative spoke contrast")
    ax2.legend(loc="center right", fontsize=6.5, bbox_to_anchor=(1.0, 0.62))
    ax2.set_title("(b) spoke contrast in the prediction", loc="left", fontsize=8.5)

    # (c) example frames
    show = (0.2, 0.5, 0.8, 1.0)
    sub = gs[1, :].subgridspec(2, 2 * len(show) + 1, wspace=0.08, hspace=0.12,
                               width_ratios=[0.55] + [1] * (2 * len(show)))
    for row, cond in enumerate(("impulse", "blur")):
        lab = fig.add_subplot(sub[row, 0])
        lab.axis("off")
        lab.text(1.0, 0.5, cond, ha="right", va="center", fontsize=7.5, color=COL[cond])
        for j, v in enumerate(show):
            vid = render_video(4, v, 2, 0.15, blur=cond == "blur")
            for k in range(2):
                a = fig.add_subplot(sub[row, 1 + 2 * j + k])
                a.imshow(vid[k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                a.set_xticks([]), a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(False)
                if row == 0 and k == 0:
                    a.set_title(rf"$\nu={v}$", fontsize=7.5, loc="left")
    fig.text(0.07, 0.385, r"(c) $L = 4$ wheel, two consecutive frames per $\nu$", fontsize=8.5)
    stem = ROOT / "figures" / ("fig4_aliasing_fold_quick" if quick else "fig4_aliasing_fold")
    stem.parent.mkdir(exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
