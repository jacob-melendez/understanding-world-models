"""Break labels + contact sheets.

* results/break_labels.csv: game, seq, auto_break, manual_break. auto_break = early_warning.auto_break(ssim) from
  results/metrics_{game}.csv; manual_break is empty unless an existing file already has a hand label (preserved).
  An extra (non-contract, appended) column auto_break_chance = auto_break(ssim, thresh=chance_g), where chance_g is the
  game's chance-level SSIM: the median SSIM between real frames of *different* sequences at the same step
  (a realistic but unrelated frame). Thresholds go to results/break_thresholds.json. Rationale: mostly static Atari
  scenes keep SSIM far above 0.5 even after the rollout has lost the game state (see docs/CONTRACT_CHANGES_S2.md).
* figures/contact_sheets/{game}_seq{XX}.png: real row over gen row every 20 steps (64 px tiles); auto break marked in
  red, chance-level break in blue.

    python scripts/03_label_breaks.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_forensics.early_warning import auto_break  # noqa: E402
from spectral_forensics.spectra import to_luma  # noqa: E402

GAMES = ["Breakout", "Pong", "Boxing", "Freeway"]
TILE, GAP, LABEL_H = 64, 2, 12


def chance_ssim(reals: list[np.ndarray], offsets=(1, 7), every: int = 10, start: int = 4) -> dict:
    """SSIM (luma, data_range=1, as in metrics.paired_metrics) between real frames of sequence i and sequence
    (i+k) mod n at the same step t, for k in offsets and t = start, start+every, ... Summary stats."""
    from skimage.metrics import structural_similarity
    n = len(reals)
    Y = [to_luma(r) for r in reals]
    T = min(len(y) for y in Y)
    v = [structural_similarity(Y[i][t], Y[(i + k) % n][t], data_range=1.0)
         for i in range(n) for k in offsets if (i + k) % n != i for t in range(start, T, every)]
    v = np.asarray(v)
    return dict(chance_ssim=float(np.median(v)), q10=float(np.quantile(v, 0.1)), q90=float(np.quantile(v, 0.9)),
                n_pairs=int(len(v)), offsets=list(offsets), every=every)


def contact_sheet(real: np.ndarray, gen: np.ndarray, step: int, brk: float, title: str,
                  brk2: float = float("nan")) -> Image.Image:
    T = len(real)
    ts = list(range(0, T, step))
    W = len(ts) * (TILE + GAP) + GAP
    H = LABEL_H + 2 * (TILE + GAP) + GAP + LABEL_H
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((GAP, 0), title, fill=(0, 0, 0))
    for j, t in enumerate(ts):
        x = GAP + j * (TILE + GAP)
        img.paste(Image.fromarray(real[t]), (x, LABEL_H + GAP))
        img.paste(Image.fromarray(gen[t]), (x, LABEL_H + 2 * GAP + TILE))
        after = np.isfinite(brk) and t >= brk
        d.text((x + 1, H - LABEL_H), str(t), fill=(200, 0, 0) if after else (0, 0, 0))
        if after:  # red frame around generated tiles at/after the auto break
            y0 = LABEL_H + 2 * GAP + TILE
            d.rectangle([x - 1, y0 - 1, x + TILE, y0 + TILE], outline=(220, 0, 0))
    for b, col in ((brk2, (0, 90, 255)), (brk, (220, 0, 0))):  # vertical markers at the exact break positions
        if np.isfinite(b):
            xb = GAP + int(round(b / step * (TILE + GAP)))
            d.line([(xb - 1, LABEL_H), (xb - 1, LABEL_H + 2 * (TILE + GAP))], fill=col, width=2)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=GAMES)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--rollouts", type=Path, default=ROOT / "data" / "rollouts")
    ap.add_argument("--sheets", type=Path, default=ROOT / "figures" / "contact_sheets")
    ap.add_argument("--step", type=int, default=20)
    args = ap.parse_args()

    lab_path = args.results / "break_labels.csv"
    manual: dict[tuple[str, int], float] = {}
    old = pd.DataFrame(columns=["game", "seq", "auto_break", "manual_break"])
    if lab_path.exists():
        old = pd.read_csv(lab_path)
        for r in old.itertuples():
            if pd.notna(r.manual_break):
                manual[(r.game, int(r.seq))] = r.manual_break

    thr_path = args.results / "break_thresholds.json"
    thresholds: dict = json.loads(thr_path.read_text()) if thr_path.exists() else {}
    rows = []
    args.sheets.mkdir(parents=True, exist_ok=True)
    for game in args.games:
        mpath = args.results / f"metrics_{game}.csv"
        if not mpath.exists():
            print(f"[{game}] no metrics, skipping", flush=True)
            continue
        m = pd.read_csv(mpath)
        seqs = sorted(m.seq.unique())
        files = {int(q): args.rollouts / game / f"seq_{int(q):02d}.npz" for q in seqs}
        have = all(f.exists() for f in files.values())
        if have:
            thr = chance_ssim([np.load(files[int(q)])["real"] for q in seqs])
            thresholds[game] = thr
        elif game in thresholds:
            thr = thresholds[game]
        else:
            thr = None
            print(f"[{game}] rollouts missing and no stored threshold: auto_break_chance left empty", flush=True)
        for seq, g in m.groupby("seq"):
            g = g.sort_values("t")
            assert (g.t.to_numpy() == np.arange(len(g))).all()
            ab = auto_break(g.ssim.to_numpy())
            abc = auto_break(g.ssim.to_numpy(), thresh=thr["chance_ssim"]) if thr else float("nan")
            rows.append(dict(game=game, seq=int(seq), auto_break=ab, manual_break=manual.get((game, int(seq))),
                             auto_break_chance=abc))
            f = files[int(seq)]
            if f.exists():
                z = np.load(f)
                fmt = lambda b: "none" if not np.isfinite(b) else str(int(b))  # noqa: E731
                title = (f"{game} seq {int(seq):02d}  top: real  bottom: DIAMOND  auto_break (red) = {fmt(ab)}  "
                         f"chance-level break (blue) = {fmt(abc)}")
                contact_sheet(z["real"], z["gen"], args.step, ab, title, brk2=abc).save(
                    args.sheets / f"{game}_seq{int(seq):02d}.png", optimize=True)
        sub = pd.DataFrame([r for r in rows if r["game"] == game])
        print(f"[{game}] auto_break: {sub.auto_break.notna().sum()}/{len(sub)} break (median {sub.auto_break.median()}); "
              f"chance thresh {thr['chance_ssim'] if thr else float('nan'):.4f}: "
              f"{sub.auto_break_chance.notna().sum()}/{len(sub)} break (median {sub.auto_break_chance.median()})",
              flush=True)

    cols = ["game", "seq", "auto_break", "manual_break", "auto_break_chance"]
    out = pd.DataFrame(rows, columns=cols)
    if "auto_break_chance" not in old.columns:
        old["auto_break_chance"] = pd.NA
    # keep rows (incl. hand labels) of games not processed in this run
    kept = old[~old.game.isin(out.game.unique())]
    out = pd.concat([kept, out], ignore_index=True) if len(kept) else out
    out["_g"] = out.game.map({g: i for i, g in enumerate(GAMES)}).fillna(len(GAMES))
    out = out.sort_values(["_g", "seq"]).drop(columns="_g").reset_index(drop=True)
    out["auto_break"] = out["auto_break"].astype("Int64")
    out["manual_break"] = pd.to_numeric(out["manual_break"]).astype("Int64")
    out["auto_break_chance"] = pd.to_numeric(out["auto_break_chance"]).astype("Int64")
    out[cols].to_csv(lab_path, index=False)
    thr_path.write_text(json.dumps(thresholds, indent=2))
    print("wrote", lab_path)


if __name__ == "__main__":
    main()
