"""Break labels + contact sheets.

* results/break_labels.csv: game, seq, auto_break, manual_break. auto_break = early_warning.auto_break(ssim) from
  results/metrics_{game}.csv; manual_break is empty unless an existing file already has a hand label (preserved).
* figures/contact_sheets/{game}_seq{XX}.png: real row over gen row every 20 steps (64 px tiles), auto break marked.

    python scripts/03_label_breaks.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_forensics.early_warning import auto_break  # noqa: E402

GAMES = ["Breakout", "Pong", "Boxing"]
TILE, GAP, LABEL_H = 64, 2, 12


def contact_sheet(real: np.ndarray, gen: np.ndarray, step: int, brk: float, title: str) -> Image.Image:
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
    if np.isfinite(brk):  # vertical marker at the exact break position
        xb = GAP + int(round(brk / step * (TILE + GAP)))
        d.line([(xb - 1, LABEL_H), (xb - 1, LABEL_H + 2 * (TILE + GAP))], fill=(220, 0, 0), width=2)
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

    rows = []
    args.sheets.mkdir(parents=True, exist_ok=True)
    for game in args.games:
        mpath = args.results / f"metrics_{game}.csv"
        if not mpath.exists():
            print(f"[{game}] no metrics, skipping", flush=True)
            continue
        m = pd.read_csv(mpath)
        for seq, g in m.groupby("seq"):
            g = g.sort_values("t")
            assert (g.t.to_numpy() == np.arange(len(g))).all()
            ab = auto_break(g.ssim.to_numpy())
            rows.append(dict(game=game, seq=int(seq), auto_break=ab, manual_break=manual.get((game, int(seq)))))
            f = args.rollouts / game / f"seq_{int(seq):02d}.npz"
            if f.exists():
                z = np.load(f)
                title = f"{game} seq {int(seq):02d}  top: real  bottom: DIAMOND  auto_break = " + \
                        ("none" if not np.isfinite(ab) else str(int(ab)))
                contact_sheet(z["real"], z["gen"], args.step, ab, title).save(
                    args.sheets / f"{game}_seq{int(seq):02d}.png", optimize=True)
        sub = pd.DataFrame([r for r in rows if r["game"] == game])
        print(f"[{game}] auto_break: {sub.auto_break.notna().sum()}/{len(sub)} break, "
              f"median {sub.auto_break.median()}", flush=True)

    out = pd.DataFrame(rows, columns=["game", "seq", "auto_break", "manual_break"])
    # keep rows (incl. hand labels) of games not processed in this run
    kept = old[~old.game.isin(out.game.unique())]
    out = pd.concat([kept, out], ignore_index=True) if len(kept) else out
    out["_g"] = out.game.map({g: i for i, g in enumerate(GAMES)}).fillna(len(GAMES))
    out = out.sort_values(["_g", "seq"]).drop(columns="_g").reset_index(drop=True)
    out["auto_break"] = out["auto_break"].astype("Int64")
    out["manual_break"] = pd.to_numeric(out["manual_break"]).astype("Int64")
    out.to_csv(lab_path, index=False)
    print("wrote", lab_path)


if __name__ == "__main__":
    main()
