#!/usr/bin/env python
"""Controlled-object break labels (owner: integrator). This is the primary RQ2 label; see docs/CONTRACT.md §4.

The all-object `object_break` is dominated by unpredictable serves: the serve position isn't visible in DIAMOND's 4
context frames, so most of those breaks happen at t <= 25. Here the same rule (tracking.object_break: d px, 10-step
persistence, neutral steps) is applied only to the object the actions drive. Its start is visible in the context and
its motion is determined by the actions, so when the world model loses it, that is a genuine model failure.

Adds the columns ctrl_break (d = 4 px), ctrl_break_d3, ctrl_break_d6 and ctrl_break_d8 to results/break_labels.csv
(all other columns are kept).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spectral_forensics.tracking import object_break

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CONTROLLED = {"Breakout": ["paddle"], "Pong": ["agent_paddle"], "Boxing": ["white_boxer"], "Freeway": ["chicken"]}
DS = {"ctrl_break": 4.0, "ctrl_break_d3": 3.0, "ctrl_break_d6": 6.0, "ctrl_break_d8": 8.0}


def controlled_breaks(tracks: pd.DataFrame, game: str) -> pd.DataFrame:
    sub = tracks[tracks.obj.isin(CONTROLLED[game])]
    rows = []
    for seq, d in sub.groupby("seq"):
        rows.append({"game": game, "seq": int(seq), **{c: object_break(d, d=dd)[0] for c, dd in DS.items()}})
    return pd.DataFrame(rows)


def main():
    labels = pd.read_csv(RES / "break_labels.csv")
    labels = labels.drop(columns=[c for c in DS if c in labels.columns])
    parts = [controlled_breaks(pd.read_csv(RES / f"object_tracks_{g}.csv"), g)
             for g in CONTROLLED if (RES / f"object_tracks_{g}.csv").exists()]
    out = labels.merge(pd.concat(parts), on=["game", "seq"], how="left")
    out.to_csv(RES / "break_labels.csv", index=False)
    for g, d in out.groupby("game", sort=False):
        b = d["ctrl_break"]
        print(f"{g}: ctrl_break {int(b.notna().sum())}/{len(b)}, median {np.nanmedian(b) if b.notna().any() else 'n/a'}; "
              f"object_break {int(d.object_break.notna().sum())}/{len(d)} (t<=25: {int((d.object_break <= 25).sum())})")


if __name__ == "__main__":
    main()
