#!/usr/bin/env python
"""Merge hand labels exported by labeling/index.html into results/break_labels.csv (owner: integrator).

Input labeling/manual_labels.csv has the columns game, seq, manual_break, status, note, labelled_at. status is one of
break, no_break or unsure. Output: the columns manual_break (step, empty unless status == break) and manual_status
(break / no_break / unsure / empty if not labelled) in results/break_labels.csv, with every other column kept.

scripts/04_figures_core.py uses these as the label source "manual":
  * break at t: broken at t;
  * no_break: reviewed, never broken;
  * unsure or not labelled: excluded from the hand-label analysis.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATUSES = {"break", "no_break", "unsure"}


def merge(labels: pd.DataFrame, manual: pd.DataFrame) -> pd.DataFrame:
    manual = manual.copy()
    manual["status"] = manual["status"].astype(str).str.strip()
    bad = set(manual["status"]) - STATUSES
    if bad:
        raise ValueError(f"unknown status values {bad}; expected {STATUSES}")
    if manual.duplicated(["game", "seq"]).any():
        raise ValueError("duplicate (game, seq) rows in the manual labels")
    mb = pd.to_numeric(manual["manual_break"], errors="coerce")
    if (manual["status"].eq("break") & mb.isna()).any():
        raise ValueError("a 'break' row has no manual_break step")
    manual["manual_break"] = mb.where(manual["status"].eq("break"))
    manual["seq"] = manual["seq"].astype(int)
    out = labels.drop(columns=[c for c in ("manual_break", "manual_status") if c in labels.columns])
    out = out.merge(manual[["game", "seq", "manual_break", "status"]].rename(columns={"status": "manual_status"}),
                    on=["game", "seq"], how="left")
    unknown = manual.merge(labels[["game", "seq"]], on=["game", "seq"], how="left", indicator=True)
    if (unknown["_merge"] == "left_only").any():
        raise ValueError("manual labels for rollouts not in break_labels.csv: "
                         f"{unknown.loc[unknown._merge == 'left_only', ['game', 'seq']].values.tolist()}")
    out["manual_break"] = out["manual_break"].astype("Int64")
    cols = list(labels.columns)
    if "manual_status" not in cols:
        cols.insert(cols.index("manual_break") + 1 if "manual_break" in cols else len(cols), "manual_status")
    if "manual_break" not in cols:
        cols.insert(cols.index("manual_status"), "manual_break")
    return out[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manual", type=Path, default=ROOT / "labeling" / "manual_labels.csv")
    ap.add_argument("--labels", type=Path, default=ROOT / "results" / "break_labels.csv")
    a = ap.parse_args()
    out = merge(pd.read_csv(a.labels), pd.read_csv(a.manual))
    out.to_csv(a.labels, index=False)
    s = out["manual_status"].fillna("not labelled").value_counts()
    print(f"merged into {a.labels}:\n{s.to_string()}")


if __name__ == "__main__":
    main()
