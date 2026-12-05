"""Early-warning analysis (owner: S1). See docs/CONTRACT.md §3.4.

Rule: for each metric and game, a baseline mean μ and std σ are pooled over all sequences for steps
``BASELINE_STEPS`` (inclusive). A metric "crosses" at the first step t ≥ start at which
``direction · (x[t] − μ) > k σ`` holds for ``PERSIST`` consecutive steps. The lead time is
``break_step − cross_step`` (positive = the metric warned before the rollout broke).

NaN handling: a NaN sample never satisfies a condition (it breaks a run). Runs must fit completely inside the
series (a run that would extend past the last step does not count).

Metrics whose baseline window holds no finite values (``flicker_*`` is NaN for t < 31, so it has nothing in
t ∈ [5, 25]) fall back to a window of the same length that starts at the first step where the metric is finite
in any sequence; see :func:`baseline_stats`.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

BASELINE_STEPS: tuple[int, int] = (5, 25)
K_DEFAULT: float = 3.0
PERSIST: int = 5
METRIC_DIRECTION: dict[str, int] = {
    "mse": +1, "drift": +1, "ssim": -1,
    "corr_low": -1, "corr_mid": -1, "corr_high": -1,
    "share_high_gen": -1, "flicker_gen": +1,
}

LEAD_COLUMNS = ["game", "seq", "metric", "k", "break_step", "cross_step", "lead"]


def _first_run(cond: np.ndarray, persist: int, start: int) -> float:
    """First t ≥ start with cond[t:t+persist] all True (full window only); NaN if none."""
    cond = np.asarray(cond, dtype=bool)
    if cond.ndim != 1:
        raise ValueError(f"expected a 1-D series, got shape {cond.shape}")
    n = cond.size
    persist = max(int(persist), 1)
    start = max(int(start), 0)
    if n - start < persist:
        return float("nan")
    # run-length of consecutive Trues ending at each index
    c = np.concatenate([[0], np.cumsum(cond.astype(np.int64))])
    # window sum over [t, t+persist)
    win = c[persist:] - c[:-persist]  # length n - persist + 1, index t
    idx = np.nonzero(win[start:] == persist)[0]
    return float(idx[0] + start) if idx.size else float("nan")


def auto_break(ssim: np.ndarray, thresh: float = 0.5, persist: int = 10, start: int = 4) -> float:
    """First t ≥ start such that ssim[t:t+persist] < thresh for all of them; NaN if none.

    NaN SSIM values are not "< thresh". The whole window must lie inside the series.
    """
    x = np.asarray(ssim, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        cond = x < thresh
    return _first_run(cond, persist, start)


def _baseline_window(df: pd.DataFrame, metric: str, steps: tuple[int, int]) -> pd.Series:
    t = df["t"].to_numpy()
    sel = (t >= steps[0]) & (t <= steps[1])
    vals = pd.to_numeric(df.loc[sel, metric], errors="coerce")
    if np.isfinite(vals.to_numpy(dtype=np.float64)).any():
        return vals
    # Fallback: same-length window starting at the first step where the metric is finite.
    allv = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=np.float64)
    fin = np.isfinite(allv)
    if not fin.any():
        return vals
    t0 = int(t[fin].min())
    t0 = max(t0, steps[0])
    sel = (t >= t0) & (t <= t0 + (steps[1] - steps[0]))
    return pd.to_numeric(df.loc[sel, metric], errors="coerce")


def baseline_stats(df: pd.DataFrame, metric: str, steps: tuple[int, int] = BASELINE_STEPS) -> tuple[float, float]:
    """Pooled mean and std of df[metric] over rows with steps[0] ≤ t ≤ steps[1] (df = one game, all seqs).
    The std is floored at 1e-12.

    NaNs are ignored; the std is the population std (ddof = 0) of the pooled samples. If the window holds no finite
    values, a window of the same length starting at the metric's first finite step is used instead (needed for
    flicker_*, which is NaN for t < 31). If the metric is never finite, returns (NaN, NaN).
    """
    v = _baseline_window(df, metric, steps).to_numpy(dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(v)), float(max(np.std(v), 1e-12))


def baseline_start(df: pd.DataFrame, metric: str, steps: tuple[int, int] = BASELINE_STEPS) -> int:
    """First step of the baseline window actually used by baseline_stats (helper, not in the contract)."""
    t = df["t"].to_numpy()
    vals = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=np.float64)
    sel = (t >= steps[0]) & (t <= steps[1])
    if np.isfinite(vals[sel]).any() or not np.isfinite(vals).any():
        return int(steps[0])
    return max(int(t[np.isfinite(vals)].min()), int(steps[0]))


def crossing_step(x: np.ndarray, mu: float, sigma: float, direction: int, k: float = K_DEFAULT,
                  persist: int = PERSIST, start: int = 4) -> float:
    """First t ≥ start where direction*(x[t]-mu) > k*sigma for persist consecutive steps (NaN-safe); NaN if none."""
    if direction not in (1, -1):
        raise ValueError(f"direction must be +1 or -1, got {direction}")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"expected a 1-D series, got shape {x.shape}")
    if not (np.isfinite(mu) and np.isfinite(sigma)):
        return float("nan")
    with np.errstate(invalid="ignore"):
        cond = direction * (x - mu) > k * sigma
    return _first_run(cond, persist, start)


def _effective_break(row: pd.Series | None) -> float:
    if row is None:
        return float("nan")
    for col in ("manual_break", "auto_break"):
        if col in row.index:
            v = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
            if pd.notna(v):
                return float(v)
    return float("nan")


def lead_times(metrics: pd.DataFrame, labels: pd.DataFrame, metric_names: list[str] | None = None,
               k: float = K_DEFAULT) -> pd.DataFrame:
    """Columns game, seq, metric, k, break_step, cross_step, lead (= break_step - cross_step; positive = earlier
    warning). Effective break = manual_break if present, else auto_break. Baselines come per game.

    * One row per (game, seq, metric) for every (game, seq) present in ``metrics``. A sequence with no row in
      ``labels`` gets its break from ``auto_break(ssim)`` if an ``ssim`` column exists, else NaN.
    * ``lead`` is NaN if either the break or the crossing is missing (never breaks / never crosses).
    * Crossing search starts at step 4 (the first generated frame); for metrics that needed the baseline fallback
      (flicker, first defined at t = 31) it starts at the first defined step, so the search overlaps the baseline
      window exactly as it does for the other metrics.
    * Labels must have unique (game, seq) keys; label rows with a missing seq are ignored; a warning is issued when
      labels are given but some (game, seq) of ``metrics`` has no label row. Each sequence must have unique,
      non-negative t.
    """
    if metric_names is None:
        metric_names = [m for m in METRIC_DIRECTION if m in metrics.columns]
    for m in metric_names:
        if m not in METRIC_DIRECTION:
            raise KeyError(f"no direction known for metric {m!r}; add it to METRIC_DIRECTION")
        if m not in metrics.columns:
            raise KeyError(f"metric {m!r} not in metrics DataFrame")

    lab = {}
    if labels is not None and len(labels):
        for _, row in labels.iterrows():
            sq = pd.to_numeric(pd.Series([row["seq"]]), errors="coerce").iloc[0]
            if pd.isna(sq):
                continue
            key = (str(row["game"]), int(sq))
            if key in lab:
                raise ValueError(f"duplicate label rows for {key}")
            lab[key] = row

    rows = []
    unmatched = []
    for game, gdf in metrics.groupby("game", sort=True):
        base = {}
        for m in metric_names:
            mu, sd = baseline_stats(gdf, m)
            base[m] = (mu, sd, max(4, baseline_start(gdf, m)))
        for seq, sdf in gdf.groupby("seq", sort=True):
            t = sdf["t"].to_numpy(dtype=np.int64)
            if t.size == 0:
                continue
            if t.min() < 0 or np.unique(t).size != t.size:
                raise ValueError(f"({game}, {seq}): t must be unique and non-negative")
            T = int(t.max()) + 1

            def series(col):
                # Indexed by t so that missing or unsorted rows cannot shift positions.
                x = np.full(T, np.nan)
                x[t] = pd.to_numeric(sdf[col], errors="coerce").to_numpy(dtype=np.float64)
                return x

            key = (str(game), int(seq))
            if key in lab:
                brk = _effective_break(lab[key])
            else:
                if lab:
                    unmatched.append(key)
                brk = auto_break(series("ssim")) if "ssim" in sdf.columns else float("nan")
            for m in metric_names:
                mu, sd, start = base[m]
                cs = crossing_step(series(m), mu, sd, METRIC_DIRECTION[m], k=k, start=start)
                rows.append((str(game), int(seq), m, float(k), brk, cs, brk - cs))
    if unmatched:
        warnings.warn(f"{len(unmatched)} (game, seq) pairs have no label row; using auto_break(ssim) for them, "
                      f"e.g. {unmatched[:3]}", stacklevel=2)
    return pd.DataFrame(rows, columns=LEAD_COLUMNS)
