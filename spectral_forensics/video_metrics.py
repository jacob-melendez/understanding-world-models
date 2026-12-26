"""Spectral tests on video clips: per-frame metrics, when each band departs, and which kind of failure that is.

Every clip is reduced to its central 448×448 crop ("full") and to that crop's 7×7 block average ("small", 64×64, the DIAMOND
frame size). Bands are in cycles per crop, so low, mid and high mean the same at both scales; ``fine`` exists only at full scale.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.fft import rfft2
from skimage.metrics import structural_similarity

from . import early_warning as ew
from . import spectra as S
from .video_io import BLOCK, CROP, block_mean, center_crop

BANDS = S.VIDEO_BANDS
SCALES = {"full": (BANDS, 224), "small": (S.BANDS, 32)}
CTX = 5                       # real frames given to Cosmos; departures and slopes start after them
THETA, PERSIST = 0.5, 5       # the RQ1 rule: error above half the chance level for 5 frames
SLOPE_RANGE = (6, 100)        # radii for the 1/f^a fit at full scale
CHUNK = 32

# Fixed before any real clip was analysed.
ALPHA = 0.05
MIN_LOSS = 0.1                # log2 units over the whole clip (7% of the power); smaller changes are not called a loss


# ---------------------------------------------------------------------------------------------- fast ring sums
@lru_cache(maxsize=8)
def _half_rings(h: int, w: int, rmax: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Ring sums from scipy.fft.rfft2 output. The transform of a real image is symmetric, so rfft2 stores half of it; the columns
    that stand for two get weight 2. Returns the [rmax+1, h*(w//2+1)] matrix and each ring's size in the full plane."""
    ky = np.fft.fftfreq(h, 1 / h)[:, None]
    kx = np.arange(w // 2 + 1)[None]
    r = np.rint(np.hypot(ky, kx)).astype(int).ravel()
    weight = np.full((h, w // 2 + 1), 2.0)
    weight[:, 0] = 1
    if w % 2 == 0:
        weight[:, -1] = 1
    idx = np.nonzero(r <= rmax)[0]
    M = sparse.csr_matrix((weight.ravel()[idx], (r[idx], idx)), shape=(rmax + 1, r.size))
    return M, np.asarray(M.sum(axis=1)).ravel()


def _ring_sums(x: np.ndarray, shape: tuple[int, int], rmax: int) -> np.ndarray:
    return (_half_rings(*shape, rmax)[0] @ x.reshape(x.shape[0], -1).T).T


def ring_power(luma: np.ndarray, rmax: int) -> np.ndarray:
    """Same as radial_profile(power_spectrum_2d(luma), rmax)."""
    h, w = luma.shape[-2:]
    win = S.hann2d(h, w)
    X = rfft2((luma - luma.mean(axis=(-2, -1), keepdims=True)) * win)
    return _ring_sums(X.real ** 2 + X.imag ** 2, (h, w), rmax) / _half_rings(h, w, rmax)[1] / np.sum(win ** 2)


def band_corr(a: np.ndarray, b: np.ndarray, bands, rmax: int) -> dict[str, np.ndarray]:
    """Same as spectra.band_limited_corr for every band, for a, b [T, H, W].

    By Parseval, the inner product of two band-passed images is the sum of Re(A B*) over the band, so no inverse
    transforms are needed.
    """
    shape = a.shape[-2:]
    n = shape[0] * shape[1]
    A, B = rfft2(a), rfft2(b)
    ab, aa, bb = (_ring_sums(x, shape, rmax) for x in (A.real * B.real + A.imag * B.imag, A.real ** 2 + A.imag ** 2,
                                                       B.real ** 2 + B.imag ** 2))
    out = {}
    for k, (lo, hi) in bands.items():
        sab, saa, sbb = (x[..., lo:hi].sum(-1) for x in (ab, aa, bb))
        ok = (saa / n > n * 1e-18) & (sbb / n > n * 1e-18)  # the "constant image" test of band_limited_corr
        out[k] = np.where(ok, np.clip(sab / np.sqrt(np.where(ok, saa * sbb, 1.0)), -1, 1), np.nan)
    return out


# ---------------------------------------------------------------------------------------------- per-frame metrics
class Clip:
    """Frames [T, H, W, 3] uint8 with their radial spectra, computed once however many comparisons use the clip."""

    def __init__(self, frames: np.ndarray):
        self.frames = frames
        self._power: dict[str, np.ndarray] | None = None

    def __len__(self) -> int:
        return self.frames.shape[0]

    def luma(self, i: int, j: int) -> dict[str, np.ndarray]:
        full = S.to_luma(np.asarray(center_crop(self.frames[i:j])))
        return {"full": full, "small": block_mean(full, BLOCK)}

    def _scan(self) -> None:
        P = {k: [] for k in SCALES}
        self.small = []
        for i in range(0, len(self), CHUNK):
            x = self.luma(i, i + CHUNK)
            for k, (_, rmax) in SCALES.items():
                P[k].append(ring_power(x[k], rmax))
            self.small.append(x["small"])
        self._power = {k: np.concatenate(v) for k, v in P.items()}
        self.small = np.concatenate(self.small)

    def power(self, scale: str) -> np.ndarray:
        """P(r) for every frame, [T, rmax+1]."""
        if self._power is None:
            self._scan()
        return self._power[scale]


def pair_metrics(ref: Clip, gen: Clip, n: int | None = None, full_ssim: bool = True) -> pd.DataFrame:
    """Two clips → one row per (scale, t): mse, ssim, drift, corr_{band}. Compares the first n frames (default: as many as
    both have). MSE and SSIM are on luminance. SSIM at full scale is slow; without ``full_ssim`` it is NaN."""
    n = min(len(ref), len(gen)) if n is None else n
    if min(len(ref), len(gen)) < n:
        raise ValueError(f"need {n} frames, got {len(ref)} and {len(gen)}")
    rows = []
    for i in range(0, n, CHUNK):
        t = np.arange(i, min(i + CHUNK, n))
        R, G = ref.luma(i, t[-1] + 1), gen.luma(i, t[-1] + 1)
        for scale, (bands, rmax) in SCALES.items():
            r, g = R[scale], G[scale]
            corr = band_corr(g, r, bands, rmax)
            ssim = ([structural_similarity(x, y, data_range=1.0) for x, y in zip(g.astype(np.float32), r.astype(np.float32))]
                    if full_ssim or scale == "small" else np.nan)
            rows.append(pd.DataFrame({
                "scale": scale, "t": t, "mse": ((g - r) ** 2).mean((1, 2)), "ssim": ssim,
                "drift": S.spectral_drift(gen.power(scale)[t], ref.power(scale)[t], rmax=rmax),
                **{f"corr_{b}": corr.get(b, np.full(t.size, np.nan)) for b in BANDS}}))
    return pd.concat(rows).sort_values(["scale", "t"], ignore_index=True)


def clip_stats(clip: Clip, fps: float, n: int | None = None) -> tuple[pd.DataFrame, dict]:
    """What can be measured without a reference, over the first n frames: per-frame band power and spectral slope at full
    scale, and whole-clip temporal statistics."""
    P = clip.power("full")[:n]
    r = np.arange(SLOPE_RANGE[0], SLOPE_RANGE[1] + 1)
    frame = pd.DataFrame({"t": np.arange(len(P)), **{f"power_{b}": v for b, v in S.band_power(P, BANDS).items()},
                          "slope": np.polyfit(np.log(r), np.log(P[:, r] + S.EPS).T, 1)[0]})
    whole = {"fps": fps, "n_frames": len(P), "temporal_share": float("nan")}
    if len(P) >= 2 * fps:
        whole["temporal_share"] = S.temporal_band_share(clip.small[:n], fps)
        f, T = S.temporal_spectrum(clip.small[:n], fps)
        whole.update({f"line_{d}": temporal_line(f, T, fps / d) for d in (4, 6)})
    return frame, whole


def mean_log2d(clip: Clip, step: int = 8) -> np.ndarray:
    """Mean 2D log spectrum at full scale over every ``step``-th frame, to look for seams and grid artefacts."""
    x = S.to_luma(np.asarray(center_crop(clip.frames[::step])))
    return np.log(S.power_spectrum_2d(x) + S.EPS).mean(0)


def temporal_line(f: np.ndarray, T: np.ndarray, f0: float) -> float:
    """log2 of the temporal power at f0 over the geometric mean two bins to either side: > 0 if a line sticks out.
    (One bin away still lies in the Hann window's main lobe.) NaN if f0 is not on a bin or too close to an end."""
    i = int(np.argmin(np.abs(f - f0)))
    if abs(f[i] - f0) > 1e-6 or i < 3 or i + 2 >= len(f) or min(T[i - 2], T[i], T[i + 2]) <= 0:
        return float("nan")
    return float(np.log2(T[i]) - 0.5 * (np.log2(T[i - 2]) + np.log2(T[i + 2])))


# ------------------------------------------------------------------------------------------------- departures
def departures(pairs: pd.DataFrame, chance: pd.DataFrame, start: int = CTX) -> pd.DataFrame:
    """When each band departs. Input: pair_metrics tables with a ``scene`` column (and ``pair`` in ``pairs``).

    A band departs at the first frame ≥ start where 1 − correlation stays above half of the scene's chance level for 5
    frames. The chance level is the median of the same error between the scene's two takes, after the first ``start`` frames.
    Returns one row per (scene, pair, scale, band); ``step`` is NaN if the band never departs.
    """
    cols = {b: f"corr_{b}" for b in BANDS}
    late = chance[chance.t >= start]
    level = 1 - late.groupby(["scene", "scale"])[list(cols.values())].median()
    # Two takes that agree almost perfectly in a band give no usable yardstick for it.
    floor = 0.05 * level.groupby("scale").median()
    rows = []
    for (scene, pair, scale), d in pairs.groupby(["scene", "pair", "scale"]):
        d = d.sort_values("t")
        for b, c in cols.items():
            if b not in SCALES[scale][0] or (scene, scale) not in level.index:
                continue
            lv = max(level.loc[(scene, scale), c], floor.loc[scale, c])
            step = ew.crossing_step((1 - d[c]).to_numpy() / lv, 0.0, 1.0, +1, k=THETA, persist=PERSIST, start=start)
            rows.append((scene, pair, scale, b, step, len(d)))
    return pd.DataFrame(rows, columns=["scene", "pair", "scale", "band", "step", "n_frames"])


def band_order(dep: pd.DataFrame, scale: str = "small") -> dict:
    """Does the high band depart before the low band? Pairs of one scene are averaged first, so that scenes, not seeds, are the
    sample. A band that never departs counts as departing at the end of the clip."""
    d = dep[dep.scale == scale].copy()
    if d.empty:
        return {"n_scenes": 0}
    d["c"] = d["step"].fillna(d["n_frames"])
    d["departed"] = d["step"].notna()
    w = d.pivot_table(index="scene", columns="band", values="c", aggfunc="mean")
    dep_any = d[d.band != "fine"].groupby("scene")["departed"].mean()
    diff = (w["high"] - w["low"]).to_numpy()
    p = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    return {"n_scenes": int(len(w)), "median_step": {b: float(w[b].median()) for b in BANDS if b in w},
            "frac_departed": float(dep_any.mean()), "high_before_low": float(np.mean(diff < 0)),
            "low_before_high": float(np.mean(diff > 0)), "p_high_vs_low": p,
            "high_first": bool(p < ALPHA and np.median(diff) < 0)}


# ------------------------------------------------------------------------------------------- power over time
def power_slopes(frame: pd.DataFrame, fps: float, start: int = 0, seconds: float | None = None) -> dict[str, float]:
    """Slope of log2 band power against time, in log2 units per second, from frame ``start`` to ``seconds``."""
    d = frame[(frame.t >= start) & (frame.t / fps < (np.inf if seconds is None else seconds))]
    return {b: float(np.polyfit(d.t / fps, np.log2(d[f"power_{b}"] + S.EPS), 1)[0]) for b in BANDS}


def compare_slopes(gen: pd.DataFrame, ref: pd.DataFrame, duration: float, seed: int = 0) -> dict:
    """Does generated video gain or lose power over time, relative to its reference?

    gen: scene, seed, one column per band (slopes); ref: scene and bands. Since a straight-line fit is linear, the difference
    of two slopes is the slope of the log power ratio. Seeds are averaged within a scene; the test is over scenes.
    ``change`` is the median change over the whole clip in log2 units, with a 95% bootstrap interval.
    """
    g = gen.groupby("scene")[list(BANDS)].mean()
    r = ref.set_index("scene")[list(BANDS)]
    common = g.index.intersection(r.index)
    rng = np.random.default_rng(seed)
    out = {"n_scenes": int(len(common)), "duration_s": round(float(duration), 3)}
    if len(common) == 0:
        return out
    pick = rng.integers(0, len(common), (4000, len(common)))
    for b in BANDS:
        x = (g.loc[common, b] - r.loc[common, b]).to_numpy() * duration
        p = float(stats.wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
        lo, hi = np.percentile(np.median(x[pick], axis=1), [2.5, 97.5])
        out[b] = {"change": float(np.median(x)), "ci95": [float(lo), float(hi)], "p": p}
    return out


def loses_detail(cmp: dict) -> bool:
    """Power falls in the high or the fine band by at least MIN_LOSS. Two bands are tested, so each needs p < α/2."""
    return any(b in cmp and cmp[b]["p"] < ALPHA / 2 and cmp[b]["change"] <= -MIN_LOSS for b in ("high", "fine"))


def diagnose(order: dict, power: dict) -> dict:
    """The outcome table of docs/stretch_video_models.md.

    detail loss   high-frequency power falls over time, whatever the order of departure
    displacement  power holds and the high band departs first, which moved objects also do in a sharp video
    other order   the clips depart, but the high band is not first
    neither       power holds and most scenes never depart
    """
    loss, departed = loses_detail(power), order.get("frac_departed", 0.0) > 0.5
    if loss:
        verdict = "detail loss"
    elif not departed:
        verdict = "neither"
    else:
        verdict = "displacement" if order["high_first"] else "other order"
    return {"verdict": verdict, "loses_detail": loss, "departs": departed, "high_first": order.get("high_first", False)}
