"""Colour-blob object tracker for paired Atari rollouts (owner: S2).

Gives a break label that is independent of pixel similarity (no MSE or SSIM is used anywhere here).

Method, per game and object:
1. Restrict to the object's search region (play area minus score bar, walls and bricks).
2. Blend model: after the INTER_AREA downsampling to 64×64, a small sprite pixel is a mix p ≈ b + α (c − b) of the
   object colour c and the background b. For each pixel and each of the game's object colours we compute α
   (projection onto c − b) and the residual distance from that line. Each pixel is assigned to the colour with the smallest
   residual among those with α ≥ ALPHA_MIN (nearest-colour matching: e.g. a half-blended white Pong ball is closer to the
   white line than to the orange one). It belongs to the object if it is assigned to the object's colour and the residual
   is ≤ the object's tolerance, which also absorbs DIAMOND's colour drift.
3. Connected components (scipy.ndimage.label, 8-connectivity) of the object mask; keep components whose
   α-mass lies in the object's [area_min, area_max] (in pixel units). Among those, take the one with the largest α-mass.
   The choice never looks at the other video, so real and gen are tracked identically and independently.
4. Centroid = α-weighted mean (x, y) in pixel coordinates (x = column, y = row) of the chosen component; present = a
   component was found.

Break rule (``object_break``): first t ≥ start such that, for ``persist`` consecutive steps, some key object is present in
real and (a) present in gen with centroid error > d px or (b) missing in gen. Objects absent in real are skipped at that step
(ball out of play, ball inside the brick wall, paddle behind a wall).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

ALPHA_MIN = 0.3
_STRUCT8 = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class ObjSpec:
    color: tuple[int, int, int]
    region: tuple[int, int, int, int]  # y0, y1, x0, x1 (half-open)
    area: tuple[float, float]          # allowed α-mass of the component, in pixels
    tol: float = 40.0                   # max residual RGB distance from the blend line


@dataclass(frozen=True)
class GameSpec:
    bg: tuple[int, int, int]
    objects: dict[str, ObjSpec]


GAME_SPECS: dict[str, GameSpec] = {
    # Breakout: black play field. Ball and paddle share the red of the top brick row, so the ball is searched only
    # below the brick wall (rows 29..59, which includes the paddle rows: the area limits separate ball from paddle) and the
    # paddle in its rows (56..59). Interior columns 4..59 (side walls excluded). A paddle pushed into a side wall is
    # partly hidden, hence the low minimum area.
    "Breakout": GameSpec(bg=(0, 0, 0), objects={
        "ball": ObjSpec(color=(200, 72, 72), region=(29, 60, 4, 60), area=(0.3, 2.5)),
        "paddle": ObjSpec(color=(200, 72, 72), region=(56, 60, 4, 60), area=(2.0, 16.0)),
    }),
    # Pong: brown field between the white walls (rows 11..58). The ball has the walls' white, so walls are excluded by region.
    "Pong": GameSpec(bg=(144, 72, 17), objects={
        "ball": ObjSpec(color=(236, 236, 236), region=(11, 59, 0, 64), area=(0.3, 4.0)),
        # paddles move only vertically, at fixed columns: CPU (orange) on the left, agent (green) on the right
        "agent_paddle": ObjSpec(color=(92, 186, 92), region=(11, 59, 52, 64), area=(1.0, 12.0)),
        "cpu_paddle": ObjSpec(color=(213, 130, 74), region=(11, 59, 0, 12), area=(1.0, 12.0)),
    }),
    # Boxing: green ring interior (inside the ropes, rows 11..53, cols 13..50).
    "Boxing": GameSpec(bg=(110, 156, 66), objects={
        "white_boxer": ObjSpec(color=(214, 214, 214), region=(11, 54, 13, 51), area=(8.0, 80.0)),
        "black_boxer": ObjSpec(color=(0, 0, 0), region=(11, 54, 13, 51), area=(8.0, 80.0)),
    }),
}


def blend_alpha(frame: np.ndarray, color, bg) -> tuple[np.ndarray, np.ndarray]:
    """frame uint8/float [..., H, W, 3] → (alpha, residual) for the blend line bg + α (color − bg)."""
    p = np.asarray(frame, dtype=np.float64) - np.asarray(bg, dtype=np.float64)
    v = np.asarray(color, dtype=np.float64) - np.asarray(bg, dtype=np.float64)
    alpha = p @ v / (v @ v)
    resid = np.linalg.norm(p - alpha[..., None] * v, axis=-1)
    return alpha, resid


def object_masks(frame: np.ndarray, spec: GameSpec) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For a full frame [H, W, 3]: {obj: (mask [H, W] bool, weight α clipped to [0, 1])}, with nearest-colour assignment
    among the game's object colours and each object's region and tolerance applied."""
    colors = list(dict.fromkeys(o.color for o in spec.objects.values()))
    al, rs = zip(*(blend_alpha(frame, c, spec.bg) for c in colors))
    al, rs = np.stack(al), np.stack(rs)
    rs_valid = np.where(al >= ALPHA_MIN, rs, np.inf)
    best = np.argmin(rs_valid, axis=0)
    out = {}
    H, W = frame.shape[:2]
    for name, o in spec.objects.items():
        ci = colors.index(o.color)
        y0, y1, x0, x1 = o.region
        inreg = np.zeros((H, W), dtype=bool)
        inreg[y0:y1, x0:x1] = True
        mask = inreg & (best == ci) & np.isfinite(rs_valid[ci]) & (rs[ci] <= o.tol)
        out[name] = (mask, np.clip(al[ci], 0.0, 1.0))
    return out


def pick_blob(mask: np.ndarray, weight: np.ndarray, area: tuple[float, float]) -> tuple[bool, float, float, float]:
    """Largest-α-mass 8-connected component of mask with mass in [area_min, area_max] → (present, x, y, mass)."""
    lab, n = ndimage.label(mask, structure=_STRUCT8)
    if n == 0:
        return False, np.nan, np.nan, 0.0
    idx = np.arange(1, n + 1)
    w = np.where(mask, weight, 0.0)
    mass = np.asarray(ndimage.sum(w, lab, idx))
    ok = (mass >= area[0]) & (mass <= area[1])
    if not ok.any():
        return False, np.nan, np.nan, 0.0
    k = idx[ok][np.argmax(mass[ok])]
    ys, xs = np.nonzero(lab == k)
    ww = w[ys, xs]
    return True, float((xs * ww).sum() / ww.sum()), float((ys * ww).sum() / ww.sum()), float(ww.sum())


def detect_all(frame: np.ndarray, spec: GameSpec) -> dict[str, tuple[bool, float, float, float]]:
    """All objects of one frame [64, 64, 3] → {obj: (present, x, y, mass)}; x, y = NaN if absent."""
    masks = object_masks(frame, spec)
    return {name: pick_blob(*masks[name], spec.objects[name].area) for name in spec.objects}


def track(video: np.ndarray, game: str) -> dict[str, np.ndarray]:
    """video uint8 [T, 64, 64, 3] → {obj: array [T, 3] of (present, x, y)} (present as 0/1 float)."""
    spec = GAME_SPECS[game]
    dets = [detect_all(f, spec) for f in video]
    return {name: np.array([d[name][:3] for d in dets], dtype=np.float64) for name in spec.objects}


def track_pair(real: np.ndarray, gen: np.ndarray, game: str, seq: int):
    """Long-format tracks for one paired sequence (columns of results/object_tracks_{game}.csv)."""
    import pandas as pd
    tr, tg = track(real, game), track(gen, game)
    T = len(real)
    frames = []
    for name in GAME_SPECS[game].objects:
        r, g = tr[name], tg[name]
        pr, pg = r[:, 0] > 0, g[:, 0] > 0
        err = np.where(pr & pg, np.hypot(r[:, 1] - g[:, 1], r[:, 2] - g[:, 2]), np.nan)
        frames.append(pd.DataFrame(dict(game=game, seq=int(seq), t=np.arange(T), obj=name,
                                        present_real=pr.astype(int), present_gen=pg.astype(int),
                                        x_real=r[:, 1], y_real=r[:, 2], x_gen=g[:, 1], y_gen=g[:, 2], err_px=err)))
    return pd.concat(frames, ignore_index=True)


REACQUIRE_GAP = 3  # real absence of ≥ this many steps (ball out of play / re-serve) resets acquisition


def failure_matrix(tracks, d: float, require_acquire: bool = False) -> tuple[np.ndarray, list[str]]:
    """tracks: DataFrame of one (game, seq). Returns fail [n_obj, T] (bool) and object names. An object fails at t if it is
    present in real and either missing in gen or off by more than d px; it never fails when absent in real.

    require_acquire=True: an object can only fail after it has been *acquired*, i.e. present in both videos within d px at
    some earlier-or-same step since it last (re-)entered play (a real absence of ≥ REACQUIRE_GAP steps resets this). This
    discounts divergence that starts at an unpredictable spawn (a Breakout/Pong serve whose position is not visible in
    the context frames) and counts only objects the model once had right and then lost."""
    names = list(dict.fromkeys(tracks["obj"]))
    rows = []
    for name in names:
        s = tracks[tracks.obj == name].sort_values("t")
        pr = s.present_real.to_numpy() > 0
        pg = s.present_gen.to_numpy() > 0
        err = s.err_px.to_numpy()
        with np.errstate(invalid="ignore"):
            f = pr & (~pg | (err > d))
            ok = pr & pg & (err <= d)
        if require_acquire:
            acq, gap = False, 0
            for t in range(len(f)):
                gap = 0 if pr[t] else gap + 1
                if gap >= REACQUIRE_GAP:
                    acq = False
                if ok[t]:
                    acq = True
                if not acq:
                    f[t] = False
        rows.append(f)
    return np.array(rows), names


def object_break(tracks, d: float = 4.0, persist: int = 10, start: int = 4,
                 require_acquire: bool = False) -> tuple[float, str | None]:
    """First t ≥ start such that fail_any[t:t+persist] holds for every step (some key object fails at each step; it need not
    be the same object). Returns (t, triggering object) or (NaN, None). The triggering object is the one failing at
    the most steps of that window, ties broken by object order."""
    fail, names = failure_matrix(tracks, d, require_acquire=require_acquire)
    any_f = fail.any(axis=0)
    T = len(any_f)
    run = 0
    for t in range(start, T):
        run = run + 1 if any_f[t] else 0
        if run == persist:
            t0 = t - persist + 1
            counts = fail[:, t0:t + 1].sum(axis=1)
            return float(t0), names[int(np.argmax(counts))]
    return float("nan"), None
