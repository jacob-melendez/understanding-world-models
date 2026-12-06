"""Tests for spectral_forensics.tracking (no torch needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spectral_forensics.tracking import GAME_SPECS, detect_all, object_break, track, track_pair

ROLL = Path(__file__).resolve().parents[1] / "data" / "rollouts"


def blank(game: str) -> np.ndarray:
    return np.broadcast_to(np.array(GAME_SPECS[game].bg, dtype=np.uint8), (64, 64, 3)).copy()


def paint(f, y, x, color, bg, alpha=1.0):
    f[y, x] = np.round(np.array(bg) + alpha * (np.array(color) - np.array(bg))).astype(np.uint8)


# ---------- synthetic frames ----------

def test_blended_ball_subpixel_centroid():
    f = blank("Breakout")
    spec = GAME_SPECS["Breakout"]
    c = spec.objects["ball"].color
    paint(f, 40, 20, c, spec.bg, 0.5)   # ball straddling two pixels (INTER_AREA blend)
    paint(f, 40, 21, c, spec.bg, 0.5)
    d = detect_all(f, spec)
    assert d["ball"][0] and d["ball"][1] == pytest.approx(20.5) and d["ball"][2] == pytest.approx(40.0)
    assert not d["paddle"][0]


def test_colour_drift_tolerated_and_far_colour_rejected():
    spec = GAME_SPECS["Breakout"]
    f = blank("Breakout")
    f[45, 30] = (220, 90, 55)            # drifted red, residual ≈ 27 < tol
    assert detect_all(f, spec)["ball"][0]
    f = blank("Breakout")
    f[45, 30] = (60, 200, 60)            # green: not a ball
    assert not detect_all(f, spec)["ball"][0]


def test_size_gate_rejects_big_blob_and_picks_largest_valid():
    spec = GAME_SPECS["Breakout"]
    c = spec.objects["ball"].color
    f = blank("Breakout")
    f[35:39, 10:16] = c                  # 24 px red blob: too big for a ball (and outside paddle rows)
    assert not detect_all(f, spec)["ball"][0]
    paint(f, 50, 40, c, spec.bg, 1.0)    # real ball (mass 1)
    paint(f, 45, 50, c, spec.bg, 0.4)    # faint ghost (mass 0.4)
    d = detect_all(f, spec)["ball"]
    assert d[0] and (d[1], d[2]) == (40.0, 50.0)


def test_paddle_rows_and_ball_merge_with_paddle():
    spec = GAME_SPECS["Breakout"]
    c = spec.objects["paddle"].color
    f = blank("Breakout")
    f[57:59, 20:27] = c                  # paddle 2x7
    d = detect_all(f, spec)
    assert d["paddle"][0] and d["paddle"][1] == pytest.approx(23.0) and d["paddle"][2] == pytest.approx(57.5)
    assert not d["ball"][0]              # the paddle is too big to be the ball


def test_pong_white_ball_not_taken_as_orange_paddle():
    spec = GAME_SPECS["Pong"]
    f = blank("Pong")
    paint(f, 30, 8, spec.objects["ball"].color, spec.bg, 0.5)   # half-blended ball inside the CPU paddle column band
    d = detect_all(f, spec)
    assert d["ball"][0] and not d["cpu_paddle"][0]


def test_regions_exclude_walls_and_score():
    spec = GAME_SPECS["Pong"]
    f = blank("Pong")
    f[8, 30] = spec.objects["ball"].color   # in the top wall rows: never a ball
    assert not detect_all(f, spec)["ball"][0]
    spec = GAME_SPECS["Boxing"]
    f = blank("Boxing")
    f[2:6, 20:24] = (214, 214, 214)        # score digits area
    assert not detect_all(f, spec)["white_boxer"][0]


# ---------- break rule ----------

def mk_tracks(T, objs):
    """objs: {name: (present_real[T], present_gen[T], err[T])} -> long DataFrame like object_tracks csv."""
    rows = []
    for name, (pr, pg, err) in objs.items():
        rows.append(pd.DataFrame(dict(t=np.arange(T), obj=name, present_real=pr.astype(int), present_gen=pg.astype(int),
                                      err_px=np.where(pr & pg, err, np.nan))))
    return pd.concat(rows, ignore_index=True)


def test_object_break_rules():
    T = 60
    on = np.ones(T, bool)
    err = np.zeros(T)
    err[20:30] = 5.0                                   # exactly 10 steps above 4 px
    tr = mk_tracks(T, {"ball": (on, on, err), "paddle": (on, on, np.zeros(T))})
    assert object_break(tr, d=4) == (20.0, "ball")
    assert np.isnan(object_break(tr, d=6)[0])          # 5 px is within d = 6
    err9 = np.zeros(T)
    err9[20:29] = 5.0                                  # 9 steps only: no break
    assert np.isnan(object_break(mk_tracks(T, {"ball": (on, on, err9)}), d=4)[0])
    # missing in gen counts as failure; an object absent in real never fails
    pg = on.copy()
    pg[30:45] = False
    assert object_break(mk_tracks(T, {"ball": (on, pg, np.zeros(T))}), d=4)[0] == 30.0
    pr = on.copy()
    pr[30:45] = False
    assert np.isnan(object_break(mk_tracks(T, {"ball": (pr, pg, np.zeros(T))}), d=4)[0])
    # failures alternating between two objects still form one run
    e1, e2 = np.zeros(T), np.zeros(T)
    e1[10:15] = 9
    e2[15:20] = 9
    assert object_break(mk_tracks(T, {"a": (on, on, e1), "b": (on, on, e2)}), d=4)[0] == 10.0
    # start: failures before t = 4 do not count
    e = np.zeros(T)
    e[0:12] = 9
    assert np.isnan(object_break(mk_tracks(T, {"a": (on, on, e)}), d=4)[0])


def test_acquisition_gate():
    T = 60
    on = np.ones(T, bool)
    pr = on.copy()
    pr[:4] = False                                     # object enters play at t = 4 (a serve) ...
    err = np.full(T, 25.0)                             # ... at the wrong place, never matched
    tr = mk_tracks(T, {"ball": (pr, on, err)})
    assert object_break(tr, d=4)[0] == 4.0
    assert np.isnan(object_break(tr, d=4, require_acquire=True)[0])
    err2 = err.copy()
    err2[4:8] = 1.0                                    # matched for a while, then lost
    assert object_break(mk_tracks(T, {"ball": (pr, on, err2)}), d=4, require_acquire=True)[0] == 8.0
    # a chance crossing (1-2 matched steps) of two different trajectories does not count as acquisition
    err3 = err.copy()
    err3[20:22] = 1.0
    assert np.isnan(object_break(mk_tracks(T, {"ball": (pr, on, err3)}), d=4, require_acquire=True)[0])


def test_blind_steps_are_neutral():
    T = 60
    on = np.ones(T, bool)
    err = np.zeros(T)
    err[20:26] = 9.0                       # 6 failing steps
    err[28:32] = 9.0                       # 4 more after a 2-step real absence (ball merged with paddle)
    pr = on.copy()
    pr[26:28] = False
    paddle = (on, on, np.zeros(T))         # a matched object does not stop the neutral steps
    tr = mk_tracks(T, {"ball": (pr, on, err), "paddle": paddle})
    assert object_break(tr, d=4)[0] == 20.0
    pr2 = on.copy()
    pr2[26:30] = False                     # 4 blind steps > BLIND_MAX: the run resets
    err4 = np.zeros(T)
    err4[20:26] = 9.0
    err4[30:34] = 9.0
    assert np.isnan(object_break(mk_tracks(T, {"ball": (pr2, on, err4), "paddle": paddle}), d=4)[0])
    # a matched step (no blindness) resets the run
    err5 = np.zeros(T)
    err5[20:26] = 9.0
    err5[27:31] = 9.0
    assert np.isnan(object_break(mk_tracks(T, {"ball": (on, on, err5)}), d=4)[0])


# ---------- hand-picked real frames (skipped without the rollout data) ----------

needs_data = pytest.mark.skipif(not (ROLL / "Breakout" / "seq_00.npz").exists(), reason="needs data/rollouts")


@needs_data
def test_real_frames_hand_checked():
    # positions read off the frames by eye (seq_00, t = 40; see figures/contact_sheets)
    r = np.load(ROLL / "Breakout" / "seq_00.npz")["real"][40]
    d = detect_all(r, GAME_SPECS["Breakout"])
    assert d["ball"][0] and abs(d["ball"][1] - 24.5) < 1.5 and abs(d["ball"][2] - 38) < 1.5
    assert d["paddle"][0] and abs(d["paddle"][1] - 28.5) < 1.5 and abs(d["paddle"][2] - 57.5) < 1.0
    r = np.load(ROLL / "Pong" / "seq_00.npz")["real"][40]
    d = detect_all(r, GAME_SPECS["Pong"])
    assert d["ball"][0] and abs(d["ball"][1] - 34.5) < 1.5 and abs(d["ball"][2] - 12.5) < 1.5
    assert d["cpu_paddle"][0] and abs(d["cpu_paddle"][1] - 6.8) < 1.0 and abs(d["cpu_paddle"][2] - 19) < 1.5
    assert d["agent_paddle"][0] and abs(d["agent_paddle"][1] - 56.4) < 1.0
    r = np.load(ROLL / "Boxing" / "seq_00.npz")["real"][40]
    d = detect_all(r, GAME_SPECS["Boxing"])
    assert d["white_boxer"][0] and 16 <= d["white_boxer"][1] <= 22 and 25 <= d["white_boxer"][2] <= 40
    assert d["black_boxer"][0] and 25 <= d["black_boxer"][1] <= 34 and 26 <= d["black_boxer"][2] <= 41


@needs_data
def test_context_frames_match_exactly():
    z = np.load(ROLL / "Pong" / "seq_03.npz")
    tp = track_pair(z["real"][:8], z["gen"][:8], "Pong", 3)
    c = tp[tp.t < 4]
    assert (c.present_real == c.present_gen).all()
    assert (c.err_px.dropna() == 0).all()
    assert set(track(z["real"][:2], "Pong")) == set(GAME_SPECS["Pong"].objects)
