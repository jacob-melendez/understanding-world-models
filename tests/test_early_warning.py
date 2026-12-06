import numpy as np
import pandas as pd
import pytest

from spectral_forensics.early_warning import (
    BASELINE_STEPS, METRIC_DIRECTION, auto_break, baseline_stats, crossing_step, lead_times,
)

nan = np.nan


# ------------------------------------------------------------------ auto_break
def test_auto_break_basic():
    s = np.ones(40)
    s[20:] = 0.3
    assert auto_break(s) == 20.0
    # a dip shorter than persist does not count
    s = np.ones(40)
    s[10:15] = 0.2
    s[25:] = 0.4
    assert auto_break(s) == 25.0
    # never breaks
    assert np.isnan(auto_break(np.ones(40)))
    # breaks too close to the end to fill the window: NaN
    s = np.ones(40)
    s[35:] = 0.1
    assert np.isnan(auto_break(s))
    assert auto_break(s, persist=5) == 35.0


def test_auto_break_start_and_threshold_strict():
    s = np.full(30, 0.1)
    assert auto_break(s) == 4.0  # context frames 0..3 skipped
    assert auto_break(s, start=0) == 0.0
    s = np.full(30, 0.5)
    assert np.isnan(auto_break(s))  # strict "<"


def test_auto_break_nan_breaks_run():
    s = np.ones(40)
    s[10:30] = 0.2
    s[15] = nan
    assert auto_break(s) == 16.0


# ------------------------------------------------------------------ crossing_step
def test_crossing_step_up_and_down():
    x = np.zeros(50)
    x[30:] = 10
    assert crossing_step(x, 0.0, 1.0, +1) == 30.0
    assert np.isnan(crossing_step(x, 0.0, 1.0, -1))
    assert crossing_step(-x, 0.0, 1.0, -1) == 30.0
    # threshold strict: exactly k*sigma is not a crossing
    y = np.zeros(50)
    y[30:] = 3.0
    assert np.isnan(crossing_step(y, 0.0, 1.0, +1, k=3.0))
    assert crossing_step(y, 0.0, 1.0, +1, k=2.9) == 30.0


def test_crossing_step_persist_and_nan():
    x = np.zeros(50)
    x[10:14] = 5  # only 4 steps < persist=5
    x[20:26] = 5
    assert crossing_step(x, 0, 1, +1) == 20.0
    x[22] = nan  # NaN breaks the run: 20,21 | 23,24,25 → no run of 5
    assert np.isnan(crossing_step(x, 0, 1, +1))
    x[26:30] = 5  # 23..29 is a run of 7
    assert crossing_step(x, 0, 1, +1) == 23.0
    assert np.isnan(crossing_step(x, nan, 1, +1))
    with pytest.raises(ValueError):
        crossing_step(x, 0, 1, 0)


def test_crossing_step_start():
    x = np.full(20, 9.0)
    assert crossing_step(x, 0, 1, +1) == 4.0
    assert crossing_step(x, 0, 1, +1, start=10) == 10.0
    assert np.isnan(crossing_step(x, 0, 1, +1, start=17))  # window would run past the end


# ------------------------------------------------------------------ baseline_stats
def _df(game, seq, values, metric="drift"):
    return pd.DataFrame({"game": game, "seq": seq, "t": np.arange(len(values)), metric: values})


def test_baseline_stats_pooled():
    a = np.arange(40.0)
    b = np.arange(40.0) + 100
    df = pd.concat([_df("G", 0, a), _df("G", 1, b)])
    mu, sd = baseline_stats(df, "drift")
    pooled = np.r_[a[5:26], b[5:26]]
    assert mu == pytest.approx(pooled.mean())
    assert sd == pytest.approx(pooled.std())
    mu, sd = baseline_stats(_df("G", 0, np.ones(40)), "drift")
    assert mu == 1.0 and sd == 1e-12  # floored


def test_baseline_stats_nan_and_fallback():
    v = np.r_[np.full(31, nan), np.arange(40.0)]  # like flicker: NaN for t < 31
    mu, sd = baseline_stats(_df("G", 0, v), "drift")
    win = v[31:52]  # same 21-step length, starting at the first finite step
    assert mu == pytest.approx(win.mean())
    assert sd == pytest.approx(win.std())
    assert np.isnan(baseline_stats(_df("G", 0, np.full(40, nan)), "drift")[0])
    v = np.arange(40.0)
    v[10] = nan
    mu, _ = baseline_stats(_df("G", 0, v), "drift")
    assert mu == pytest.approx(np.nanmean(v[5:26]))


# ------------------------------------------------------------------ lead_times
def _synthetic(game="Pong"):
    """3 sequences; drift steps up at 30, ssim drops at 40 (seq 0) / 50 (seq 1) / never (seq 2)."""
    rows = []
    T = 80
    rng = np.random.default_rng(0)
    for seq, brk, jump in [(0, 40, 30), (1, 50, 45), (2, None, None)]:
        t = np.arange(T)
        noise = rng.normal(0, 0.01, T)
        drift = 0.1 + noise
        mse = 0.001 + noise * 0.001
        ssim = np.full(T, 0.95)
        if jump is not None:
            drift[jump:] += 1.0
        if brk is not None:
            ssim[brk:] = 0.2
            mse[brk + 2:] += 1.0
        rows.append(pd.DataFrame({"game": game, "seq": seq, "t": t, "drift": drift, "ssim": ssim, "mse": mse}))
    return pd.concat(rows, ignore_index=True)


def test_lead_times_hand_checked():
    m = _synthetic()
    labels = pd.DataFrame({"game": ["Pong"] * 3, "seq": [0, 1, 2],
                           "auto_break": [40, 50, nan], "manual_break": [nan, 48, nan]})
    out = lead_times(m, labels, ["drift", "mse", "ssim"])
    assert list(out.columns) == ["game", "seq", "metric", "k", "break_step", "cross_step", "lead"]
    assert len(out) == 9
    get = lambda s, mt: out[(out.seq == s) & (out.metric == mt)].iloc[0]
    r = get(0, "drift")
    assert (r.break_step, r.cross_step, r.lead) == (40, 30, 10)
    r = get(1, "drift")  # manual label overrides auto
    assert (r.break_step, r.cross_step, r.lead) == (48, 45, 3)
    r = get(0, "mse")
    assert (r.cross_step, r.lead) == (42, -2)  # warned late → negative lead
    r = get(0, "ssim")
    assert (r.cross_step, r.lead) == (40, 0)
    r = get(2, "drift")  # never breaks and never crosses
    assert np.isnan(r.break_step) and np.isnan(r.cross_step) and np.isnan(r.lead)
    assert (out.k == 3.0).all()


def test_lead_times_baselines_per_game_and_label_fallback():
    m = pd.concat([_synthetic("Pong"), _synthetic("Boxing")], ignore_index=True)
    # Boxing has a much noisier baseline → its drift jump (1.0) must not cross at k = 3
    bx = m.game == "Boxing"
    rng = np.random.default_rng(1)
    m.loc[bx, "drift"] += rng.normal(0, 1.0, bx.sum())
    labels = pd.DataFrame({"game": ["Pong"], "seq": [0], "auto_break": [40], "manual_break": [""]})
    out = lead_times(m, labels, ["drift"])
    pong0 = out[(out.game == "Pong") & (out.seq == 0)].iloc[0]
    assert pong0.cross_step == 30 and pong0.break_step == 40
    # seq without a label row → auto_break from ssim column
    pong1 = out[(out.game == "Pong") & (out.seq == 1)].iloc[0]
    assert pong1.break_step == 50
    bx0 = out[(out.game == "Boxing") & (out.seq == 0)].iloc[0]
    assert np.isnan(bx0.cross_step) or bx0.cross_step != 30


def test_lead_times_default_metrics_and_flicker_fallback():
    m = _synthetic()
    m["flicker_gen"] = np.where(m.t < 31, nan, 0.1)
    m.loc[(m.seq == 0) & (m.t >= 60), "flicker_gen"] = 0.9
    out = lead_times(m, pd.DataFrame(columns=["game", "seq", "auto_break", "manual_break"]))
    assert set(out.metric) == {"drift", "ssim", "mse", "flicker_gen"}
    r = out[(out.seq == 0) & (out.metric == "flicker_gen")].iloc[0]
    assert r.cross_step == 60
    with pytest.raises(KeyError):
        lead_times(m, None, ["not_a_metric"])


def test_metric_direction_contract():
    assert METRIC_DIRECTION["ssim"] == -1 and METRIC_DIRECTION["drift"] == 1
    assert BASELINE_STEPS == (5, 25)


def test_lead_times_review_edge_cases():
    m = _synthetic()
    # gaps in t: auto_break fallback must use t, not row positions
    m2 = m[~((m.seq == 0) & m.t.isin(range(10, 20)))]
    out = lead_times(m2, None, ["ssim"])
    assert out[out.seq == 0].break_step.iloc[0] == 40
    # unsorted rows give the same result
    out_s = lead_times(m.sample(frac=1, random_state=0), None, ["drift"])
    assert out_s.sort_values(["seq"]).cross_step.tolist()[:2] == [30, 45]
    # duplicate label rows raise; NaN seq rows are ignored; unmatched labels warn
    dup = pd.DataFrame({"game": ["Pong", "Pong"], "seq": [0, 0], "auto_break": [40, 41], "manual_break": [nan, nan]})
    with pytest.raises(ValueError):
        lead_times(m, dup, ["drift"])
    lab = pd.DataFrame({"game": ["Pong", "Pong"], "seq": [0, nan], "auto_break": [40, 1], "manual_break": [nan, nan]})
    with pytest.warns(UserWarning):
        out = lead_times(m, lab, ["drift"])
    assert out[out.seq == 1].break_step.iloc[0] == 50
    # negative / duplicate t raise
    bad = m.copy()
    bad.loc[bad.index[0], "t"] = -1
    with pytest.raises(ValueError):
        lead_times(bad, None, ["drift"])
    with pytest.raises(ValueError):
        crossing_step(np.zeros((3, 10)), 0, 1, 1)


def test_flicker_search_starts_at_first_defined_step():
    from spectral_forensics.early_warning import baseline_start
    m = _synthetic()
    m["flicker_gen"] = np.where(m.t < 31, nan, 0.1 + 0.001 * np.sin(m.t))
    assert baseline_start(m, "flicker_gen") == 31
    assert baseline_start(m, "drift") == 5
    # a jump at 33 in one of 3 seqs inflates the pooled baseline σ, so test with a short 6-step spike in a long series
    m.loc[(m.seq == 0) & (m.t >= 33) & (m.t < 39), "flicker_gen"] = 0.9
    mu, sd = baseline_stats(m, "flicker_gen")
    assert 0.1 < mu < 0.9
    out = lead_times(m, None, ["flicker_gen"], k=1.5)
    assert out[out.seq == 0].cross_step.iloc[0] == 33  # searched from t = 31, not after the baseline window
