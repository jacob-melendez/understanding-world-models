"""Video metrics against the slower toolkit functions, the diagnosis rules, and scripts 14 and 15 end to end."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spectral_forensics import spectra as S
from spectral_forensics import video_io as vio
from spectral_forensics import video_metrics as vm

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name[:-3], ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------- fast versions = toolkit versions
@pytest.mark.parametrize("n,bands,rmax", [(64, S.BANDS, 32), (448, S.VIDEO_BANDS, 224)])
def test_fast_spectra_match_the_toolkit(n, bands, rmax):
    rng = np.random.default_rng(0)
    a = rng.random((3, n, n))
    b = 0.6 * a + 0.4 * rng.random((3, n, n))
    np.testing.assert_allclose(vm.ring_power(a, rmax), S.radial_profile(S.power_spectrum_2d(a), rmax=rmax), rtol=1e-9)
    fast = vm.band_corr(a, b, bands, rmax)
    for k in bands:
        np.testing.assert_allclose(fast[k], S.band_limited_corr(a, b, k, bands=bands), atol=1e-9)


def test_empty_bands_give_nan():
    flat = np.full((2, 64, 64), 0.5)
    assert all(np.isnan(v).all() for v in vm.band_corr(flat, flat, S.BANDS, 32).values())


def test_pair_metrics_of_identical_clips():
    x = np.random.default_rng(1).integers(0, 256, (4, 480, 848, 3), dtype=np.uint8)
    d = vm.pair_metrics(vm.Clip(x), vm.Clip(vio.cosmos_width(x)))  # both widths have the same crop
    assert len(d) == 8 and (d.mse == 0).all() and (d.drift == 0).all()
    np.testing.assert_allclose(d[["ssim", "corr_low", "corr_mid", "corr_high"]], 1)
    with pytest.raises(ValueError, match="need 5"):
        vm.pair_metrics(vm.Clip(x), vm.Clip(x), 5)


def test_temporal_line_finds_a_beat_at_the_codec_stride():
    rng = np.random.default_rng(2)
    noise = 0.5 + 0.02 * rng.standard_normal((96, 8, 8))
    beat = noise + 0.02 * np.cos(2 * np.pi * np.arange(96) / 4)[:, None, None]
    f, T0 = S.temporal_spectrum(noise, 24)
    _, T1 = S.temporal_spectrum(beat, 24)
    assert abs(vm.temporal_line(f, T0, 6.0)) < 0.5 and vm.temporal_line(f, T1, 6.0) > 2
    assert np.isnan(vm.temporal_line(f, T0, 6.3)) and np.isnan(vm.temporal_line(f, T0, 0.0))


# --------------------------------------------------------------------------------------------------- departures
def table(steps: dict, scene="s", n=60, **extra):
    """Correlation 1 before each band's step and 0 from it on."""
    t = np.arange(n)
    return pd.DataFrame({"scene": scene, "scale": "small", "t": t, "corr_fine": np.nan,
                         **{f"corr_{b}": (t < s).astype(float) for b, s in steps.items()}, **extra})


def test_departures_use_the_scenes_own_chance_level():
    pairs = table({"low": 40, "mid": 20, "high": 1000}, pair="s0")
    chance = table({"low": 0, "mid": 0, "high": 0})
    d = vm.departures(pairs, chance).set_index("band")["step"]
    assert d["low"] == 40 and d["mid"] == 20 and np.isnan(d["high"])
    # an error of 0.3 departs when unrelated clips differ by 0.4, but not when they differ by 1
    part = pairs.assign(corr_high=0.7)
    assert np.isnan(vm.departures(part, chance).set_index("band").step["high"])
    assert vm.departures(part, chance.assign(corr_high=0.6)).set_index("band").step["high"] == vm.CTX


def test_band_order_counts_scenes_not_seeds():
    chance = pd.concat([table({"low": 0, "mid": 0, "high": 0}, f"s{i}") for i in range(3)])
    pairs = pd.concat([table({"low": 40 + i, "mid": 30, "high": 10 + i}, f"s{i}", pair=f"p{j}") for i in range(3) for j in range(20)])
    o = vm.band_order(vm.departures(pairs, chance))
    assert o["n_scenes"] == 3 and o["high_before_low"] == 1
    assert o["p_high_vs_low"] == pytest.approx(0.25) and not o["high_first"]  # 60 pairs, but only 3 scenes


# ---------------------------------------------------------------------------------------------------- diagnosis
def slopes(change, n=20, seconds=4.0, noise=0.02):
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"scene": [f"s{i}" for i in range(n)], **{b: rng.normal(0, 0.1, n) for b in vm.BANDS}})
    gen = ref.copy()
    for b in vm.BANDS:
        gen[b] += change.get(b, 0) / seconds + rng.normal(0, noise, n)
    return vm.compare_slopes(gen, ref, seconds)


def test_compare_slopes_recovers_the_change():
    c = slopes({"high": -0.5, "fine": -2.0})
    assert c["high"]["change"] == pytest.approx(-0.5, abs=0.06) and c["high"]["p"] < 1e-4
    assert c["high"]["ci95"][0] < -0.5 + 0.06 and c["high"]["ci95"][1] < -0.4
    assert vm.loses_detail(c)
    assert not vm.loses_detail(slopes({"fine": +2.0}))          # gaining power is not a loss
    assert not vm.loses_detail(slopes({"fine": -0.03}, noise=1e-4))  # significant but negligible


def test_diagnosis_table():
    hold, fall = slopes({}), slopes({"high": -0.5, "fine": -1})
    first, last = {"frac_departed": 1.0, "high_first": True}, {"frac_departed": 1.0, "high_first": False}
    never = {"frac_departed": 0.1, "high_first": False}
    verdict = lambda o, p: vm.diagnose(o, p)["verdict"]  # noqa: E731
    assert verdict(first, hold) == "displacement" and verdict(first, fall) == "detail loss"
    assert verdict(last, hold) == "other order" and verdict(never, hold) == "neither"
    assert verdict(never, fall) == "detail loss"


# --------------------------------------------------------------------------------------------------- end to end
# 7 scenes is the fewest for which a two-sided Wilcoxon test can reach p < 0.025. The full gate uses 20 longer scenes.
@pytest.mark.parametrize("failure,verdict,seeds,frames", [("blur", "detail loss", 2, 53), ("speed", "displacement", 1, 33),
                                                          ("none", "neither", 1, 33), ("both", "detail loss", 1, 33)])
def test_known_failures_are_diagnosed(failure, verdict, seeds, frames, tmp_path):
    dev, metrics, figures = script("dev_synthetic_clips.py"), script("14_video_metrics.py"), script("15_figures_video.py")
    root = tmp_path / "clips"
    dev.main(["--root", str(root), "--failure", failure, "--scenes", "7", "--seeds", str(seeds), "--num-frames", str(frames),
              "--workers", "1"])
    if seeds > 1:  # as if the safety filter had changed one clip
        meta = root / "gen/cosmos_continue/scene00_s1.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "filter_changed": True}))
    s = metrics.main(["--root", str(root), "--workers", "1"])
    res = s["sets"]["cosmos_continue"]
    assert res["diagnosis"]["verdict"] == verdict
    assert res["power_change_log2"]["n_scenes"] == 7
    assert s["synthetic"] and s["left_out_changed_by_safety_filter"] == ["cosmos_continue/scene00_s1.npy"][:seeds - 1]
    assert ("seed:cosmos_continue" in res["band_order"]) == (seeds > 1)
    assert json.loads((root / "results/summary.json").read_text())["sets"].keys() == {"cosmos_continue"}
    assert figures.main(["--root", str(root)]) == ["fig_video_band_order", "fig_video_power"]
    assert (root / "figures/fig_video_power.png").stat().st_size > 10_000
    with pytest.raises(SystemExit):  # synthetic numbers must never land in the committed results
        metrics.main(["--root", str(root), "--out", str(ROOT / "results" / "video")])


def test_pilot_report_catches_misaligned_and_filtered_clips(tmp_path, capsys):
    report = script("16_pilot_report.py")
    rng = np.random.default_rng(4)
    real = np.repeat(rng.integers(0, 256, (20, 60, 53, 3), dtype=np.uint8), 8, 1).repeat(16, 2)
    vio.save_clip(tmp_path / "clips/s_A.npy", real, {"fps": 24})
    for other in ("codec/mochi/s_A.npy", "gen/mochi_text/s_s0.npy"):
        vio.save_clip(tmp_path / other, real, {"fps": 24})
    vio.save_clip(tmp_path / "codec/cosmos/s_A.npy", vio.cosmos_width(real) // 2 * 2, {"fps": 24})
    gen = lambda x, **k: vio.save_clip(tmp_path / "gen/cosmos_continue/s_s0.npy", vio.cosmos_width(x) // 2 * 2, {"fps": 24, **k})  # noqa: E731
    gen(real)
    assert report.main(["--root", str(tmp_path)]) and (tmp_path / "pilot/s.png").exists()
    gen(real[1:])  # one frame late
    assert not report.main(["--root", str(tmp_path)]) and "NOT ALIGNED" in capsys.readouterr().out
    gen(real, filter_changed=True)
    assert not report.main(["--root", str(tmp_path)])
    gen(real)
    (tmp_path / "gen/mochi_text/s_s0.npy").unlink()
    assert not report.main(["--root", str(tmp_path)]) and "MISSING gen/mochi_text" in capsys.readouterr().out
