"""Tests for the hand-labelling kit (07) and the label merge (07b)."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


kit = _load("labeling_kit", "07_labeling_kit.py")
merge_mod = _load("merge_manual", "07b_merge_manual_labels.py")


def _fake_rollouts(root: Path, game="Pong", n=2, T=45):
    rng = np.random.default_rng(0)
    for i in range(n):
        real = rng.integers(0, 256, (T, 64, 64, 3), dtype=np.uint8)
        gen = real.copy()
        gen[10:] = 255 - gen[10:]
        (root / game).mkdir(parents=True, exist_ok=True)
        np.savez(root / game / f"seq_{i:02d}.npz", real=real, gen=gen, actions=np.zeros(T, np.int64), ctx=np.array(4))


def test_sheet_layout_roundtrip():
    rng = np.random.default_rng(1)
    T = 45
    real = rng.integers(0, 256, (T, 64, 64, 3), dtype=np.uint8)
    gen = rng.integers(0, 256, (T, 64, 64, 3), dtype=np.uint8)
    sheet = np.asarray(kit.make_sheet(real, gen))
    g = kit.tile_geometry(T)
    assert sheet.shape == (g["sheet_h"], g["sheet_w"], 3) == (3 * 64, 20 * (128 + kit.GAP), 3)
    for t in (0, 19, 20, 44):
        r, c = divmod(t, g["cols"])
        y, x = r * 64, c * g["tile_w"]
        assert (sheet[y:y + 64, x:x + 64] == real[t]).all()
        assert (sheet[y:y + 64, x + 64 + g["gap"]:x + 128 + g["gap"]] == gen[t]).all()


def test_build_kit(tmp_path):
    _fake_rollouts(tmp_path / "roll")
    res = tmp_path / "res"
    res.mkdir()
    pd.DataFrame({"game": ["Pong", "Pong"], "seq": [0, 1], "ctrl_break": [12, np.nan],
                  "object_break": [11, 30]}).to_csv(res / "break_labels.csv", index=False)
    idx = kit.build(tmp_path / "roll", tmp_path / "kit", res)
    assert [r["seq"] for r in idx] == [0, 1]
    assert idx[0]["auto"] == {"ctrl_break": 12, "object_break": 11} and idx[1]["auto"]["ctrl_break"] is None
    html = (tmp_path / "kit" / "index.html").read_text()
    m = re.search(r"const INDEX = (\[.*?\]);\n", html)
    assert m and json.loads(m.group(1))[0]["file"] == "frames/Pong_seq00.webp"
    from PIL import Image
    im = np.asarray(Image.open(tmp_path / "kit" / "frames" / "Pong_seq00.webp").convert("RGB"))
    z = np.load(tmp_path / "roll" / "Pong" / "seq_00.npz")
    assert (im[0:64, 0:64] == z["real"][0]).all()  # lossless


def test_merge_manual_labels():
    labels = pd.DataFrame({"game": ["Pong"] * 3, "seq": [0, 1, 2], "auto_break": [np.nan] * 3,
                           "manual_break": [np.nan] * 3, "ctrl_break": [40.0, np.nan, 7.0]})
    manual = pd.DataFrame({"game": ["Pong", "Pong", "Pong"], "seq": [0, 1, 2], "manual_break": [33, "", 5],
                           "status": ["break", "no_break", "unsure"], "note": ["", "", ""], "labelled_at": ["x"] * 3})
    out = merge_mod.merge(labels, manual)
    assert list(out.columns[:5]) == ["game", "seq", "auto_break", "manual_break", "manual_status"]
    assert out.manual_break.tolist()[0] == 33 and pd.isna(out.manual_break[1]) and pd.isna(out.manual_break[2])
    assert out.manual_status.tolist() == ["break", "no_break", "unsure"]
    assert out.ctrl_break.tolist()[0] == 40.0
    with pytest.raises(ValueError):
        merge_mod.merge(labels, manual.assign(status=["break", "maybe", "unsure"]))
    with pytest.raises(ValueError):
        merge_mod.merge(labels, manual.assign(manual_break=["", "", ""]))
