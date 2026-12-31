"""Clip reading and geometry, on videos made with ffmpeg."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from spectral_forensics import synth as Y
from spectral_forensics import video_io as vio

ROOT = Path(__file__).resolve().parents[1]
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def script(name):
    spec = importlib.util.spec_from_file_location(name[:-3], ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def encode(path, frames, fps, *extra):
    """Lossless RGB video."""
    h, w = frames.shape[1:3]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                    "-i", "-", "-c:v", "libx264rgb", "-qp", "0", "-preset", "ultrafast", *extra, str(path)],
                   input=frames.tobytes(), check=True)
    return path


def counting(n, h=480, w=848):
    """Frame t is flat grey with value t."""
    return np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, h, w, 3)).copy()


@needs_ffmpeg
@pytest.mark.filterwarnings("ignore:.*4K hides")
def test_read_video_is_exact_at_native_size(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (12, 480, 848, 3), dtype=np.uint8)
    got, info = vio.read_video(encode(tmp_path / "a.mkv", x, 24), seconds=0.5)
    np.testing.assert_array_equal(got, x)
    assert info["step"] == 1 and info["fps"] == pytest.approx(24, abs=0.05)


@needs_ffmpeg
@pytest.mark.filterwarnings("ignore:.*4K hides")
def test_high_frame_rates_drop_whole_frames(tmp_path):
    got, info = vio.read_video(encode(tmp_path / "a.mkv", counting(40), 120), seconds=8 / 24)
    assert info["step"] == 5
    np.testing.assert_array_equal(got[:, 0, 0, 0], np.arange(8) * 5)


@needs_ffmpeg
@pytest.mark.filterwarnings("ignore:.*4K hides")
def test_downsampling_averages_the_central_region(tmp_path):
    """1080p → 480 lines keeps coarse content and does not alias a pattern that is too fine to survive."""
    h, w = 1080, 1920
    yy, xx = np.mgrid[:h, :w]
    fine = 0.5 + 0.4 * np.sin(2 * np.pi * xx * 0.47)  # beyond the Nyquist frequency of the output (0.222)
    coarse = 0.5 + 0.4 * np.sin(2 * np.pi * yy / h * 3)
    for img, spread in ((fine, None), (coarse, 0.28)):
        f = np.repeat((img[None, ..., None] * 255).round().astype(np.uint8), 3, axis=-1)
        got, _ = vio.read_video(encode(tmp_path / "a.mkv", np.repeat(f, 2, 0), 24), seconds=1 / 24)
        sd = (got[0, 8:-8, 8:-8, 0] / 255).std()
        assert sd < 0.05 if spread is None else sd == pytest.approx(spread, abs=0.01)


@needs_ffmpeg
@pytest.mark.filterwarnings("ignore:.*4K hides")
def test_bad_takes_are_refused(tmp_path):
    small = counting(24, 90, 160)
    hdr = encode(tmp_path / "hdr.mp4", small, 24, "-color_trc", "arib-std-b67", "-color_primaries", "bt2020",
                 "-bsf:v", "h264_metadata=transfer_characteristics=18")
    with pytest.raises(ValueError, match="HDR"):
        vio.read_video(hdr, 0.5)
    with pytest.raises(ValueError, match="fps"):
        vio.read_video(encode(tmp_path / "30.mkv", small, 30), 0.5)
    with pytest.raises(ValueError, match="portrait"):
        vio.read_video(encode(tmp_path / "p.mkv", counting(24, 160, 90), 24), 0.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        vio.read_video(tmp_path / "p.mkv", 0.5, center_y=62)
    with pytest.raises(ValueError, match="too short"):
        vio.read_video(encode(tmp_path / "s.mkv", small, 24), 2.0)
    with pytest.raises(RuntimeError):
        vio.read_video(tmp_path / "missing.mkv", 1.0)


@needs_ffmpeg
@pytest.mark.filterwarnings("ignore:.*4K hides")
def test_portrait_strip_is_cut_where_asked(tmp_path):
    """Each row holds its own height in the picture, so the mean of the strip is its center."""
    x = np.broadcast_to(np.linspace(0, 255, 1600).round().astype(np.uint8)[None, :, None, None], (2, 1600, 848, 3)).copy()
    p = encode(tmp_path / "p.mkv", x, 24)
    for center, want in ((0.62, 0.62), (0.3, 0.3), (0.0, 0.15), (1.0, 0.85)):  # the strip is 0.3 high and stays inside
        got, _ = vio.read_video(p, 1 / 24, center_y=center)
        assert got.shape == (1, 480, 848, 3) and got.mean() / 255 == pytest.approx(want, abs=0.005)


@needs_ffmpeg
@pytest.mark.filterwarnings("ignore:.*4K hides")
def test_frames_cut_by_trimming_are_not_counted(tmp_path):
    """A stream copy from between keyframes keeps the earlier frames in the file and marks them as cut, like a phone's trim."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=4", "-c:v", "libx264", "-g", "48",
                    "-pix_fmt", "yuv420p", str(tmp_path / "full.mp4")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1.5", "-i", str(tmp_path / "full.mp4"), "-c", "copy",
                    str(tmp_path / "cut.mp4")], check=True)
    info = vio.probe(tmp_path / "cut.mp4")
    assert info["n_frames"] == 60 and info["fps"] == pytest.approx(24, abs=0.01)


@needs_ffmpeg
@pytest.mark.filterwarnings("ignore:.*4K hides")
def test_prepare_script_reports_bad_takes_and_resumes(tmp_path, capsys):
    takes = tmp_path / "takes"
    takes.mkdir()
    encode(takes / "a.mkv", counting(30, 90, 160), 24)
    encode(takes / "bad.mkv", counting(30, 90, 160), 25)
    (takes / "scenes.csv").write_text("scene,take_a,take_b,start_a,start_b,prompt\none,a.mkv,bad.mkv,,,\"x, y\"\n")
    args = ["--scenes", str(takes / "scenes.csv"), "--root", str(tmp_path / "out"), "--seconds", "1"]
    prep = script("10_prepare_clips.py")
    assert prep.main(args) == 1
    assert "one take B" in capsys.readouterr().err
    a = tmp_path / "out" / "clips" / "one_A.npy"
    assert vio.load_clip(a).shape == (24, 480, 848, 3)
    assert vio.load_meta(a)["scene"] == "one"
    (takes / "scenes.csv").write_text((takes / "scenes.csv").read_text() + "two,c.mov,d.mov,,,z\n")
    assert prep.main([*args, "--scene", "1"]) == 1
    assert "not filmed yet (2): c.mov, d.mov" in capsys.readouterr().err
    before = a.stat().st_mtime_ns
    encode(takes / "bad.mkv", counting(30, 90, 160), 24)
    assert prep.main([*args, "--scene", "0"]) == 0
    assert a.stat().st_mtime_ns == before  # untouched on the second run


def test_scene_list_and_captions_match():
    df = vio.load_scenes(ROOT / "takes" / "scenes.csv")
    assert set(df.columns) == {*vio.SCENE_COLUMNS, "center_y"}
    assert sorted(p.stem for p in (ROOT / "takes" / "prompts").glob("*.json")) == sorted(df["scene"])
    guide = (ROOT / "takes" / "README.md").read_text()
    for n, row in enumerate(df.itertuples(), 1):
        assert (row.take_a, row.take_b) == (f"{row.scene}_1.mov", f"{row.scene}_2.mov") and f"| {n} | `{row.scene}` |" in guide
        c = json.loads((ROOT / "takes" / "prompts" / f"{row.scene}.json").read_text())
        assert list(c) == ["subjects", "background_setting", "lighting", "aesthetics", "cinematography", "style_medium",
                           "artistic_style", "context", "actions", "text_and_signage_elements", "segments", "transitions",
                           "temporal_caption", "resolution", "aspect_ratio", "duration", "fps"]  # as in NVIDIA's example
        assert c["resolution"] == {"W": vio.COSMOS_WIDTH, "H": vio.HEIGHT} and c["fps"] == vio.FPS
        assert c["actions"][0]["description"] in row.prompt  # both models are told the same thing


def test_save_clip_leaves_no_partial_files(tmp_path):
    p = vio.save_clip(tmp_path / "x" / "c.npy", np.zeros((2, 4, 4, 3), np.uint8), {"seed": 3})
    assert vio.load_meta(p) == {"shape": [2, 4, 4, 3], "seed": 3}
    with pytest.raises(ValueError):
        vio.save_clip(p, np.zeros((2, 4, 4, 3)))

    def crash(f):
        f.write(b"half")
        raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        vio.write_atomic(tmp_path / "x" / "d.npy", crash)
    assert sorted(q.name for q in (tmp_path / "x").iterdir()) == ["c.json", "c.npy"]


def test_both_widths_give_the_same_crop():
    x = np.random.default_rng(1).integers(0, 256, (2, 480, 848, 3), dtype=np.uint8)
    c = vio.center_crop(x)
    assert c.shape == (2, 448, 448, 3)
    np.testing.assert_array_equal(c, vio.center_crop(vio.cosmos_width(x)))


def test_block_mean_and_faster():
    img = Y.sinusoid(448, 3, 0)
    small = vio.block_mean(img)
    assert small.shape == (64, 64) and small.mean() == pytest.approx(img.mean())
    clip = np.arange(20)[:, None]
    np.testing.assert_array_equal(vio.faster(clip, 9)[:, 0], [0, 1, 2, 3, 5, 6, 7, 8, 10])
    with pytest.raises(ValueError):
        vio.faster(clip, 20)
