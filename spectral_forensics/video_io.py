"""Clips for the video-model tests: read phone video, crop, resize, store losslessly.

A clip is a uint8 array [T, H, W, 3] in a ``.npy`` file, with a ``.json`` file of the same name that records where it came
from. Clips are never stored as MP4, because lossy compression changes the high frequencies being measured.

Real clips are 848×480 at 24 fps. Cosmos works on the central 832 columns and Mochi on all 848, so both see the scene at
the same scale, and :func:`center_crop` returns the same 448×448 region of the scene for either width.
"""
from __future__ import annotations

import json
import os
import subprocess
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

HEIGHT, WIDTH, COSMOS_WIDTH = 480, 848, 832
FPS = 24
CROP, BLOCK = 448, 7  # 448 / 7 = 64, the DIAMOND frame size

SCENE_COLUMNS = ["scene", "take_a", "take_b", "start_a", "start_b", "prompt"]
_HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}


# ---------------------------------------------------------------------------------------------- stored clips
def save_clip(path: str | Path, frames: np.ndarray, meta: dict | None = None) -> Path:
    """Write frames and metadata. The ``.npy`` file appears last and in one step, so if it exists, it is complete."""
    path = Path(path)
    frames = np.asarray(frames)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected uint8 [T, H, W, 3], got {frames.dtype} {frames.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {"shape": list(frames.shape), **(meta or {})}
    write_atomic(path.with_suffix(".json"), lambda f: f.write((json.dumps(info, indent=1) + "\n").encode()))
    write_atomic(path, lambda f: np.save(f, frames))
    return path


def write_atomic(path: Path, write) -> None:
    """Call write(file object) on a temporary file, then rename it into place."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_clip(path: str | Path) -> np.ndarray:
    """The frames, memory-mapped: slicing reads only what it needs."""
    return np.load(path, mmap_mode="r")


def load_meta(path: str | Path) -> dict:
    p = Path(path).with_suffix(".json")
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------------------------------------- geometry
def center_crop(frames: np.ndarray, size: int = CROP) -> np.ndarray:
    """Central size×size region of [..., H, W, 3]."""
    h, w = frames.shape[-3:-1]
    if h < size or w < size:
        raise ValueError(f"cannot crop {size}×{size} out of {h}×{w}")
    y, x = (h - size) // 2, (w - size) // 2
    return frames[..., y:y + size, x:x + size, :]


def cosmos_width(frames: np.ndarray) -> np.ndarray:
    """Central 832 columns of an 848-wide clip."""
    x = (frames.shape[-2] - COSMOS_WIDTH) // 2
    if x < 0:
        raise ValueError(f"clip is only {frames.shape[-2]} wide")
    return frames[..., x:x + COSMOS_WIDTH, :]


def block_mean(luma: np.ndarray, b: int = BLOCK) -> np.ndarray:
    """Average b×b blocks of [..., H, W]: an anti-aliased downsample by b."""
    h, w = luma.shape[-2:]
    if h % b or w % b:
        raise ValueError(f"{h}×{w} is not a multiple of {b}")
    return luma.reshape(luma.shape[:-2] + (h // b, b, w // b, b)).mean(axis=(-3, -1))


def faster(clip: np.ndarray, n: int, rate: float = 1.25) -> np.ndarray:
    """The first n frames of the clip played ``rate`` times faster (nearest earlier frame). It starts aligned with the
    original and drifts apart, with every frame still a real one."""
    idx = np.floor(np.arange(n) * rate + 1e-9).astype(int)
    if idx[-1] >= clip.shape[0]:
        raise ValueError(f"{n} frames at rate {rate} need a clip of {idx[-1] + 1} frames, got {clip.shape[0]}")
    return clip[idx]


# --------------------------------------------------------------------------------------------- reading video
def probe(path: str | Path) -> dict:
    """Frame rate, displayed size, colour transfer and timing regularity of a video file."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_entries", "packet=pts_time,flags",
           "-of", "json", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffprobe failed on {path}: {r.stderr.strip()}")
    d = json.loads(r.stdout)
    if not d.get("streams"):
        raise RuntimeError(f"{path} has no video stream")
    s = d["streams"][0]
    rot = next((int(x["rotation"]) for x in s.get("side_data_list", []) if "rotation" in x), 0)
    w, h = int(s["width"]), int(s["height"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    # Trimming a video on a phone keeps the cut frames in the file, flagged D (discard). Players and ffmpeg skip them.
    pts = np.sort([float(p["pts_time"]) for p in d.get("packets", []) if "pts_time" in p and "D" not in p.get("flags", "")])
    gaps = np.diff(pts)
    # Average over the file, not the container's nominal rate, which phones often get wrong.
    fps = 1.0 / gaps.mean() if gaps.size else float(Fraction(s.get("avg_frame_rate", "0/1")))
    med = np.median(gaps) if gaps.size else np.nan
    return {"width": w, "height": h, "fps": float(fps), "n_frames": int(pts.size),
            "transfer": s.get("color_transfer", "unknown"), "pix_fmt": s.get("pix_fmt", "unknown"),
            "codec": s.get("codec_name", "unknown"),
            "uneven": float(np.mean(np.abs(gaps - med) > 0.25 * med)) if gaps.size else 0.0}


def read_video(path: str | Path, seconds: float, start: float = 0.0, center_y: float | None = None) -> tuple[np.ndarray, dict]:
    """Read ``seconds`` of a video from ``start`` as uint8 [T, 480, 848, 3] at 24 fps. Returns (frames, info).

    The source must run at 24 fps or a whole multiple of it, so frames are kept or dropped but never invented. HDR and
    portrait videos are refused: HDR stores brightness on a different curve, which changes the spectrum. A portrait video can
    be used if ``center_y`` says where to cut a landscape strip of full width: 0 is the top of the picture and 1 the bottom.
    """
    info = probe(path)
    if info["transfer"] in _HDR_TRANSFERS:
        raise ValueError(f"{path} is HDR ({info['transfer']}). Turn HDR video off in the camera settings and film it again.")
    if center_y is not None and not 0 <= center_y <= 1:
        raise ValueError(f"center_y must lie between 0 and 1, not {center_y}")
    if info["width"] < info["height"] and center_y is None:
        raise ValueError(f"{path} is portrait. Film in landscape, or set center_y in scenes.csv to cut out a landscape strip.")
    step = round(info["fps"] / FPS)
    if step < 1 or abs(info["fps"] / FPS - step) > 0.01:
        raise ValueError(f"{path} runs at {info['fps']:.2f} fps. Film at {FPS} fps (or a multiple such as 48 or 120).")
    if info["uneven"] > 0.01:
        warnings.warn(f"{path}: {info['uneven']:.0%} of the frames are unevenly timed; the temporal spectrum may suffer")
    if min(info["width"], info["height"]) < 2160:
        warnings.warn(f"{path}: only {info['width']}×{info['height']}; 4K hides camera compression better")

    n = int(round(seconds * FPS))
    aspect = f"{WIDTH}/{HEIGHT}"
    y = 0.5
    if center_y is not None:  # crop's y as a fraction of the free height, kept inside the picture
        strip = min(info["height"], info["width"] * HEIGHT / WIDTH) / info["height"]
        y = float(np.clip((center_y - strip / 2) / (1 - strip), 0, 1)) if strip < 1 else 0.5
    vf = (f"crop=w='min(iw,ih*{aspect})':h='min(ih,iw/({aspect}))':y='(ih-oh)*{y}',select='not(mod(n\\,{step}))',"
          f"scale={WIDTH}:{HEIGHT}:flags=area+accurate_rnd+full_chroma_int+full_chroma_inp")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(start), "-i", str(path), "-map", "0:v:0", "-vf", vf,
           "-fps_mode", "passthrough", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed on {path}: {r.stderr.decode(errors='replace').strip()}")
    frames = np.frombuffer(r.stdout, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    if frames.shape[0] < n:
        raise ValueError(f"{path}: wanted {n} frames from {start} s, got {frames.shape[0]}. The take is too short.")
    return frames, {**info, "source": Path(path).name, "start": start, "center_y": center_y, "step": step, "clip_fps": FPS}


def load_scenes(csv: str | Path) -> pd.DataFrame:
    """The scene list. Columns: SCENE_COLUMNS and optionally center_y, for portrait takes; start_a, start_b (seconds) and
    center_y may be empty."""
    df = pd.read_csv(csv, dtype={"scene": str, "take_a": str, "take_b": str, "prompt": str}, comment="#")
    missing = [c for c in SCENE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv} lacks columns {missing}")
    if df["scene"].duplicated().any() or df["scene"].isna().any():
        raise ValueError(f"{csv}: scene names must be present and unique")
    bad = [s for s in df["scene"] if not s.replace("_", "").replace("-", "").isalnum()]
    if bad:
        raise ValueError(f"{csv}: use letters, digits, - and _ in scene names, not {bad}")
    if "center_y" not in df:
        df["center_y"] = np.nan
    df["center_y"] = df["center_y"].astype(float)
    df[["start_a", "start_b"]] = df[["start_a", "start_b"]].fillna(0.0).astype(float)
    return df
