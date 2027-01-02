#!/usr/bin/env python
"""Did the pilot work? Checks every clip under --root before the full run.

  python scripts/16_pilot_report.py --root "$ROOT"   → {root}/pilot/report.txt and {root}/pilot/{scene}.png

For each clip: seconds, peak GPU memory, and whether the safety filter changed it. For Cosmos continuations: whether the first 5
frames reproduce the real ones as well as the codec control does, which shows that the two videos are aligned. The picture
shows the same moments of every clip.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from spectral_forensics import video_io as vio

EXPECTED = ("codec/cosmos", "codec/mochi", "gen/cosmos_continue", "gen/mochi_text")
CTX, SHOWN, W, H = 5, (0.0, 0.5, 1.0, 2.0, 2.7, 3.7), 318, 180


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(255 ** 2 / max(np.mean((a.astype(float) - b.astype(float)) ** 2), 1e-9)))


def main(argv=None) -> bool:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args(argv)
    out = a.root / "pilot"
    out.mkdir(exist_ok=True)
    lines, good = [f"{'clip':44s} {'frames':>6s} {'seconds':>8s} {'peak GB':>8s}  notes"], True
    for real in sorted((a.root / "clips").glob("*_A.npy")):
        scene = real.stem[:-2]
        A = vio.load_clip(real)
        codec = a.root / "codec" / "cosmos" / f"{scene}_A.npy"
        clips = [real, *sorted((a.root / "codec").glob(f"*/{scene}_A.npy")), *sorted((a.root / "gen").glob(f"*/{scene}_s*.npy"))]
        missing = [e for e in EXPECTED if not any(str(p.parent).endswith(e) for p in clips)]
        rows = []
        for p in clips:
            x, m, notes = vio.load_clip(p), vio.load_meta(p), []
            name = p.stem if p == real else f"{p.parent.name}/{p.stem}"
            if m.get("filter_changed"):
                notes.append("CHANGED BY THE SAFETY FILTER")
                good = False
            if p.parent.name == "cosmos_continue":
                r = vio.cosmos_width(A[:CTX])
                got = psnr(x[:CTX], r)
                notes.append(f"first {CTX} frames match the real ones at {got:.1f} dB")
                if codec.exists():
                    want = psnr(vio.load_clip(codec)[:CTX], r)
                    notes[-1] += f" (codec control {want:.1f} dB)"
                    if got < want - 3:
                        notes.append("NOT ALIGNED")
                        good = False
            lines.append(f"{name:44s} {x.shape[0]:6d} {str(m.get('seconds', '')):>8s} {str(m.get('peak_gb', '')):>8s}  {'; '.join(notes)}")
            fps = m.get("fps", vio.FPS)
            strip = [Image.fromarray(np.asarray(x[min(round(s * fps), x.shape[0] - 1)])).resize((W, H)) for s in SHOWN]
            rows.append((name, strip))
        if missing:
            lines.append(f"{scene}: MISSING {', '.join(missing)}")
            good = False
        sheet = Image.new("RGB", (W * len(SHOWN), (H + 14) * len(rows)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (name, strip) in enumerate(rows):
            for j, im in enumerate(strip):
                sheet.paste(im, (j * W, i * (H + 14) + 14))
                draw.text((j * W + 3, i * (H + 14) + 1), f"{name if j == 0 else ''}  {SHOWN[j]} s", fill="black")
        sheet.save(out / f"{scene}.png")
    lines.append("OK" if good else "PROBLEMS FOUND, see the capital letters above")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return good


if __name__ == "__main__":
    main()
