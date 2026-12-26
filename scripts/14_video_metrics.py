#!/usr/bin/env python
"""All measurements on the prepared, generated and control clips. CPU only.

  python scripts/14_video_metrics.py --root data/video --workers 8

Reads whatever clips exist under --root and skips comparisons whose clips are missing. Writes
  {root}/metrics/pairs.csv      every per-frame comparison (large, not committed)
  results/video/departures.csv  when each band departs, per scene
  results/video/slopes.csv      power trends and temporal statistics, per clip
  results/video/curves.csv      band power over time: median and quartiles over scenes
  results/video/spectra.npz     mean 2D log spectra, to look for seams and grid artefacts
  results/video/summary.json    test results and verdicts
Clips that the Cosmos safety filter changed are left out and listed in the summary.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker process

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from spectral_forensics import video_io as vio  # noqa: E402
from spectral_forensics import video_metrics as vm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = "SYNTHETIC"  # marker file written by dev_synthetic_clips.py
PAIRED = ("cosmos_continue", "cosmos_chain")
# generated set → its codec control, and the first frame that is not a copy of the real clip
SETS = {"cosmos_continue": ("cosmos", vm.CTX), "cosmos_chain": ("cosmos", vm.CTX), "cosmos_text": ("cosmos", 0),
        "mochi_text": ("mochi", 0)}


def find_generated(root: Path, kind: str, scene: str) -> tuple[dict[int, Path], list[str]]:
    """{seed: file} for one scene, and the names of clips the safety filter changed."""
    ok, changed = {}, []
    for p in sorted((root / "gen" / kind).glob(f"{scene}_s*.npy")):
        seed = p.stem[len(scene) + 2:]
        if not seed.isdigit():
            continue  # another scene whose name starts the same way
        if vio.load_meta(p).get("filter_changed", False):
            changed.append(f"{kind}/{p.name}")
        else:
            ok[int(seed)] = p
    return ok, changed


def scene_work(job: tuple[Path, str]) -> dict:
    """Every comparison and statistic for one scene."""
    root, scene = job
    path = {t: root / "clips" / f"{scene}_{t}.npy" for t in "AB"}
    load = lambda p: vm.Clip(vio.load_clip(p))  # noqa: E731
    A, B = (load(p) if p.exists() else None for p in path.values())
    codec = {m: load(p) for m in ("cosmos", "mochi") if (p := root / "codec" / m / f"{scene}_A.npy").exists()}
    pairs, frames, whole, log2d, changed = [], [], [], {}, []

    def compare(name, pair, ref, gen, n=None):
        d = vm.pair_metrics(ref, gen, n, full_ssim=name in PAIRED)
        pairs.append(d.assign(scene=scene, comparison=name, pair=pair))

    def describe(kind, seed, clip, fps, n=None):
        f, w = vm.clip_stats(clip, fps, n)
        frames.append(f.assign(scene=scene, kind=kind, seed=seed, fps=fps))
        whole.append({"scene": scene, "kind": kind, "seed": seed, **w})
        log2d.setdefault(kind, []).append(vm.mean_log2d(clip))

    longest = 0
    for kind in SETS:
        found, bad = find_generated(root, kind, scene)
        changed += bad
        clips = {seed: load(p) for seed, p in found.items()}
        for seed, clip in clips.items():
            describe(kind, seed, clip, vio.load_meta(found[seed])["fps"])
            if kind in PAIRED and A is not None:
                compare(kind, f"s{seed}", A, clip)
                longest = max(longest, len(clip))
        if kind in PAIRED:
            for i, j in itertools.combinations(sorted(found), 2):
                compare(f"seed:{kind}", f"s{i}-s{j}", clips[i], clips[j])
    if A is not None and longest:
        n = min(longest, int((len(A) - 1) / 1.25) + 1)
        compare("speed", "x1.25", A, vm.Clip(vio.faster(A.frames, n)))
        if B is not None:
            compare("chance", "A-B", A, B, longest)
        if "cosmos" in codec:
            compare("codec", "cosmos", A, codec["cosmos"], min(longest, len(codec["cosmos"])))
    for m, c in codec.items():
        describe(f"codec_{m}", 0, c, vio.FPS)
    if A is not None:
        describe("real", 0, A, vio.FPS, len(codec["cosmos"]) if "cosmos" in codec else None)
    cat = lambda x: pd.concat(x) if x else pd.DataFrame()  # noqa: E731
    return {"pairs": cat(pairs), "frames": cat(frames), "whole": whole, "changed": changed,
            "log2d": {k: (np.sum(v, axis=0), len(v)) for k, v in log2d.items()}}


def slope_table(frames: pd.DataFrame, kind: str, start: int, seconds: float) -> pd.DataFrame:
    rows = [{"scene": s, "seed": k, **vm.power_slopes(d, d.fps.iloc[0], start, seconds)}
            for (s, k), d in frames[frames.kind == kind].groupby(["scene", "seed"])]
    return pd.DataFrame(rows)


def paired_test(a: pd.Series, b: pd.Series) -> dict:
    from scipy import stats

    d = (a - b).dropna()
    if d.empty:
        return {"n_scenes": 0}
    return {"n_scenes": int(len(d)), "median_gen": float(a[d.index].median()), "median_real": float(b[d.index].median()),
            "frac_gen_lower": float((d < 0).mean()), "p": float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0}


def summarise(pairs: pd.DataFrame, frames: pd.DataFrame, whole: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    out, deps, slopes = {}, [], []
    chance = pairs[pairs.comparison == "chance"] if len(pairs) else pairs
    order = {}
    if len(chance):
        # the controls are cut to the length of the set they are compared with
        lengths = {k: int(pairs[pairs.comparison == k].t.max()) + 1 for k in PAIRED if (pairs.comparison == k).any()}
        for kind, n in lengths.items():
            for name in (kind, f"seed:{kind}", "speed", "codec"):
                d = pairs[(pairs.comparison == name) & (pairs.t < n)]
                if d.empty:
                    continue
                dep = vm.departures(d, chance[chance.t < n]).assign(set=kind, comparison=name)
                deps.append(dep)
                order.setdefault(kind, {})[name] = {s: vm.band_order(dep, s) for s in vm.SCALES}
    for kind, (codec, start) in SETS.items():
        g = frames[frames.kind == kind]
        ref_kind = f"codec_{codec}"
        if g.empty or not (frames.kind == ref_kind).any():
            continue
        r = frames[frames.kind == ref_kind]
        seconds = min(((x.t.max() + 1) / x.fps.iloc[0]) for x in (g, r))
        sg, sr = slope_table(frames, kind, start, seconds), slope_table(frames, ref_kind, start, seconds)
        slopes += [sg.assign(kind=kind, window_s=seconds), sr.assign(kind=ref_kind, window_s=seconds)]
        power = vm.compare_slopes(sg, sr, seconds - start / vio.FPS)
        res = {"power_change_log2": power, "loses_detail": vm.loses_detail(power)}
        w = whole.groupby(["kind", "scene"])[["temporal_share", "line_4", "line_6"]].mean()
        res["temporal_share_4_12_hz"] = paired_test(w.loc[kind]["temporal_share"], w.loc["real"]["temporal_share"])
        line = {"cosmos": "line_4", "mochi": "line_6"}[codec]
        res["temporal_line_at_codec_stride"] = paired_test(w.loc[kind][line], w.loc["real"][line])
        if kind in order:
            res["band_order"] = order[kind]
            res["diagnosis"] = vm.diagnose(order[kind][kind]["small"], power)
        out[kind] = res
    cols = ["scene", "seed", "kind", "window_s", *vm.BANDS]
    return (out, pd.concat(deps, ignore_index=True) if deps else pd.DataFrame(),
            pd.concat(slopes, ignore_index=True)[cols].drop_duplicates() if slopes else pd.DataFrame(columns=cols))


def power_curves(frames: pd.DataFrame) -> pd.DataFrame:
    """log2 band power relative to the scene's own codec control (its time average): median and quartiles over scenes."""
    f = frames.copy()
    f["codec"] = f.kind.map({**{k: f"codec_{c}" for k, (c, _) in SETS.items()}, "real": "codec_cosmos",
                             "codec_cosmos": "codec_cosmos", "codec_mochi": "codec_mochi"})
    rows = []
    for b in vm.BANDS:
        f["y"] = np.log2(f[f"power_{b}"] + 1e-10)
        base = f[f.kind.str.startswith("codec_")].groupby(["kind", "scene"])["y"].mean()
        f["rel"] = f["y"] - base.reindex(pd.MultiIndex.from_frame(f[["codec", "scene"]])).to_numpy()
        per_scene = f.dropna(subset=["rel"]).groupby(["kind", "fps", "t", "scene"])["rel"].mean()
        q = per_scene.groupby(["kind", "fps", "t"]).quantile([0.25, 0.5, 0.75]).unstack()
        q.columns = ["q25", "median", "q75"]
        rows.append(q.reset_index().assign(band=b))
    c = pd.concat(rows, ignore_index=True)
    c.insert(3, "seconds", c.t / c.fps)
    return c


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: results/video, or {root}/results for synthetic clips")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    synthetic = (a.root / SYNTHETIC).exists()
    out = a.out or (a.root / "results" if synthetic else ROOT / "results" / "video")
    if synthetic and out.resolve().is_relative_to(ROOT / "results"):
        ap.error("synthetic clips must not be written to results/")
    scenes = sorted(p.stem[:-2] for p in (a.root / "clips").glob("*_A.npy"))
    if not scenes:
        ap.error(f"no clips in {a.root / 'clips'}; run scripts/10_prepare_clips.py")

    jobs = [(a.root, s) for s in scenes]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(scene_work, jobs))
    else:
        parts = [scene_work(j) for j in jobs]
    pairs = pd.concat([p["pairs"] for p in parts], ignore_index=True)
    frames = pd.concat([p["frames"] for p in parts], ignore_index=True)
    whole = pd.DataFrame([w for p in parts for w in p["whole"]]).reindex(
        columns=["scene", "kind", "seed", "fps", "n_frames", "temporal_share", "line_4", "line_6"])
    results, deps, slopes = summarise(pairs, frames, whole)

    out.mkdir(parents=True, exist_ok=True)
    (a.root / "metrics").mkdir(exist_ok=True)
    pairs.to_csv(a.root / "metrics" / "pairs.csv", index=False, float_format="%.6g")
    deps.to_csv(out / "departures.csv", index=False)
    slopes.merge(whole, on=["scene", "kind", "seed"], how="left").to_csv(out / "slopes.csv", index=False, float_format="%.6g")
    if frames.kind.str.startswith("codec_").any():
        power_curves(frames).to_csv(out / "curves.csv", index=False, float_format="%.5g")
    kinds = sorted({k for p in parts for k in p["log2d"]})
    np.savez_compressed(out / "spectra.npz", **{
        k: (sum(p["log2d"][k][0] for p in parts if k in p["log2d"])
            / sum(p["log2d"][k][1] for p in parts if k in p["log2d"])).astype(np.float32) for k in kinds})
    summary = {"synthetic": synthetic, "n_scenes": len(scenes),
               "rules": {"theta": vm.THETA, "persist": vm.PERSIST, "alpha": vm.ALPHA, "min_loss_log2": vm.MIN_LOSS},
               "left_out_changed_by_safety_filter": sorted(x for p in parts for x in p["changed"]), "sets": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for kind, r in results.items():
        d = r.get("diagnosis", {}).get("verdict", "detail loss" if r["loses_detail"] else "no detail loss")
        c = r["power_change_log2"]
        print(f"{kind}: {d} (n = {c['n_scenes']}; power change over the clip, log2: high {c['high']['change']:+.2f}, "
              f"fine {c['fine']['change']:+.2f})")
    print(f"wrote {out}")
    return summary


if __name__ == "__main__":
    main()
