"""Generate paired (real, DIAMOND) rollouts → data/rollouts/{game}/seq_XX.npz (layout: docs/data_format.md).

Resumable: existing sequence files are skipped. Writes results/rollout_manifest.csv at the end of every game.

    .venv/bin/python scripts/01_generate_rollouts.py --games Breakout Pong Boxing --n-seq 20 --T 500
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_forensics import diamond_io  # noqa: E402

CTX = 4


def atomic_savez(path: Path, compressed: bool = True, **arrays) -> None:
    """Write an npz via a temp file + os.replace so an interrupted job never leaves a truncated file behind."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        (np.savez_compressed if compressed else np.savez)(f, **arrays)
    os.replace(tmp, path)


def seq_path(out: Path, game: str, i: int) -> Path:
    return out / game / f"seq_{i:02d}.npz"


def write_manifest(out: Path, manifest: Path) -> pd.DataFrame:
    rows = []
    for game in diamond_io.GAMES:
        meta_p = out / game / "collection.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        for i, (seed, nres) in enumerate(zip(meta["seeds"], meta["n_resampled"])):
            p = seq_path(out, game, i)
            if p.exists():
                rows.append(dict(game=game, seq=i, seed=seed, T=meta["T"], n_resampled=nres,
                                 epsilon=meta["epsilon"], rollout_seed=meta["rollout_seeds"][i]))
    df = pd.DataFrame(rows, columns=["game", "seq", "seed", "T", "n_resampled", "epsilon", "rollout_seed"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=diamond_io.GAMES)
    ap.add_argument("--n-seq", type=int, default=20)
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "rollouts")
    ap.add_argument("--manifest", type=Path, default=ROOT / "results" / "rollout_manifest.csv")
    args = ap.parse_args()

    for game in args.games:
        gdir = args.out / game
        gdir.mkdir(parents=True, exist_ok=True)
        todo = [i for i in range(args.n_seq) if not seq_path(args.out, game, i).exists()]
        if not todo:
            print(f"[{game}] all {args.n_seq} sequences exist, skipping", flush=True)
            continue
        t0 = time.time()
        cache = gdir / f"real_cache_n{args.n_seq}_T{args.T}.npz"
        if cache.exists():
            z = np.load(cache)
            # caches written before seed0/epsilon were stored used the defaults 1000 / 0.05
            c_seed0 = int(z["seed0"]) if "seed0" in z else 1000
            c_eps = float(z["epsilon"]) if "epsilon" in z else 0.05
            if (c_seed0, c_eps) != (args.seed0, args.epsilon):
                raise SystemExit(f"{cache} was made with seed0={c_seed0}, epsilon={c_eps}; "
                                 f"delete it (and the seq files) to regenerate with new settings")
            real, acts, seeds, nres = z["real"], z["actions"], z["seeds"].tolist(), z["n_resampled"].tolist()
        else:
            real, acts, seeds, nres = diamond_io.collect_real(game, args.n_seq, T=args.T, seed0=args.seed0,
                                                              epsilon=args.epsilon, return_resampled=True)
            atomic_savez(cache, compressed=False, real=real, actions=acts, seeds=np.array(seeds),
                         n_resampled=np.array(nres), seed0=np.array(args.seed0), epsilon=np.array(args.epsilon))
        for i, (s, k) in enumerate(zip(seeds, nres)):
            if k:
                print(f"[{game}] seq {i:02d}: {k} early-terminating episode(s) discarded, using seed {s}", flush=True)
        print(f"[{game}] real collection: {time.time() - t0:.0f}s", flush=True)

        meta_p = gdir / "collection.json"
        rollout_seeds: list = [None] * args.n_seq
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            if meta["seeds"] != [int(s) for s in seeds] or meta["T"] != args.T:
                raise SystemExit(f"{meta_p} does not match the real-frame cache (different n_seq/T/seeds?)")
            rollout_seeds = meta["rollout_seeds"]
        # every existing seq file must hold the episode the cache says it does
        for i in range(args.n_seq):
            p = seq_path(args.out, game, i)
            if p.exists() and int(np.load(p)["seed"]) != int(seeds[i]):
                raise SystemExit(f"{p} has seed {int(np.load(p)['seed'])}, cache says {seeds[i]}")

        def save_meta() -> None:
            meta_p.write_text(json.dumps(dict(
                game=game, T=args.T, epsilon=args.epsilon, seeds=[int(s) for s in seeds],
                n_resampled=[int(k) for k in nres], rollout_seeds=rollout_seeds)))

        for b0 in range(0, len(todo), args.batch):
            idx = todo[b0:b0 + args.batch]
            t1 = time.time()
            # one torch seed per batch: seed0 + index of its first sequence
            bseed = args.seed0 + idx[0]
            gen = diamond_io.rollout_world_model(game, real[idx], acts[idx], ctx=CTX, seed=bseed, progress=True)
            for j, i in enumerate(idx):
                assert (gen[j, :CTX] == real[i, :CTX]).all()
                atomic_savez(seq_path(args.out, game, i), real=real[i], gen=gen[j], actions=acts[i],
                                    game=np.array(game), seed=np.array(int(seeds[i])), ctx=np.array(CTX))
            for i in idx:
                rollout_seeds[i] = bseed
            save_meta()
            print(f"[{game}] seqs {idx} done in {time.time() - t1:.0f}s", flush=True)
        write_manifest(args.out, args.manifest)
        print(f"[{game}] total {time.time() - t0:.0f}s", flush=True)
    df = write_manifest(args.out, args.manifest)
    print(df.groupby("game").size().to_string(), flush=True)


if __name__ == "__main__":
    main()
