"""Paired per-step metrics and mean spectra from data/rollouts (columns: docs/data_format.md).

Writes results/metrics_{game}.csv (metrics.paired_metrics) and results/mean_spectra_{game}.npz (metrics.mean_spectra).
Needs only numpy/scipy/pandas/scikit-image (no torch). If ale-py is importable (the setup_env.sh venv), it also replays each real
episode and writes results/rollout_events.csv (game, seq, t, lives, reward, life_loss), one row per step with a
nonzero reward or a life loss, so analyses can check for confounds (DIAMOND never saw Breakout life-loss transitions:
it was trained with done_on_life_loss=True).

    python scripts/02_compute_metrics.py --games Breakout Pong Boxing
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_forensics.metrics import METRIC_COLUMNS, mean_spectra, paired_metrics  # noqa: E402

GAMES = ["Breakout", "Pong", "Boxing", "Freeway"]


def load_game(rollouts: Path, game: str, manifest: Path | None = None):
    files = sorted((rollouts / game).glob("seq_*.npz"))
    if manifest is not None and manifest.exists():
        man = pd.read_csv(manifest)
        want = sorted(man.loc[man.game == game, "seq"].astype(int))
        have = [int(f.stem.split("_")[1]) for f in files]
        if want and have != want:
            raise SystemExit(f"{game}: seq files {have} do not match the manifest {want} (generation unfinished?)")
    for f in files:
        z = np.load(f)
        assert str(z["game"]) == game, f
        real, gen = z["real"], z["gen"]
        ctx = int(z["ctx"])
        assert real.shape == gen.shape and real.dtype == gen.dtype == np.uint8, f
        assert (gen[:ctx] == real[:ctx]).all(), f"{f}: gen[:ctx] != real[:ctx]"
        yield int(f.stem.split("_")[1]), real, gen, ctx, int(z["seed"]), z["actions"]


def replay_events(game: str, seq: int, seed: int, actions: np.ndarray, real: np.ndarray) -> pd.DataFrame:
    from spectral_forensics.diamond_io import replay_events as _replay
    ev = _replay(game, seed, actions)
    # sanity: the replay must reproduce every stored real frame (determinism of the real env + action alignment)
    assert (ev["frames"] == real).all(), f"{game} seq {seq}: replay does not reproduce the stored real frames"
    t = np.flatnonzero((ev["reward"] != 0) | ev["life_loss"])
    return pd.DataFrame(dict(game=game, seq=seq, t=t, lives=ev["lives"][t], reward=ev["reward"][t],
                             life_loss=ev["life_loss"][t].astype(int)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=GAMES)
    ap.add_argument("--rollouts", type=Path, default=ROOT / "data" / "rollouts")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--manifest", type=Path, default=ROOT / "results" / "rollout_manifest.csv")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        import ale_py  # noqa: F401
        do_events = True
    except ImportError:
        do_events = False
        print("ale-py not available: skipping rollout_events.csv", flush=True)
    events = []

    for game in args.games:
        dfs, pairs, ctxs = [], [], set()
        for seq, real, gen, ctx, seed, acts in load_game(args.rollouts, game, args.manifest):
            dfs.append(paired_metrics(real, gen, game, seq))
            if do_events:
                events.append(replay_events(game, seq, seed, acts, real))
            pairs.append((real, gen))
            ctxs.add(ctx)
        if not dfs:
            print(f"[{game}] no rollouts found, skipping", flush=True)
            continue
        assert len(ctxs) == 1
        Ts = {len(r) for r, _ in pairs}
        assert len(Ts) == 1, f"{game}: mixed sequence lengths {Ts}"
        df = pd.concat(dfs, ignore_index=True)[METRIC_COLUMNS]
        df.to_csv(args.out / f"metrics_{game}.csv", index=False, float_format="%.6g")
        ms = mean_spectra(pairs, ctx=ctxs.pop())
        np.savez_compressed(args.out / f"mean_spectra_{game}.npz", **ms)
        late = df[df.t >= 4]
        print(f"[{game}] {len(dfs)} seqs x T={Ts.pop()}: mean mse(t>=4)={late.mse.mean():.4g} "
              f"ssim={late.ssim.mean():.3f} drift={late.drift.median():.3f}", flush=True)
    if events:
        ev_path = args.out / "rollout_events.csv"
        new = pd.concat(events, ignore_index=True)
        if ev_path.exists():  # keep other games' rows
            old = pd.read_csv(ev_path)
            new = pd.concat([old[~old.game.isin(new.game.unique())], new], ignore_index=True)
        new.to_csv(ev_path, index=False)
        print("wrote", ev_path, flush=True)


if __name__ == "__main__":
    main()
