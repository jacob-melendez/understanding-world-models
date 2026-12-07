"""Object-tracking break labels (owner: S2). No MSE/SSIM anywhere: the label is independent of pixel similarity.

Outputs
* results/object_tracks_{game}.csv: game, seq, t, obj, present_real, present_gen, x_real, y_real, x_gen, y_gen, err_px
* results/break_labels.csv: adds object_break (d = 4 px), object_break_d3, object_break_d6, object_break_d8,
  object_break_obj, near_life_loss, and object_break_acq (d = 4, acquisition-gated variant: an object only counts as
  failing after the model once had it within d px since it last entered play; discounts unpredictable serves).
  All existing columns are kept.
* results/object_tracking_validation.json: real-frame detection rates, displacement stats, early-error quantiles,
  break counts
* figures/figS3_tracking_examples.png (+ .pdf): real/gen strips with tracked centroids for one sequence per game

    .venv/bin/python scripts/03b_object_breaks.py
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_forensics.tracking import GAME_SPECS, object_break, track_pair  # noqa: E402

GAMES = ["Breakout", "Pong", "Boxing", "Freeway"]
D_PRIMARY = 4.0
D_ALL = (3.0, 4.0, 6.0, 8.0)
EARLY = (4, 14)        # inclusive t range used to justify d
BOUNDARY_MARGIN = 2.5  # px: a real-frame absence next to the search-region edge is a legitimate occlusion/exit
LIFE_WINDOW = 10
CONTACT_PX = 6.0       # px: absence right after/before touching another tracked object = merged blob


def _track_one(args):
    game, path = args
    z = np.load(path)
    return track_pair(z["real"], z["gen"], game, int(Path(path).stem.split("_")[1]))


def absence_gaps(present: np.ndarray):
    gaps, t, T = [], 0, len(present)
    while t < T:
        if not present[t]:
            s = t
            while t < T and not present[t]:
                t += 1
            gaps.append((s, t))
        else:
            t += 1
    return gaps


def near_boundary(x: float, y: float, region) -> bool:
    y0, y1, x0, x1 = region
    m = BOUNDARY_MARGIN
    return (x - x0 < m) or (x1 - 1 - x < m) or (y - y0 < m) or (y1 - 1 - y < m)


def validate_real(tracks: pd.DataFrame, game: str) -> dict:
    """Detection rate on real frames. An absence run is 'explained' if it touches the sequence start/end or the last
    detection before / first after it lies within BOUNDARY_MARGIN px of the object's search-region edge (ball out of play,
    inside the brick wall, behind a Pong wall, paddle pushed into a wall) or within CONTACT_PX of another tracked object's
    centroid at that step (contact: e.g. the Breakout ball merges with the paddle into one blob that is too big for a
    ball). Unexplained absences count as misses."""
    out = {}
    pos = {(n, int(q)): s.sort_values("t")[["x_real", "y_real"]].to_numpy() for (n, q), s in tracks.groupby(["obj", "seq"])}
    for name, spec in GAME_SPECS[game].objects.items():
        n_frames = n_present = n_unexpl = n_gaps = n_gaps_unexpl = 0
        disp = []
        for _, s in tracks[tracks.obj == name].groupby("seq"):  # _ = seq
            s = s.sort_values("t")
            p = s.present_real.to_numpy() > 0
            x, y = s.x_real.to_numpy(), s.y_real.to_numpy()
            n_frames += len(p)
            n_present += int(p.sum())
            for a, b in absence_gaps(p):
                n_gaps += 1
                expl = a == 0 or b == len(p)
                if not expl:
                    expl = near_boundary(x[a - 1], y[a - 1], spec.region) or near_boundary(x[b], y[b], spec.region)
                if not expl:
                    for other in GAME_SPECS[game].objects:
                        if other == name:
                            continue
                        po = pos[(other, int(_))]
                        for tt in (a - 1, b):
                            if np.hypot(po[tt, 0] - x[tt], po[tt, 1] - y[tt]) <= CONTACT_PX:
                                expl = True
                if not expl:
                    n_unexpl += b - a
                    n_gaps_unexpl += 1
            both = p[1:] & p[:-1]
            disp.append(np.hypot(np.diff(x), np.diff(y))[both])
        disp = np.concatenate(disp)
        out[name] = dict(
            raw_detection_rate=n_present / n_frames,
            detection_rate_excl_legit=n_present / (n_present + n_unexpl),
            n_absence_runs=n_gaps, n_unexplained_runs=n_gaps_unexpl, unexplained_frames=n_unexpl,
            step_disp_median=float(np.median(disp)), step_disp_p99=float(np.quantile(disp, 0.99)),
            step_disp_max=float(disp.max()), frac_steps_disp_gt8=float(np.mean(disp > 8)))
    return out


def early_errors(tracks: pd.DataFrame) -> dict:
    """Errors over t in EARLY, per object: quantiles of err_px where both videos detect the object, and the fraction of
    real-present frames where gen misses it."""
    s = tracks[(tracks.t >= EARLY[0]) & (tracks.t <= EARLY[1])]
    out = {}
    for name, g in s.groupby("obj"):
        e = g.err_px.dropna().to_numpy()
        inreal = g[g.present_real > 0]
        out[name] = dict(n=int(len(e)), p50=float(np.median(e)), p90=float(np.quantile(e, 0.9)),
                         p99=float(np.quantile(e, 0.99)), frac_gt4=float(np.mean(e > 4)),
                         frac_missing_in_gen_given_real=float((inreal.present_gen == 0).mean()) if len(inreal) else None)
    return out


def audit_gen_misses(tracks: pd.DataFrame, game: str, rollouts: Path) -> dict:
    """Could a 'missing in gen' be a tracker miss? Re-detect gen frames where the object is present in real but missing in
    gen with a deliberately loose detector (tracking.loosen, alpha_min 0.12). Count how often it finds a blob within
    D_PRIMARY px of the real centroid (would-be false failures) and how often it finds one elsewhere."""
    from spectral_forensics.tracking import detect_all, loosen
    loose = loosen(GAME_SPECS[game])
    out = {}
    miss = tracks[(tracks.present_real > 0) & (tracks.present_gen == 0)]
    gens = {}
    for name in GAME_SPECS[game].objects:
        m = miss[miss.obj == name]
        near = far = 0
        for r in m.itertuples():
            if r.seq not in gens:
                gens[r.seq] = np.load(rollouts / game / f"seq_{int(r.seq):02d}.npz")["gen"]
            p, x, y, _ = detect_all(gens[r.seq][r.t], loose, alpha_min=0.12)[name]
            if p and np.hypot(x - r.x_real, y - r.y_real) <= D_PRIMARY:
                near += 1
            elif p:
                far += 1
        n_real = int((tracks[tracks.obj == name].present_real > 0).sum())
        out[name] = dict(n_missing_in_gen=int(len(m)), n_real_present=n_real, loose_found_within_d=near,
                         loose_found_elsewhere=far,
                         frac_of_misses_within_d=near / len(m) if len(m) else None)
    return out


def make_figure(examples, path_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    marks = {"ball": "o", "paddle": "s", "agent_paddle": "s", "cpu_paddle": "D", "white_boxer": "o", "black_boxer": "s"}
    cols = {"real": "#00c8ff", "gen": "#ff2bd6"}
    nsteps = 10
    fig, axes = plt.subplots(2 * len(examples), nsteps, figsize=(nsteps * 0.95, 2 * len(examples) * 1.0))
    for gi, (game, seq, real, gen, tr, brk, bobj) in enumerate(examples):
        T = len(real)
        hi = int(min(T - 1, (brk + 40) if np.isfinite(brk) else 200))
        ts = np.unique(np.linspace(0, hi, nsteps).round().astype(int))
        for row, (lab, v) in enumerate((("real", real), ("gen", gen))):
            for j in range(nsteps):
                ax = axes[2 * gi + row, j]
                ax.set_xticks([]), ax.set_yticks([])
                if j >= len(ts):
                    ax.axis("off")
                    continue
                t = ts[j]
                ax.imshow(v[t], interpolation="nearest")
                st = tr[tr.t == t]
                for r in st.itertuples():
                    pres = r.present_real if lab == "real" else r.present_gen
                    if pres:
                        x, y = (r.x_real, r.y_real) if lab == "real" else (r.x_gen, r.y_gen)
                        ax.plot(x, y, marks.get(r.obj, "o"), ms=5, mfc="none", mec=cols[lab], mew=1.0)
                if gi == 0 or row == 0:
                    ax.set_title(f"t={t}", fontsize=6, pad=1)
                if j == 0:
                    extra = ""
                    if row == 0:
                        extra = "\nbreak " + ("none" if not np.isfinite(brk) else f"t={int(brk)}") + (f"\n({bobj})" if bobj else "")
                    ax.set_ylabel(f"{game} s{seq:02d} {lab}{extra}", fontsize=5.5)
                if np.isfinite(brk) and t >= brk:
                    for sp in ax.spines.values():
                        sp.set_edgecolor("red"), sp.set_linewidth(1.5)
    fig.suptitle("Tracked centroids (cyan: real, magenta: gen; o ball/boxer, s/D paddle/boxer); red frame = at/after object_break",
                 fontsize=7)
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.01, top=0.93, wspace=0.05, hspace=0.45)
    fig.savefig(path_png, dpi=150)
    fig.savefig(path_png.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=GAMES)
    ap.add_argument("--rollouts", type=Path, default=ROOT / "data" / "rollouts")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--fig", type=Path, default=ROOT / "figures" / "figS3_tracking_examples.png")
    ap.add_argument("--fig-seq", type=int, nargs="+", default=None, help="sequence per game for the figure")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    labels_path = args.results / "break_labels.csv"
    labels = pd.read_csv(labels_path)
    events = pd.read_csv(args.results / "rollout_events.csv")
    val_path = args.results / "object_tracking_validation.json"
    validation = json.loads(val_path.read_text()) if val_path.exists() else {}
    examples = []
    new_rows = []

    for gi, game in enumerate(args.games):
        files = sorted((args.rollouts / game).glob("seq_*.npz"))
        with Pool(args.workers) as pool:
            parts = pool.map(_track_one, [(game, str(f)) for f in files])
        tracks = pd.concat(parts, ignore_index=True)
        tracks.to_csv(args.results / f"object_tracks_{game}.csv", index=False, float_format="%.3f")

        val = validate_real(tracks, game)
        early = early_errors(tracks)
        gen_audit = audit_gen_misses(tracks, game, args.rollouts)
        ll = events[(events.game == game) & (events.life_loss == 1)]
        brk_rows = []
        for seq, s in tracks.groupby("seq"):
            row = dict(game=game, seq=int(seq))
            for d in D_ALL:
                b, obj = object_break(s, d=d)
                key = "object_break" if d == D_PRIMARY else f"object_break_d{int(d)}"
                row[key] = b
                if d == D_PRIMARY:
                    row["object_break_obj"] = obj
            row["object_break_acq"] = object_break(s, d=D_PRIMARY, require_acquire=True)[0]
            for d in D_ALL:
                row[f"_acq_d{int(d)}"] = object_break(s, d=d, require_acquire=True)[0]
            b = row["object_break"]
            if game == "Breakout" and np.isfinite(b):
                lt = ll[ll.seq == seq].t.to_numpy()
                row["near_life_loss"] = bool(np.any(np.abs(lt - b) <= LIFE_WINDOW))
            else:  # no life-loss events exist for Pong/Boxing, or no break
                row["near_life_loss"] = pd.NA
            brk_rows.append(row)
        br = pd.DataFrame(brk_rows)
        new_rows.append(br)

        summ = {}
        for d in D_ALL:
            key = "object_break" if d == D_PRIMARY else f"object_break_d{int(d)}"
            v = br[key]
            summ[f"d{int(d)}"] = dict(n_break=int(v.notna().sum()), n_seq=int(len(v)),
                                      median=float(v.median()) if v.notna().any() else None,
                                      q25=float(v.quantile(.25)) if v.notna().any() else None,
                                      q75=float(v.quantile(.75)) if v.notna().any() else None)
        for d in D_ALL:
            v = br[f"_acq_d{int(d)}"]
            summ[f"acq_d{int(d)}"] = dict(n_break=int(v.notna().sum()), n_seq=int(len(v)),
                                          median=float(v.median()) if v.notna().any() else None)
        br = br.drop(columns=[f"_acq_d{int(d)}" for d in D_ALL])
        summ["trigger_objects_d4"] = br.object_break_obj.value_counts().to_dict()
        if game == "Breakout":
            nb = br.object_break.notna()
            summ["near_life_loss_d4"] = int(br.loc[nb, "near_life_loss"].astype(bool).sum())
            nba = br.object_break_acq.notna()
            summ["near_life_loss_acq_d4"] = int(sum(
                np.any(np.abs(ll[ll.seq == q].t.to_numpy() - b) <= LIFE_WINDOW)
                for q, b in zip(br.seq[nba], br.object_break_acq[nba])))
            summ["n_seq_with_life_loss"] = int(ll.seq.nunique())
        validation[game] = dict(real_validation=val, early_error_px=early, gen_miss_audit=gen_audit, breaks=summ)
        print(f"[{game}] real detection:", {k: round(v["detection_rate_excl_legit"], 3) for k, v in val.items()},
              "| early err p90:", {k: round(v["p90"], 2) for k, v in early.items()},
              "| gen-miss audit (within d):", {k: v["loose_found_within_d"] for k, v in gen_audit.items()},
              "| breaks:", {k: (v["n_break"], v["median"]) for k, v in summ.items() if k.startswith(("d", "acq"))},
              flush=True)

        fseq = args.fig_seq[gi] if args.fig_seq else int(br.sort_values("object_break").seq.iloc[len(br) // 2])
        z = np.load(args.rollouts / game / f"seq_{fseq:02d}.npz")
        rb = br[br.seq == fseq].iloc[0]
        examples.append((game, fseq, z["real"], z["gen"], tracks[tracks.seq == fseq], rb.object_break,
                         rb.object_break_obj))

    new = pd.concat(new_rows, ignore_index=True)
    newcols = ["object_break", "object_break_d3", "object_break_d6", "object_break_d8", "object_break_obj", "near_life_loss",
               "object_break_acq"]
    labels = labels.drop(columns=[c for c in newcols if c in labels.columns])
    # keep previously computed object columns of games not processed now
    old_obj = pd.read_csv(labels_path)
    if all(c in old_obj.columns for c in newcols):
        new = pd.concat([old_obj.loc[~old_obj.game.isin(new.game.unique()), ["game", "seq"] + newcols], new],
                        ignore_index=True)
    out = labels.merge(new[["game", "seq"] + newcols], on=["game", "seq"], how="left")
    for c in newcols[:4] + ["object_break_acq", "auto_break", "manual_break", "auto_break_chance"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c]).astype("Int64")
    out.to_csv(labels_path, index=False)
    val_path.write_text(json.dumps(validation, indent=2, default=lambda o: None if o is pd.NA else o))
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    make_figure(examples, args.fig)
    print("wrote", labels_path, val_path, args.fig)


if __name__ == "__main__":
    main()
