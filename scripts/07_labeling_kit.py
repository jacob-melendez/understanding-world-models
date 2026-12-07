#!/usr/bin/env python
"""Hand-labelling kit for RQ2 (owner: integrator). The proposal says the visible break step of each rollout is hand-labelled.

Writes a self-contained, offline labelling page:
  labeling/index.html                  the labeller (open it in a browser by double-clicking; no server or install needed)
  labeling/frames/{game}_seq{XX}.webp  one lossless sprite sheet per rollout: for each step t a tile [real | gen]

How the human uses it is described in docs/HUMAN_TODO.md and at the top of the page. The page exports
labeling/manual_labels.csv (game, seq, manual_break, status, note, labelled_at), which
scripts/07b_merge_manual_labels.py merges into results/break_labels.csv.

The automatic labels (controlled-object and all-object breaks) are embedded only so the labeller can compare them
*after* labelling a rollout. They are hidden until then, which keeps the labelling blind.

Usage:
  .venv/bin/python scripts/07_labeling_kit.py                       # all games in data/rollouts
  python scripts/07_labeling_kit.py --rollouts data/rollouts_synth --out /tmp/kit   # e.g. for tests
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GAMES_ORDER = ["Breakout", "Pong", "Boxing", "Freeway"]
TILE_COLS = 20          # steps per sprite row
GAP = 4                 # px between the real and the generated frame in a tile
H = W = 64


def tile_geometry(T: int) -> dict:
    tw = 2 * W + GAP
    rows = int(np.ceil(T / TILE_COLS))
    return {"tile_w": tw, "tile_h": H, "cols": TILE_COLS, "rows": rows, "gap": GAP,
            "sheet_w": TILE_COLS * tw, "sheet_h": rows * H}


def make_sheet(real: np.ndarray, gen: np.ndarray) -> Image.Image:
    """real, gen uint8 [T,64,64,3] -> sprite sheet; tile t at (col = t % 20, row = t // 20) holds [real | gap | gen]."""
    T = real.shape[0]
    g = tile_geometry(T)
    sheet = np.full((g["sheet_h"], g["sheet_w"], 3), 255, np.uint8)
    for t in range(T):
        r, c = divmod(t, TILE_COLS)
        y, x = r * H, c * g["tile_w"]
        sheet[y:y + H, x:x + W] = real[t]
        sheet[y:y + H, x + W + GAP:x + 2 * W + GAP] = gen[t]
    return Image.fromarray(sheet)


def auto_labels(results: Path) -> dict:
    p = results / "break_labels.csv"
    if not p.exists():
        return {}
    lab = pd.read_csv(p)
    out = {}
    for _, r in lab.iterrows():
        out[(r.game, int(r.seq))] = {k: (None if pd.isna(r.get(k)) else int(r.get(k)))
                                     for k in ("ctrl_break", "object_break") if k in lab.columns}
    return out


def build(rollouts: Path, out: Path, results: Path, games=None) -> list[dict]:
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    autos = auto_labels(results)
    found = [d.name for d in sorted(rollouts.iterdir()) if d.is_dir()] if rollouts.exists() else []
    games = games or [g for g in GAMES_ORDER if g in found] + [g for g in found if g not in GAMES_ORDER]
    index = []
    for game in games:
        for p in sorted((rollouts / game).glob("seq_*.npz")):
            z = np.load(p)
            real, gen = z["real"], z["gen"]
            seq = int(p.stem.split("_")[1])
            fname = f"{game}_seq{seq:02d}.webp"
            make_sheet(real, gen).save(frames_dir / fname, lossless=True, quality=100, method=4)
            ctx = int(z["ctx"]) if "ctx" in z else 4
            index.append({"game": game, "seq": seq, "T": int(real.shape[0]), "ctx": ctx, "file": f"frames/{fname}",
                          **tile_geometry(int(real.shape[0])), "auto": autos.get((game, seq), {})})
            print(f"{game} seq {seq:02d} -> {fname}", flush=True)
    (out / "index.html").write_text(HTML.replace("/*__INDEX__*/[]", json.dumps(index)), encoding="utf-8")
    return index


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Spectral Forensics: hand-labelling rollout breaks</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#fafafa; --fg:#1d1d1f; --mut:#6e6e73; --line:#d2d2d7; --acc:#0072B2; --brk:#D55E00; --ok:#009E73; --uns:#E69F00; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--fg); background:var(--bg); }
  header { padding:10px 16px; border-bottom:1px solid var(--line); background:#fff; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0; }
  .prog { color:var(--mut); }
  button { font:inherit; padding:5px 10px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; }
  button:hover { border-color:var(--acc); }
  button.brk { border-color:var(--brk); color:var(--brk); } button.ok { border-color:var(--ok); color:var(--ok); }
  button.uns { border-color:var(--uns); color:#a06f00; }
  main { display:grid; grid-template-columns:230px 1fr; min-height:calc(100vh - 52px); }
  #list { border-right:1px solid var(--line); overflow-y:auto; max-height:calc(100vh - 52px); background:#fff; }
  #list .g { padding:6px 10px; font-weight:600; background:#f2f2f2; border-bottom:1px solid var(--line); position:sticky; top:0; }
  #list .it { padding:5px 10px; cursor:pointer; display:flex; justify-content:space-between; border-bottom:1px solid #f0f0f0; }
  #list .it.cur { background:#e8f1fb; }
  .badge { font-size:12px; padding:0 6px; border-radius:8px; color:#fff; }
  .b-break { background:var(--brk); } .b-no_break { background:var(--ok); } .b-unsure { background:var(--uns); } .b-none { background:#bbb; }
  #work { padding:14px 18px; }
  .panels { display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap; }
  .panel { text-align:center; } .panel div { color:var(--mut); margin-bottom:4px; }
  canvas { image-rendering:pixelated; border:1px solid var(--line); background:#000; }
  .row { display:flex; gap:10px; align-items:center; margin-top:10px; flex-wrap:wrap; }
  #slider { flex:1; min-width:300px; }
  #tline { width:100%; height:18px; display:block; margin-top:4px; background:transparent; border:none; }
  .tbig { font-size:20px; font-variant-numeric:tabular-nums; min-width:110px; }
  details { background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin-bottom:12px; }
  details p, details li { margin:4px 0; }
  kbd { border:1px solid var(--line); border-bottom-width:2px; border-radius:4px; padding:0 4px; font-size:12px; background:#fff; }
  #status { margin-top:10px; padding:8px 10px; border-radius:6px; background:#fff; border:1px solid var(--line); }
  #auto { color:var(--mut); }
  input[type=text] { font:inherit; padding:5px 8px; border:1px solid var(--line); border-radius:6px; width:360px; }
</style></head>
<body>
<header>
  <h1>Hand-labelling: when does the generated rollout visibly break?</h1>
  <span class="prog" id="prog"></span>
  <button id="exp" title="Download labeling/manual_labels.csv">Export CSV</button>
  <label><button id="impb">Import CSV</button><input type="file" id="imp" accept=".csv" style="display:none"></label>
</header>
<main>
  <nav id="list"></nav>
  <section id="work">
    <details open><summary><b>Instructions</b> (click to collapse)</summary>
      <p>Each rollout shows the <b>real emulator</b> (left) and the <b>DIAMOND world model</b> (right). Both get the same actions.
         The first frames (t &lt; ctx) are shared context and identical by construction.</p>
      <ul>
        <li>Scrub with the slider or the keys. Find the <b>first step t at which the generated game is clearly no longer the
            real game</b>: an object (ball, paddle, boxer, chicken) is lost, in a clearly wrong place, frozen, or duplicated,
            or the scene has degraded (smeared, faded, disappeared). Small shifts of a pixel or two that later recover do not count.</li>
        <li>Press <b>Break at this t</b> (<kbd>B</kbd>) at that step. If the rollout never visibly breaks, press <b>No visible break</b> (<kbd>N</kbd>).
            If you cannot decide, press <b>Unsure</b> (<kbd>U</kbd>). You can relabel at any time.</li>
        <li>Keys: <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> &plusmn;1 step, <kbd>Shift</kbd>+arrows &plusmn;10, <kbd>Space</kbd> play/pause,
            <kbd>[</kbd>/<kbd>]</kbd> previous/next rollout. Labels are saved in this browser automatically.</li>
        <li>When done (or to continue on another computer), click <b>Export CSV</b> and save it as <code>labeling/manual_labels.csv</code>.</li>
        <li>The automatic labels stay hidden until you have labelled a rollout, so your judgement is not anchored by them.</li>
      </ul>
    </details>
    <div><b id="title"></b></div>
    <div class="panels">
      <div class="panel"><div>real (emulator)</div><canvas id="cr" width="320" height="320"></canvas></div>
      <div class="panel"><div>generated (DIAMOND)</div><canvas id="cg" width="320" height="320"></canvas></div>
    </div>
    <div class="row">
      <span class="tbig" id="tlab">t = 0</span>
      <button id="prev10">&laquo; 10</button><button id="prev">&lsaquo; 1</button>
      <button id="play">&#9654; play</button>
      <button id="next">1 &rsaquo;</button><button id="next10">10 &raquo;</button>
      <label>speed <select id="speed"><option value="4">4 fps</option><option value="8" selected>8 fps</option><option value="15">15 fps</option><option value="30">30 fps</option></select></label>
    </div>
    <div class="row"><input type="range" id="slider" min="0" max="499" value="0"></div>
    <canvas id="tline" height="18"></canvas>
    <div class="row">
      <button class="brk" id="bb">Break at this t (B)</button>
      <button class="ok" id="bn">No visible break (N)</button>
      <button class="uns" id="bu">Unsure (U)</button>
      <button id="bc">Clear label</button>
      <input type="text" id="note" placeholder="optional note (what broke?)">
    </div>
    <div id="status"></div>
    <div id="auto"></div>
  </section>
</main>
<script>
const INDEX = /*__INDEX__*/[];
const KEY = "sf_manual_labels_v1";
let labels = JSON.parse(localStorage.getItem(KEY) || "{}");
let cur = 0, t = 0, timer = null;
const img = new Image();
const $ = id => document.getElementById(id);
const key = r => r.game + "/" + r.seq;
function save() { localStorage.setItem(KEY, JSON.stringify(labels)); }

function renderList() {
  const nav = $("list"); nav.innerHTML = ""; let g = null;
  INDEX.forEach((r, i) => {
    if (r.game !== g) { g = r.game; const h = document.createElement("div"); h.className = "g"; h.textContent = g; nav.appendChild(h); }
    const L = labels[key(r)], st = L ? L.status : "none";
    const d = document.createElement("div"); d.className = "it" + (i === cur ? " cur" : "");
    const txt = st === "break" ? "t=" + L.t : st === "no_break" ? "none" : st === "unsure" ? "?" : "";
    d.innerHTML = "<span>seq " + String(r.seq).padStart(2, "0") + "</span><span class='badge b-" + st + "'>" + txt + "</span>";
    d.onclick = () => select(i); nav.appendChild(d);
  });
  const n = INDEX.filter(r => labels[key(r)]).length;
  $("prog").textContent = n + " / " + INDEX.length + " rollouts labelled";
}
function select(i) {
  stop(); cur = Math.max(0, Math.min(INDEX.length - 1, i)); const r = INDEX[cur];
  t = labels[key(r)] && labels[key(r)].status === "break" ? labels[key(r)].t : r.ctx;
  $("slider").max = r.T - 1; $("title").textContent = r.game + ", rollout " + r.seq + " (" + r.T + " steps)";
  $("note").value = (labels[key(r)] || {}).note || "";
  img.onload = draw; img.src = r.file; renderList(); updateStatus();
  const it = document.querySelectorAll("#list .it")[cur]; if (it) it.scrollIntoView({block: "nearest"});
}
function draw() {
  const r = INDEX[cur]; if (!img.complete) return;
  const col = t % r.cols, row = Math.floor(t / r.cols), x = col * r.tile_w, y = row * r.tile_h;
  for (const [cv, dx] of [[$("cr"), 0], [$("cg"), 64 + r.gap]]) {
    const c = cv.getContext("2d"); c.imageSmoothingEnabled = false; c.drawImage(img, x + dx, y, 64, 64, 0, 0, cv.width, cv.height);
  }
  $("tlab").textContent = "t = " + t; $("slider").value = t; drawTimeline();
}
function drawTimeline() {
  const r = INDEX[cur], cv = $("tline"); cv.width = cv.clientWidth; const c = cv.getContext("2d"), W = cv.width;
  c.clearRect(0, 0, W, 18); c.fillStyle = "#e5e5ea"; c.fillRect(0, 6, W, 6);
  c.fillStyle = "#c7c7cc"; c.fillRect(0, 6, W * r.ctx / r.T, 6);
  const L = labels[key(r)];
  if (L && L.status === "break") { c.fillStyle = "#D55E00"; c.fillRect(W * L.t / r.T - 1, 0, 3, 18); }
  c.fillStyle = "#0072B2"; c.fillRect(W * t / r.T - 1, 2, 2, 14);
}
function setT(v) { const r = INDEX[cur]; t = Math.max(0, Math.min(r.T - 1, v)); draw(); }
function play() { if (timer) return stop(); $("play").innerHTML = "&#10073;&#10073; pause";
  timer = setInterval(() => { if (t >= INDEX[cur].T - 1) return stop(); setT(t + 1); }, 1000 / +$("speed").value); }
function stop() { clearInterval(timer); timer = null; $("play").innerHTML = "&#9654; play"; }
function label(status) {
  const r = INDEX[cur];
  if (status === null) delete labels[key(r)];
  else labels[key(r)] = {status, t: status === "break" ? t : null, note: $("note").value.trim(), at: new Date().toISOString()};
  save(); renderList(); updateStatus(); drawTimeline();
}
function updateStatus() {
  const r = INDEX[cur], L = labels[key(r)];
  $("status").innerHTML = !L ? "Not labelled yet." :
    L.status === "break" ? "Your label: <b>break at t = " + L.t + "</b>" + (L.note ? " (" + L.note + ")" : "") :
    L.status === "no_break" ? "Your label: <b>no visible break</b>" : "Your label: <b>unsure</b>";
  const a = r.auto || {};
  $("auto").innerHTML = L && Object.keys(a).length ?
    "Automatic labels, shown for comparison now that you have labelled: controlled-object break " + (a.ctrl_break ?? "none") +
    ", all-object break " + (a.object_break ?? "none") + "." : "";
}
function toCSV() {
  const rows = [["game", "seq", "manual_break", "status", "note", "labelled_at"]];
  INDEX.forEach(r => { const L = labels[key(r)]; if (!L) return;
    rows.push([r.game, r.seq, L.status === "break" ? L.t : "", L.status, '"' + (L.note || "").replace(/"/g, '""') + '"', L.at]); });
  return rows.map(x => x.join(",")).join("\n") + "\n";
}
$("exp").onclick = () => { const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([toCSV()], {type: "text/csv"})); a.download = "manual_labels.csv"; a.click(); };
$("impb").onclick = () => $("imp").click();
$("imp").onchange = e => { const f = e.target.files[0]; if (!f) return; f.text().then(txt => {
  const lines = txt.trim().split(/\r?\n/).slice(1); let n = 0;
  for (const ln of lines) { const m = ln.match(/^([^,]*),([^,]*),([^,]*),([^,]*),("(?:[^"]|"")*"|[^,]*),?(.*)$/); if (!m) continue;
    const note = m[5].startsWith('"') ? m[5].slice(1, -1).replace(/""/g, '"') : m[5];
    labels[m[1] + "/" + (+m[2])] = {status: m[4], t: m[3] === "" ? null : +m[3], note, at: m[6] || new Date().toISOString()}; n++; }
  save(); select(cur); alert("Imported " + n + " labels."); }); };
$("slider").oninput = e => setT(+e.target.value);
$("prev").onclick = () => setT(t - 1); $("next").onclick = () => setT(t + 1);
$("prev10").onclick = () => setT(t - 10); $("next10").onclick = () => setT(t + 10);
$("play").onclick = play; $("speed").onchange = () => { if (timer) { stop(); play(); } };
$("bb").onclick = () => label("break"); $("bn").onclick = () => label("no_break"); $("bu").onclick = () => label("unsure");
$("bc").onclick = () => label(null);
$("note").onchange = () => { const L = labels[key(INDEX[cur])]; if (L) { L.note = $("note").value.trim(); save(); updateStatus(); } };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" && e.target.type === "text") return;
  const s = e.shiftKey ? 10 : 1;
  if (e.key === "ArrowLeft") { setT(t - s); e.preventDefault(); }
  else if (e.key === "ArrowRight") { setT(t + s); e.preventDefault(); }
  else if (e.key === " ") { play(); e.preventDefault(); }
  else if (e.key === "b" || e.key === "B") label("break");
  else if (e.key === "n" || e.key === "N") label("no_break");
  else if (e.key === "u" || e.key === "U") label("unsure");
  else if (e.key === "]") select(cur + 1); else if (e.key === "[") select(cur - 1);
});
window.addEventListener("resize", drawTimeline);
if (INDEX.length) select(0); else $("title").textContent = "No rollouts found.";
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, default=ROOT / "data" / "rollouts")
    ap.add_argument("--out", type=Path, default=ROOT / "labeling")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--games", nargs="+", default=None)
    a = ap.parse_args()
    idx = build(a.rollouts, a.out, a.results, a.games)
    size = sum(p.stat().st_size for p in (a.out / "frames").glob("*.webp")) / 1e6
    print(f"wrote {a.out / 'index.html'} with {len(idx)} rollouts; frames {size:.1f} MB")


if __name__ == "__main__":
    main()
