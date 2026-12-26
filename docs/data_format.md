# Conventions and file formats

## Conventions

* **Frames** are 64×64 RGB `uint8` (DIAMOND's Atari resolution). Spectral work uses luminance
  `Y = 0.299 R + 0.587 G + 0.114 B`, scaled to `[0, 1]`.
* **Time** `t` is the agent step: 4 emulator frames, or 1/15 s of play.
* **Actions:** `actions[t]` is taken after observing frame `t` and produces frame `t+1`.
* **Context:** frames `0..3` are real and given to the world model, so `gen[:4] == real[:4]`. Each frame `t ≥ 4` is
  predicted from the four frames before it, which are generated ones once the context has passed.
* **Spatial frequency:** radial bin `r = round(sqrt(kx² + ky²))`, in cycles per 64 px. Nyquist is `r = 32`. Corner bins
  beyond it are dropped, and DC (`r = 0`) is excluded from every metric.
* **Bands** (half-open): `low = [1, 6)`, `mid = [6, 16)`, `high = [16, 33)`.
* **Environment:** `{Game}NoFrameskip-v4` for Breakout, Pong, Boxing and Freeway, with sticky actions off. Sequence `i` starts
  from seed `1000 + i`; if the episode ends before step 500, the next unused seed replaces it
  (`results/rollout_manifest.csv` lists the seeds used).

## Rollouts: `data/rollouts/{game}/seq_{XX}.npz` (not committed)

| key | type | meaning |
|---|---|---|
| `real` | uint8 `[T, 64, 64, 3]` | emulator frames |
| `gen` | uint8 `[T, 64, 64, 3]` | open-loop DIAMOND rollout under the same actions |
| `actions` | int64 `[T]` | see above |
| `game`, `seed`, `ctx` | scalars | game name, environment seed, context length (4) |

## Results: `results/`

**Per-step metrics**

* `metrics_{game}.csv`: one row per `(seq, t)`.
  * `mse`, `ssim`: pixel error and structural similarity between the generated and the real frame.
  * `drift`: spectral drift, the mean over `r = 1..32` of `|log P_gen(r) − log P_real(r)|`.
  * `share_{low,mid,high}_{gen,real}`: each band's share of the radial spectrum.
  * `corr_{low,mid,high}`: band-limited correlation between the two frames.
  * `flicker_{gen,real}`: share of temporal energy above a quarter of the sampling rate, in a causal 32-step window (empty for `t < 31`).
* `chance_metrics_{game}.csv`: the same metrics between real frames of two *different* episodes (`seq_a`, `seq_b`).
  These set the chance level that normalises each error.
* `mean_spectra_{game}.npz`: mean 2D log spectra (`real_log2d`, `gen_log2d`) and mean radial spectra per step (`P_real_t`, `P_gen_t`).
* `object_tracks_{game}.csv`: tracked object positions in both videos, and their distance in pixels.

**Break labels:** `break_labels.csv`, one row per rollout. An empty cell means that the rollout never broke.

| column | rule |
|---|---|
| `ctrl_break` | **Primary.** First step where the object that the actions control is lost (error over 4 px, or missing) for 10 steps |
| `object_break` | The same rule over all key objects. Most of these breaks are unpredictable serves |
| `manual_break`, `manual_status` | Hand labels, merged from `labeling/manual_labels.csv` |
| `auto_break_chance` | SSIM stays below its chance level for 10 steps |
| `auto_break` | SSIM stays below 0.5 for 10 steps. It never fires on this data, because static backgrounds keep SSIM high |

The `_d3`, `_d6` and `_d8` variants repeat the object rules with other distance thresholds.

**Analysis outputs**

* `summary_core.json`: every RQ1 and RQ2 number quoted in the report.
* `lead_times*.csv`, `auroc*.csv`: early-warning statistics. A metric *warns* (RQ2) or *departs* (RQ1) at the first `t ≥ 4` where
  its error stays above half the chance level for 5 steps.
* `correction_*`: RQ3, with and without the spectral correction.
* `aliasing.json`: the wagon-wheel extension.
* `validation_toolkit.json`, `pairing_check.json`, `object_tracking_validation.json`: checks of the toolkit, the frame
  alignment and the tracker.
* `rollout_events.csv`: rewards and life losses in the real episodes.

## Video clips (stretch goal)

Clips live outside git, under the `--root` folder of scripts 10–14. Each is a uint8 array `[T, H, W, 3]` in a `.npy` file, with a
`.json` file of settings next to it (seed, model revision, frame rate, precision, seconds, peak memory). `{scene}` comes from `scenes.csv`.

| Path | Contents |
|---|---|
| `clips/{scene}_{A,B}.npy` | The two real takes, 480×848, 24 fps |
| `gen/cosmos_continue/{scene}_s{seed}.npy` | Cosmos, given the first 5 frames of take A. Frame `t` pairs with real frame `t` |
| `gen/cosmos_chain/…` | The same, continued for 4 chunks |
| `gen/cosmos_text/…`, `gen/mochi_text/…` | From text only. Mochi runs at 30 fps |
| `codec/{cosmos,mochi}/{scene}_A.npy` | Take A through the model's VAE and back |
| `latents/mochi_text/` | Mochi's text embeddings and undecoded latents |
| `metrics/pairs.csv` | Every per-frame comparison: `mse`, `ssim`, `drift`, `corr_{low,mid,high,fine}` at both scales |

**`results/video/`** holds what script 14 derives from them. `full` is the central 448×448 crop and `small` its 64×64 block average.

* `departures.csv`: first frame where a band's error stays above half the chance level for 5 frames, per scene, pair, scale and
  band. An empty `step` means never. `comparison` is a generated set or a control (`seed:…`, `speed`, `codec`), cut to the length of `set`.
* `slopes.csv`: slope of log2 band power per second over the first `window_s` seconds, and temporal statistics, per clip.
* `curves.csv`: band power over time relative to the codec control, median and quartiles over scenes.
* `spectra.npz`: mean 2D log spectra per set, to look for seams.
* `summary.json`: tests and verdicts.
