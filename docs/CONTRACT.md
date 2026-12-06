# Interface contract: the single source of truth

Every parallel session builds against this file. **Don't change it on your own branch.** If you need a
change, give the exact diff in your final message (and in `docs/CONTRACT_CHANGES_<session>.md`
on your branch). The integrator merges contract changes on `claude/festive-sagan-dzeb04`.

Deadline for the whole project: **EOD Monday, December 7, 2026** (report compiled and pushed).
The integration branch is `claude/festive-sagan-dzeb04`.

---

## 1. Conventions

* Frames are 64×64 RGB `uint8` (DIAMOND's Atari resolution). For spectral work, frames are converted to
  luminance `Y = 0.299 R + 0.587 G + 0.114 B` and scaled to `[0, 1]` float64.
* Time index `t` is the **agent step**, where one step is 4 emulator frames (frame_skip = 4). `f_s` = 1 step⁻¹.
* `actions[t]` is the action taken **after observing frame t**. It produces frame `t+1`.
* Context: `CTX = 4`. Frames `0..3` are real frames given to the world model, so `gen[:4] == real[:4]`.
  Generated frame `t ≥ 4` is predicted from frames `t-4..t-1` (previously generated ones after
  the context) and actions `actions[t-4..t-1]`.
* Spatial frequency: radial bin `r = round(sqrt(kx² + ky²))` in DFT index units (cycles per 64 px).
  Nyquist is `r = 32`. Corner bins with `r > 32` are dropped. A radial profile is an array of length 33 whose
  **index is r**. Index 0 is DC, which is kept in the array but excluded from every metric.
* Bands (half-open in r): `low = [1, 6)`, `mid = [6, 16)`, `high = [16, 33)` (this includes r = 32).
* `EPS = 1e-10` inside every log.
* Games: `Breakout`, `Pong`, `Boxing` (gym ids `{Game}NoFrameskip-v4`). Sticky actions off
  (`repeat_action_probability=0`).
* Seeds: sequence `i` of a game uses seed `1000 + i`.
* Python package: `spectral_forensics` (in this repo; `pip install -e .`). The analysis code must run on
  Python ≥ 3.10 with numpy, scipy, pandas, matplotlib and scikit-image. Only `diamond_io.py`,
  `aliasing/` and `correction.py` may import torch, and they import it lazily inside their functions.

## 2. Data files

### 2.1 Rollouts (large, **gitignored**): `data/rollouts/{game}/seq_{XX}.npz` (XX = 00..19)
| key | dtype / shape | meaning |
|---|---|---|
| `real` | uint8 `[T, 64, 64, 3]` | real emulator frames |
| `gen` | uint8 `[T, 64, 64, 3]` | DIAMOND open-loop rollout under the same actions, `gen[:4] == real[:4]` |
| `actions` | int64 `[T]` | as in §1 |
| `game` | str (0-d array) | e.g. `"Breakout"` |
| `seed` | int (0-d array) | env seed |
| `ctx` | int (0-d array) | 4 |

T = 500 by default. If a real episode ends early, the sequence is resampled with the next unused seed, and
the replacement is logged. Sequences are never padded.

### 2.2 Committed results (small): `results/`
* `results/metrics_{game}.csv`: one row per `(seq, t)` for `t = 0..T-1`, with these columns, in order:
  `game, seq, t, mse, ssim, drift, share_low_gen, share_mid_gen, share_high_gen, share_low_real,
  share_mid_real, share_high_real, corr_low, corr_mid, corr_high, flicker_gen, flicker_real`
  * `mse`: mean over pixels and channels of `(gen/255 - real/255)²`
  * `ssim`: `skimage.metrics.structural_similarity` on luminance, `data_range=1.0`, default window
  * `drift`: `spectral_drift(P_gen, P_real)`
  * `share_*`: `band_energy` of each frame
  * `corr_*`: `band_limited_corr(gen_luma, real_luma, band)`
  * `flicker_*`: `temporal_flicker(video_luma)[t]`, which is NaN for `t < 31`
* `results/break_labels.csv`: `game, seq, auto_break, manual_break`, where `manual_break` is empty unless
  labelled by hand. Effective label = manual if present, else auto. A missing break (never breaks) is empty.
* `results/mean_spectra_{game}.npz`:
  * `real_log2d`, `gen_log2d`: float64 `[64, 64]`, from `mean_log_spectrum_2d` over all frames `t ≥ 4` of all sequences;
  * `P_real_t`, `P_gen_t`: float64 `[T, 33]`, the radial profiles averaged over sequences at each t.
* `results/aliasing.json`: owned by S3 (schema in its prompt).
* `results/correction_{game}.csv`: owned by S4. Columns `game, seq, condition, auto_break` (condition ∈ {`none`, `spectral`}),
  plus `results/correction_metrics_{game}.csv` in the same format as `metrics_{game}.csv` with an extra
  `condition` column.

### 2.3 Figures (`figures/`, PDF, plus a PNG twin for previews)
| file | owner |
|---|---|
| `fig0_validation.pdf` | S1 |
| `fig1_drift_vs_horizon.pdf`, `fig2_band_corr_map.pdf`, `fig3_lead_times.pdf`, `figS1_temporal_spectrum.pdf`, `figS2_upsampling_peaks.pdf` | integrator |
| `fig4_aliasing_fold.pdf` | S3 |
| `fig5_correction.pdf` | S4 |
| `figS0_alignment.png` (+ `figures/contact_sheets/*.png`) | S2 |

### 2.4 Report sections (`report/sections/*.tex`, `\input` by `report/report.tex`)
`intro, background, rq1, rq2, limitations` belong to the integrator. `toolkit` belongs to S1, `data` to S2, `extension` to S3 and `rq3` to S4.
Each section is plain LaTeX that starts with `\section{...}` or `\subsection{...}`. It includes its own figures with
`\includegraphics[width=\linewidth]{../figures/<file>.pdf}` and uses citation keys from `report/refs.bib`
(you may add entries at the end of `refs.bib`, prefixed with a comment naming your session). Each section quotes **real numbers from
your results files**, never placeholders.

## 3. Python API (signatures are binding)

### 3.1 `spectral_forensics/spectra.py` (S1)
```python
BANDS: dict[str, tuple[int, int]] = {"low": (1, 6), "mid": (6, 16), "high": (16, 33)}
RMAX: int = 32
EPS: float = 1e-10

def to_luma(frames: np.ndarray) -> np.ndarray
    """[..., H, W, 3] uint8 (0..255) or float (0..1) → float64 [..., H, W] in [0, 1]."""
def hann2d(h: int, w: int) -> np.ndarray
    """Separable periodic Hann window (scipy.signal.windows.hann(N, sym=False)), float64 [h, w]."""
def power_spectrum_2d(img: np.ndarray, window: bool = True) -> np.ndarray
    """img float [..., H, W]. Subtract each image's mean, multiply by hann2d (if window),
    |fft2|² / sum(w²) (w = ones if window=False), fftshift. Returns [..., H, W]."""
def radial_bin_index(h: int, w: int) -> np.ndarray
    """int [h, w] radial bin r = round(hypot(ky, kx)) for the fftshifted layout."""
def radial_profile(ps2d: np.ndarray, rmax: int = RMAX) -> np.ndarray
    """Mean of ps2d over each radial bin; returns [..., rmax+1] indexed by r."""
def radial_power(frames: np.ndarray, window: bool = True) -> np.ndarray
    """Convenience: to_luma → power_spectrum_2d → radial_profile. frames [..., H, W, 3] → [..., 33]."""
def band_energy(P: np.ndarray) -> dict[str, np.ndarray]
    """Share of sum_{r=1..32} P(r) per band; shares sum to 1. Each value has shape P.shape[:-1]."""
def spectral_drift(P_gen: np.ndarray, P_real: np.ndarray) -> np.ndarray
    """mean over r=1..32 of |log(P_gen+EPS) - log(P_real+EPS)|. Shape P.shape[:-1]."""
def band_limited_corr(a: np.ndarray, b: np.ndarray, band: str) -> np.ndarray
    """a, b float luma [..., H, W]. Ideal annular mask (r in BANDS[band]) on the unwindowed fft2 of each,
    ifft2 (real part), Pearson r over pixels. Returns [...]; NaN if either band-passed image is ~constant."""
def temporal_flicker(video_luma: np.ndarray, win: int = 32) -> np.ndarray
    """video_luma [T, H, W]. For each t ≥ win-1: take the causal window [t-win+1, t], remove the per-pixel temporal
    mean, apply a periodic Hann window in time, rfft along time; return
    sum(|X|² for f > 0.25 cycles/step) / sum(|X|² for f > 0) over all pixels. NaN for t < win-1. Shape [T]."""
def mean_log_spectrum_2d(frames: np.ndarray) -> np.ndarray
    """frames [N, H, W, 3] → mean over N of log(power_spectrum_2d(to_luma(frames)) + EPS), [H, W]."""
def find_periodic_peaks(diff_log2d: np.ndarray, z: float = 4.0) -> list[tuple[int, int, float]]
    """Local maxima of a (gen − real) log-spectrum difference map that are more than z robust std (MAD) above
    the median of their radial ring. Returns (ky, kx, height) in centred (fftshifted) coordinates,
    where (0, 0) is DC."""
```

### 3.2 `spectral_forensics/synth.py` (S1)
```python
def sinusoid(n: int, kx: int, ky: int, phase: float = 0.0) -> np.ndarray       # [n, n] float in [0, 1]
def power_law_noise(n: int, alpha: float, rng: np.random.Generator) -> np.ndarray  # P(r) ∝ r^-alpha
def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray
def circular_shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray
```

### 3.3 `spectral_forensics/metrics.py` (S1)
```python
METRIC_COLUMNS: list[str]   # the exact column list of §2.2 metrics_{game}.csv
def paired_metrics(real: np.ndarray, gen: np.ndarray, game: str, seq: int) -> pd.DataFrame
    """real, gen uint8 [T, 64, 64, 3] → DataFrame with METRIC_COLUMNS, T rows."""
def mean_spectra(rollouts: list[tuple[np.ndarray, np.ndarray]], ctx: int = 4) -> dict[str, np.ndarray]
    """list of (real, gen) → dict with keys real_log2d, gen_log2d, P_real_t, P_gen_t (§2.2)."""
```

### 3.4 `spectral_forensics/early_warning.py` (S1)
```python
BASELINE_STEPS: tuple[int, int] = (5, 25)   # inclusive t range used for baseline stats
K_DEFAULT: float = 3.0
PERSIST: int = 5
# +1: metric grows when the rollout degrades; -1: metric shrinks when it degrades
METRIC_DIRECTION: dict[str, int] = {"mse": +1, "drift": +1, "ssim": -1,
    "corr_low": -1, "corr_mid": -1, "corr_high": -1,
    "share_high_gen": -1, "flicker_gen": +1}
def auto_break(ssim: np.ndarray, thresh: float = 0.5, persist: int = 10, start: int = 4) -> float
    """First t ≥ start such that ssim[t:t+persist] < thresh for all of them; NaN if none."""
def baseline_stats(df: pd.DataFrame, metric: str, steps: tuple[int, int] = BASELINE_STEPS) -> tuple[float, float]
    """Pooled mean and std of df[metric] over rows with steps[0] ≤ t ≤ steps[1] (df = one game, all seqs).
    The std is floored at 1e-12."""
def crossing_step(x: np.ndarray, mu: float, sigma: float, direction: int, k: float = K_DEFAULT,
                  persist: int = PERSIST, start: int = 4) -> float
    """First t ≥ start where direction*(x[t]-mu) > k*sigma for persist consecutive steps (NaN-safe); NaN if none."""
def lead_times(metrics: pd.DataFrame, labels: pd.DataFrame, metric_names: list[str] | None = None,
               k: float = K_DEFAULT) -> pd.DataFrame
    """Columns game, seq, metric, k, break_step, cross_step, lead (= break_step - cross_step; positive = earlier
    warning). Effective break = manual_break if present, else auto_break. Baselines come per game."""
```

### 3.5 `spectral_forensics/correction.py` (S4)
```python
def radial_gain(P_ref: np.ndarray, P_gen: np.ndarray, gmin: float = 0.5, gmax: float = 2.0) -> np.ndarray
    """sqrt((P_ref+EPS)/(P_gen+EPS)) clipped to [gmin, gmax]; gain[0] = 1 (DC untouched). [33]."""
def apply_radial_gain(frames: np.ndarray, gain: np.ndarray) -> np.ndarray
    """frames float [..., H, W, 3] in [0, 1]. Zero-phase filter: multiply each channel's unwindowed fft2 by
    gain[r(k)] (r > 32 uses gain[32]), ifft2, real part, clip to [0, 1]."""
def make_spectral_hook(P_ref: np.ndarray, gmin: float = 0.5, gmax: float = 2.0):
    """Returns hook(frames float32 [B, 64, 64, 3] in [0,1]) -> same, which computes each frame's own radial_power,
    radial_gain against P_ref, and applies it. Compatible with diamond_io.rollout_world_model(post_step_hook=...)."""
```

### 3.6 `spectral_forensics/diamond_io.py` (S2)
```python
GAMES = ["Breakout", "Pong", "Boxing"]
def load_diamond(game: str, device: str = "cpu"):
    """Download (HF eloialonso/diamond, atari_100k) and return (agent, sampler) on device."""
def collect_real(game: str, n_seq: int, T: int = 500, seed0: int = 1000, epsilon: float = 0.05,
                 device: str = "cpu") -> tuple[np.ndarray, np.ndarray, list[int]]
    """Play the real env (sticky actions off) with DIAMOND's actor-critic (ε-greedy).
    Returns real uint8 [B, T, 64, 64, 3], actions int64 [B, T], seeds used."""
def rollout_world_model(game: str, real: np.ndarray, actions: np.ndarray, ctx: int = 4,
                        post_step_hook=None, seed: int = 0, device: str = "cpu") -> np.ndarray
    """Open-loop DIAMOND rollout. gen[:, :ctx] = real[:, :ctx]; for t ≥ ctx, predict from the previous ctx frames
    and actions[:, t-ctx:t]. post_step_hook(frames float32 [B,64,64,3] in [0,1]) -> same is applied to every
    generated frame before it is stored and fed back. Returns gen uint8 [B, T, 64, 64, 3]."""
```
Batched over B on CPU. Set torch threads to the number of cores.

### 3.7 Environment
`setup_env.sh` (S2) creates `.venv` (uv, Python 3.11), installs CPU torch from
`https://download.pytorch.org/whl/cpu` and DIAMOND's other dependencies, clones DIAMOND to `third_party/diamond`
(pinned commit) and `pip install -e .` this package. The network allows huggingface.co (and its CDNs),
download.pytorch.org, GitHub and PyPI.

---

## 4. Changelog (integrator amendments, Dec 6)

1. **Break labels (supersedes the §2.2 effective-label rule).** The SSIM < 0.5 rule labelled 0 of 60 DIAMOND rollouts as broken:
   static backgrounds keep SSIM ≥ 0.74. `results/break_labels.csv` now also has:
   * `auto_break_chance`: `auto_break(ssim, thresh=chance_g)`, where chance_g is the median real-vs-real SSIM per game
     (`results/break_thresholds.json`). Used for the **secondary** RQ2 analysis only.
   * `object_break` (d = 4 px), `object_break_d3/_d6/_d8`, `object_break_obj`, `near_life_loss`: the object-tracking
     label over all key objects (`spectral_forensics/tracking.py`, no pixel-similarity metric involved). **Secondary**:
     most of these breaks are unpredictable serves or opponent moves at t <= 25.
   * `ctrl_break` (d = 4 px), `ctrl_break_d3/_d6/_d8` (`scripts/03c_controlled_breaks.py`): the same rule applied only to
     the object the actions drive (Breakout paddle, Pong agent_paddle, Boxing white_boxer). This is the **primary** label.
   * Effective label = `manual_break` if present, else `ctrl_break`. The secondary analyses use `object_break` and
     `auto_break_chance`.
2. **Warning calibration (supersedes `BASELINE_STEPS` as the primary rule).** Failures start inside the 5–25 baseline window
   (Boxing degrades from t ≈ 6, and Pong has a static pre-serve phase followed by a jump at t = 10). The primary RQ2
   calibration is therefore the chance level: u_m(t) = err_m(t) / c_m(t), where c_m(t) is the median error between real
   frames of two different episodes (`results/chance_metrics_{game}.csv`). A metric warns at the first t ≥ 4 with u > 0.5 for
   5 steps. The baseline-kσ rule (`early_warning.lead_times`) is kept as a secondary analysis.
3. **S1 behaviour notes (accepted):** the flicker baseline uses t = 31–51 because flicker is undefined before t = 31;
   `find_periodic_peaks(..., min_ring=64)` pools neighbouring rings; the extra helpers listed in `CONTRACT_CHANGES_S1.md` are accepted.
4. **S2 extra files (accepted):** `results/rollout_manifest.csv`, `pairing_check.json`, `rollout_events.csv`,
   `break_thresholds.json`, `chance_metrics_{game}.csv`, `object_tracks_{game}.csv`, `scripts/00_pairing_check.py`,
   `02b_chance_metrics.py` and `03b_object_breaks.py`.
5. **S4 extra files (accepted):** `fig5_correction_pong.*`, `fig5_correction_synthetic.*`, `results/correction_*`.
6. **Integrator scripts:** `scripts/03c_controlled_breaks.py` (ctrl labels) and `scripts/04_figures_core.py` (fig1–3,
   figS1–S2, `results/summary_core.json`, `lead_times_all.csv`, `auroc.csv`).
