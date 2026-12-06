# S3: Temporal-aliasing extension (branch `claude/sf-aliasing`)

Fully independent of the other sessions. Pure numpy and CPU torch on the system Python
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`, plus numpy, scipy and matplotlib).

## You own
`spectral_forensics/aliasing/` (e.g. `wheel.py`, `cnn.py`, `rate_estimate.py`), `scripts/05_aliasing_extension.py`,
`tests/test_aliasing.py`, `results/aliasing.json`, `figures/fig4_aliasing_fold.*` (plus any `figures/fig4*` supplementary
figures), `report/sections/extension.tex`.

## Proposal text
"Motion faster than half a world model's frame rate aliases, and the model may learn the aliased motion as real (Atari
world models typically see every 4th frame). I will render a wheel with N spokes turning at f_r rev/s, sampled at f_s
frames/s; it aliases once N·f_r > f_s/2 (the wagon-wheel effect). A small CNN next-frame predictor (32 × 32,
laptop-trainable) is trained across N·f_r/f_s, with and without motion blur, a temporal box filter that acts as an imperfect
anti-aliasing filter. One plot shows predicted against true rotation rate, which should trace the aliasing fold, and how far
blur flattens it."

## Design (fixed, to save time; adjust only if something fails)
- **Normalised rate** ν = N·f_r/f_s, in spoke periods per frame. The wheel is N-fold symmetric, so the observed per-frame rotation
  modulo the spoke period is the folded rate ν_alias = ν − round(ν) ∈ [−0.5, 0.5) (a negative value means apparent backward rotation).
- **Renderer** `render_wheel(n_spokes, angle, size=32, aa=4)`: an anti-aliased (supersampled) disk with N spokes, grayscale in [0, 1].
  Optionally add a small asymmetric marker? **No.** Keep it exactly N-fold symmetric, so aliasing is real.
- **Video**: frame k at angle θ_k = θ_0 + 2π f_r k / f_s. **Blur condition**: each frame is the mean of M = 16 sub-renders
  over the exposure interval [t_k, t_k + τ] with τ = 1/f_s (100% shutter), i.e. a temporal box filter of width 1/f_s. Its
  frequency response is sinc(f·τ). Explain in the report why it is an imperfect anti-alias filter (sidelobes, zero only at
  multiples of f_s).
- **Training data**: random N ∈ {3, 4, 5, 6, 8}, ν ~ Uniform[0, 1.5], random θ_0. Input: 4 frames (matching DIAMOND's 4-frame
  context); target: the next frame. A separate model per condition (impulse vs blur), the same architecture and the same seed.
- **CNN**: small conv encoder–decoder on 32×32 (e.g. 4→32→64→64→32→1 channels, 3×3 convs, ReLU, sigmoid out), MSE loss,
  Adam, CPU training for a few minutes per model (e.g. 20–40k samples generated on the fly). Report the final train/val loss.
- **Rate estimation** `estimate_rotation(frame_a, frame_b, n_spokes)`: resample both frames onto a polar grid (annulus away
  from the hub and the rim), average over radius, circular cross-correlate along angle (FFT, upsampled for sub-bin precision),
  and convert the best lag to spoke periods in [−0.5, 0.5). Validate on rendered ground-truth pairs first (unit test:
  error < 0.02 spoke periods for |ν_alias| < 0.45).
- **Evaluation**: for each condition, sweep ν on a fine grid over [0, 1.5] (e.g. 61 values × several θ_0 and N). Predicted
  rate = estimate_rotation(last input frame, CNN prediction). Also record the **contrast/energy of the spokes** in the prediction
  (e.g. angular-profile std), because blur near integer ν washes the spokes out entirely.
- **Analysis tie-ins**: the theoretical fold ν_alias(ν), the sinc magnitude of the box filter vs ν, and the correlation
  between the CNN's predicted rate and ν_alias (impulse) and ν (true). The expected result: the impulse model traces the fold
  (corr with ν_alias > 0.9). With blur, the response near and beyond ν = 0.5 is flattened or attenuated, and spoke contrast collapses
  near integer ν.

## Deliverables
1. Library code with unit tests (renderer symmetry, blur = mean of sub-renders, rate estimator accuracy, fold function).
2. `scripts/05_aliasing_extension.py` (one command reproduces everything, using fixed seeds; it should run in under 20 min on 4 CPUs).
3. `figures/fig4_aliasing_fold.pdf/png`: (a) predicted vs true ν for impulse and blur, with ν_alias overlaid and the Nyquist line at ν = 0.5;
   (b) predicted spoke contrast vs ν, with the |sinc| response of the box filter overlaid; (c) small inset strips showing example
   frames (impulse vs blurred) at ν = 0.2, 0.5, 0.8 and 1.0.
4. `results/aliasing.json`:
   `{"nu": [...], "conditions": {"impulse": {"pred_nu": [...], "pred_nu_std": [...], "contrast": [...]}, "blur": {...}},
   "nu_alias": [...], "corr_pred_vs_alias": {"impulse": x, "blur": y}, "corr_pred_vs_true": {...},
   "train_loss": {...}, "val_loss": {...}, "config": {...}}`.
5. `report/sections/extension.tex` (`\section{Extension: Temporal Aliasing in a Learned Predictor}`): the sampling theory
   (wagon wheel, folding about f_s/2, the N-fold symmetry that makes the effective frequency N·f_r), the box filter as convolution
   in time and multiplication by a sinc in frequency, the setup, results with real numbers, and the implication for Atari world
   models that see every 4th frame.
6. Get an adversarial reviewer subagent to check the fold maths, the sign conventions of the rate estimator and the blur implementation.
