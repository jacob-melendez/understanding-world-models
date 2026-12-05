"""Wagon-wheel renderer and sampling helpers (owner: S3).

Conventions
-----------
* Image coordinates: row index grows downwards, column index grows to the right, the wheel is centred at
  ``c = (size - 1) / 2``. The polar angle of a pixel is ``phi = atan2(-(row - c), col - c)``, so a positive
  ``angle`` rotates the wheel **counter-clockwise on screen**.
* ``nu = N * f_r / f_s`` is the normalised rotation rate in *spoke periods per frame*. Between two frames the
  wheel turns by ``2*pi*nu/N`` radians. The wheel is exactly N-fold symmetric, so only ``nu mod 1`` is visible
  in impulse-sampled frames: the apparent rate is ``fold(nu) = nu - floor(nu + 1/2)`` in ``[-0.5, 0.5)``.
* Blur: frame k integrates the scene over the exposure ``[t_k, t_k + tau]`` with ``tau = 1/f_s`` (100% shutter),
  approximated by the mean of ``M`` sub-renders at the mid-points ``t_k + (m + 1/2) tau / M``. This is a
  temporal box filter of width ``1/f_s``; its frequency response on the spoke harmonic is
  ``sinc(nu) = sin(pi nu) / (pi nu)`` (exactly: a Dirichlet kernel ``sin(pi nu) / (M sin(pi nu / M))``).
"""
from __future__ import annotations

import numpy as np

# Wheel geometry, as fractions of the half-size of the image.
R_RIM_OUT = 0.94   # outer edge of the rim
R_RIM_IN = 0.84    # inner edge of the rim (spokes end here)
R_HUB = 0.22       # hub radius
SPOKE_DUTY = 0.30  # fraction of each spoke period covered by a spoke
V_BG, V_DISK, V_RIM, V_SPOKE, V_HUB = 0.0, 0.15, 0.6, 1.0, 0.6


def fold(nu):
    """Apparent (aliased) rate: ``nu - floor(nu + 0.5)``, in ``[-0.5, 0.5)`` spoke periods per frame."""
    nu = np.asarray(nu, dtype=np.float64)
    return nu - np.floor(nu + 0.5)


def box_sinc(nu, harmonic: int = 1):
    """|frequency response| of the 100%-shutter temporal box filter on spoke harmonic ``harmonic``:
    ``|sinc(harmonic * nu)|`` with the normalised sinc ``sin(pi x)/(pi x)``."""
    return np.abs(np.sinc(harmonic * np.asarray(nu, dtype=np.float64)))


def _wrap_pi(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _polar_grid(size: int, aa: int):
    """(r_norm, phi) on a supersampled grid, in units of output pixels about the image centre."""
    n = size * aa
    s = (np.arange(n) + 0.5) / aa - 0.5          # sample positions in output-pixel coordinates
    c = (size - 1) / 2.0
    yy, xx = np.meshgrid(s - c, s - c, indexing="ij")
    r = np.hypot(xx, yy) / (size / 2.0)
    phi = np.arctan2(-yy, xx)
    return r, phi


def render_wheel(n_spokes: int, angle, size: int = 32, aa: int = 4) -> np.ndarray:
    """Anti-aliased (``aa``×``aa`` supersampled) grayscale wheel with ``n_spokes`` spokes, in [0, 1].

    ``angle`` may be a scalar (returns [size, size]) or an array of shape [...] (returns [..., size, size]).
    The image is exactly invariant under ``angle -> angle + 2*pi/n_spokes``.
    """
    angle = np.asarray(angle, dtype=np.float64)
    r, phi = _polar_grid(size, aa)
    a = angle[..., None, None]
    # Spoke membership depends only on N*(phi - angle) mod 2*pi -> exact N-fold symmetry.
    spoke = np.abs(_wrap_pi(n_spokes * (phi - a))) < np.pi * SPOKE_DUTY
    img = np.full(np.broadcast_shapes(a.shape, r.shape), V_BG)
    disk = r < R_RIM_OUT
    img = np.where(disk, V_DISK, img)
    img = np.where(disk & (r < R_RIM_IN) & (r >= R_HUB) & spoke, V_SPOKE, img)
    img = np.where((r >= R_RIM_IN) & disk, V_RIM, img)
    img = np.where(r < R_HUB, V_HUB, img)
    sh = img.shape[:-2] + (size, aa, size, aa)
    return img.reshape(sh).mean(axis=(-3, -1))


def frame_angles(n_spokes: int, nu: float, n_frames: int, theta0: float = 0.0) -> np.ndarray:
    """Wheel angle at the start of each frame's exposure: ``theta0 + 2*pi*nu*k/N``."""
    return theta0 + 2 * np.pi * nu * np.arange(n_frames) / n_spokes


def subframe_offsets(n_spokes: int, nu: float, blur: bool, m_sub: int = 16) -> np.ndarray:
    """Angle offsets (within one frame) of the sub-renders: mid-points of the exposure for blur, 0 otherwise."""
    if not blur:
        return np.zeros(1)
    return 2 * np.pi * nu / n_spokes * (np.arange(m_sub) + 0.5) / m_sub


def render_video(n_spokes: int, nu: float, n_frames: int, theta0: float = 0.0, blur: bool = False,
                 size: int = 32, aa: int = 4, m_sub: int = 16) -> np.ndarray:
    """[n_frames, size, size] float video of the wheel. ``blur=True`` -> each frame is the mean of ``m_sub``
    sub-renders spread over the full frame interval (temporal box filter, 100% shutter)."""
    ang = frame_angles(n_spokes, nu, n_frames, theta0)[:, None] + subframe_offsets(n_spokes, nu, blur, m_sub)
    return render_wheel(n_spokes, ang, size, aa).mean(axis=1)


class WheelLUT:
    """Fast renderer: per spoke count, a table of ``L`` renders over one spoke period, linearly interpolated
    in angle. Used to generate training data (direct rendering is ~50x slower). Agrees with
    ``render_wheel`` to ~1e-3 for L = 1024 (see tests)."""

    def __init__(self, n_spokes_list=(3, 4, 5, 6, 8), size: int = 32, aa: int = 4, L: int = 1024):
        self.size, self.L = size, L
        self.tables = {}
        for n in n_spokes_list:
            ang = 2 * np.pi / n * np.arange(L) / L
            self.tables[n] = np.concatenate(
                [render_wheel(n, ang[i:i + 128], size, aa) for i in range(0, L, 128)]).astype(np.float32)

    def render(self, n_spokes: int, angle) -> np.ndarray:
        angle = np.asarray(angle, dtype=np.float64)
        u = (angle * n_spokes / (2 * np.pi)) % 1.0 * self.L
        i0 = np.floor(u).astype(np.int64) % self.L
        w = (u - np.floor(u)).astype(np.float32)[..., None, None]
        t = self.tables[n_spokes]
        return (1 - w) * t[i0] + w * t[(i0 + 1) % self.L]

    def video(self, n_spokes: int, nu: float, n_frames: int, theta0: float = 0.0, blur: bool = False,
              m_sub: int = 16) -> np.ndarray:
        ang = frame_angles(n_spokes, nu, n_frames, theta0)[:, None] + subframe_offsets(n_spokes, nu, blur, m_sub)
        return self.render(n_spokes, ang).mean(axis=1)


def make_dataset(lut: WheelLUT, n_samples: int, blur: bool, rng: np.random.Generator, ctx: int = 4,
                 n_spokes_choices=(3, 4, 5, 6, 8), nu_range=(0.0, 1.5), m_sub: int = 16):
    """Random clips: X float32 [n, ctx, H, W], Y float32 [n, 1, H, W] (the next frame), plus the
    per-sample (n_spokes, nu, theta0) as arrays."""
    ns = rng.choice(np.asarray(n_spokes_choices), size=n_samples)
    nus = rng.uniform(*nu_range, size=n_samples)
    th0 = rng.uniform(0, 2 * np.pi, size=n_samples)
    H = lut.size
    vids = np.empty((n_samples, ctx + 1, H, H), np.float32)
    for i in range(n_samples):
        vids[i] = lut.video(int(ns[i]), float(nus[i]), ctx + 1, float(th0[i]), blur, m_sub)
    return vids[:, :ctx], vids[:, ctx:], ns, nus, th0
