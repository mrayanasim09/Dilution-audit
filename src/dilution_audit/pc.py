"""Two-dimensional probability of collision (Pc), maximum Pc over covariance scale,
the signed dilution coordinate, and a Monte Carlo cross-check.

Conventions follow NASA CARA's ``Pc2D_Foster`` (CARA_Analysis_Tools):

* relative position ``r = r1 - r2`` and velocity ``v = v1 - v2``;
* encounter frame ``y = v/|v|``, ``z = (r x v)/|r x v|``, ``x = y x z``;
* the combined 3x3 position covariance is projected onto the (x, z) plane;
* eigenvalues of the projected covariance below ``(1e-4 * HBR)^2`` are clipped.

Units are whatever the caller uses (all inputs must be consistent).

Instead of a 2D quadrature, Pc is reduced to an exact 1D integral in the
principal axes of the covariance: the coordinate along the thin axis is
integrated numerically and the other analytically with the normal CDF.

Rounding in the covariance entries limits the accuracy of Pc once
sigma_max / sigma_min (after clipping) exceeds about 1e6: relative errors can pass
1e-3, mostly in the tails. By a ratio of about 1e8 (sigma_max of 1e4 * HBR at the
clipping limit) Pc can be wrong by orders of magnitude.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize, special

Shape = Literal["circle", "square", "square_equal_area"]
FloatArray = NDArray[np.float64]

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))


# ----------------------------------------------------------------------------- geometry


def encounter_plane(
    r1: ArrayLike,
    v1: ArrayLike,
    cov1: ArrayLike,
    r2: ArrayLike,
    v2: ArrayLike,
    cov2: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Project a conjunction onto the 2D encounter plane.

    Returns the miss vector ``(x, z)`` and the 2x2 combined position covariance in
    the plane. ``cov1`` and ``cov2`` may be 3x3 or 6x6 (only the position block is used).
    Raises ``ValueError`` for zero relative velocity, where the plane is undefined.
    """
    r = np.asarray(r1, dtype=float) - np.asarray(r2, dtype=float)
    v = np.asarray(v1, dtype=float) - np.asarray(v2, dtype=float)
    c = np.asarray(cov1, dtype=float)[:3, :3] + np.asarray(cov2, dtype=float)[:3, :3]

    speed = np.linalg.norm(v)
    if speed == 0.0:
        raise ValueError("2D Pc is undefined for zero relative velocity")
    h = np.cross(r, v)
    h -= (h @ v) / speed**2 * v  # far from TCA, rounding leaves h not quite perpendicular to v
    # Direct hit: h is only rounding noise, and any in-plane axes will do for a circle.
    if np.linalg.norm(h) <= 1e-12 * np.linalg.norm(r) * speed:
        h = np.cross(np.eye(3)[np.argmin(np.abs(v))], v)
    y_hat = v / speed
    z_hat = h / np.linalg.norm(h)
    x_hat = np.cross(y_hat, z_hat)
    proj = np.vstack([x_hat, z_hat])  # 2x3

    miss = proj @ r
    cov2d = proj @ c @ proj.T
    return miss, 0.5 * (cov2d + cov2d.T)


# ----------------------------------------------------------------------------- Pc


def _check_inputs(miss: ArrayLike, cov2d: ArrayLike, hbr: float) -> None:
    """A NaN Pc would compare as below any threshold, so bad inputs must raise."""
    if not (np.isfinite(miss).all() and np.isfinite(cov2d).all() and 0.0 <= hbr < np.inf):
        raise ValueError("miss, cov2d and hbr must be finite, and hbr non-negative")


def _interval_prob(lo: float, hi: float) -> float:
    """P(lo < Z < hi) for standard normal Z, accurate in both tails."""
    if lo > 0.0:
        return float(special.ndtr(-lo) - special.ndtr(-hi))
    return float(special.ndtr(hi) - special.ndtr(lo))


def _integrate_normal(
    miss: ArrayLike,
    cov2d: ArrayLike,
    floor: float,
    half_width: Callable[[FloatArray], float],
    chord: Callable[[float, FloatArray], tuple[float, float]],
    kinks: Callable[[FloatArray], list[float]],
) -> float:
    """Probability that N(miss, cov2d) falls in a convex region symmetric about the origin.

    ``u`` runs along the thin principal axis and ``w`` along the wide one. The region spans
    ``|u| < half_width(axes)`` and ``chord(u, axes)`` in ``w``. ``w`` is integrated exactly.
    Eigenvalues below ``floor`` are raised to it.
    """
    vals, axes = np.linalg.eigh(np.asarray(cov2d, dtype=float))
    vals = np.maximum(vals, floor)
    if not np.all(vals > 0.0):
        raise ValueError("cov2d must be positive definite")
    mu, mw = axes.T @ np.asarray(miss, dtype=float)
    su, sw = np.sqrt(vals)
    reach = half_width(axes)

    def integrand(theta: float) -> float:
        u = reach * np.sin(theta)
        lo, hi = chord(u, axes)
        z = (u - mu) / su
        dens = np.exp(-0.5 * z * z) / (su * _SQRT_2PI)
        return float(dens * _interval_prob((lo - mw) / sw, (hi - mw) / sw) * reach * np.cos(theta))

    # Without break points quad can step over a density far narrower than the region.
    points = [mu + k * su for k in (-8.0, -1.0, 0.0, 1.0, 8.0)] + kinks(axes)
    inside = [float(np.arcsin(p / reach)) for p in points if abs(p) < reach]
    val, _ = integrate.quad(
        integrand, -np.pi / 2, np.pi / 2, points=inside or None, epsabs=0.0, epsrel=1e-10, limit=400
    )
    return float(min(max(val, 0.0), 1.0))


def pc_circle(miss: ArrayLike, cov2d: ArrayLike, hbr: float, floor: float = 0.0) -> float:
    """Pc for a circular hard-body region of radius ``hbr`` centred on the origin,
    with relative position ~ N(miss, cov2d). Eigenvalues are clipped up to ``floor``."""
    _check_inputs(miss, cov2d, hbr)

    def chord(u: float, _: FloatArray) -> tuple[float, float]:
        h = float(np.sqrt(max(hbr * hbr - u * u, 0.0)))
        return -h, h

    return _integrate_normal(miss, cov2d, floor, lambda _: hbr, chord, lambda _: [])


def pc_square(miss: ArrayLike, cov2d: ArrayLike, half_width: float, floor: float = 0.0) -> float:
    """Pc for an axis-aligned square ``[-a, a]^2`` in the encounter-plane axes."""
    _check_inputs(miss, cov2d, half_width)
    a = half_width

    def chord(u: float, axes: FloatArray) -> tuple[float, float]:
        spans = [(-u * p / q, a / abs(q)) for p, q in axes if q != 0.0]
        lo, hi = max(c - h for c, h in spans), min(c + h for c, h in spans)
        return lo, max(lo, hi)

    def kinks(axes: FloatArray) -> list[float]:
        corner = a * float(abs(abs(axes[0, 0]) - abs(axes[1, 0])))
        return [-corner, corner]

    return _integrate_normal(
        miss, cov2d, floor, lambda axes: a * float(np.abs(axes[:, 0]).sum()), chord, kinks
    )


def pc_2d_plane(miss: ArrayLike, cov2d: ArrayLike, hbr: float, shape: Shape = "circle") -> float:
    """Pc in the encounter plane for a given hard-body shape, with CARA's eigenvalue clipping."""
    floor = (1e-4 * hbr) ** 2
    if shape == "circle":
        return pc_circle(miss, cov2d, hbr, floor)
    if shape == "square":
        return pc_square(miss, cov2d, hbr, floor)
    if shape == "square_equal_area":
        return pc_square(miss, cov2d, np.sqrt(np.pi) / 2 * hbr, floor)
    raise ValueError(f"unknown hard-body shape {shape!r}")


def pc2d(
    r1: ArrayLike,
    v1: ArrayLike,
    cov1: ArrayLike,
    r2: ArrayLike,
    v2: ArrayLike,
    cov2: ArrayLike,
    hbr: float,
    shape: Shape = "circle",
) -> float:
    """2D Pc from the states and covariances of both objects at TCA (CARA conventions)."""
    miss, c = encounter_plane(r1, v1, cov1, r2, v2, cov2)
    return pc_2d_plane(miss, c, hbr, shape)


# ----------------------------------------------------------------------------- max Pc, dilution


def max_pc_over_scale(miss: ArrayLike, cov2d: ArrayLike, hbr: float) -> tuple[float, float]:
    """Maximise Pc over a uniform scale of the covariance, ``C -> alpha * C``.

    Returns ``(alpha_star, pc_max)``. ``alpha_star`` scales *variances*; the
    corresponding standard-deviation scale is ``sqrt(alpha_star)``. If the miss
    vector lies inside the hard-body circle, Pc keeps rising as the covariance
    shrinks, and ``(0.0, 1.0)`` is returned.
    """
    _check_inputs(miss, cov2d, hbr)
    if hbr == 0.0:
        raise ValueError("maximum Pc is undefined for a zero hard-body radius")
    m = np.asarray(miss, dtype=float)
    c = np.asarray(cov2d, dtype=float)
    if float(np.linalg.norm(m)) < hbr:
        return 0.0, 1.0
    d2 = float(m @ np.linalg.solve(c, m))
    guess = np.log(max(d2 / 2.0, 1e-300))

    def neg_log_pc(log_alpha: float) -> float:
        return -float(np.log(max(pc_circle(m, np.exp(log_alpha) * c, hbr), 1e-300)))

    lo, hi = guess - np.log(100.0), guess + np.log(100.0)
    for _ in range(5):
        res = optimize.minimize_scalar(
            neg_log_pc, bounds=(lo, hi), method="bounded", options={"xatol": 1e-8}
        )
        x = float(res.x)
        width = hi - lo
        if x - lo < 1e-3 * width:
            lo, hi = lo - width, lo + 1e-3 * width
        elif hi - x < 1e-3 * width:
            lo, hi = hi - 1e-3 * width, hi + width
        else:
            break
    alpha = float(np.exp(x))
    return alpha, pc_circle(m, alpha * c, hbr)


def dilution_coordinate(miss: ArrayLike, cov2d: ArrayLike, hbr: float) -> float:
    """Signed dilution coordinate ``s = log10(sigma / sigma_at_max_Pc)``.

    ``s > 0``: the covariance is larger than the one that maximises Pc (diluted
    region; shrinking the covariance would raise Pc). ``s < 0``: robust region.
    Returns ``+inf`` when the miss vector is inside the hard-body circle.
    """
    alpha, _ = max_pc_over_scale(miss, cov2d, hbr)
    if alpha == 0.0:
        return float("inf")
    return float(-0.5 * np.log10(alpha))


# ----------------------------------------------------------------------------- Monte Carlo


def pc_monte_carlo(
    miss: ArrayLike,
    cov2d: ArrayLike,
    hbr: float,
    n_samples: int,
    rng: np.random.Generator,
    chunk: int = 1_000_000,
) -> tuple[float, float]:
    """Monte Carlo estimate of the circular 2D Pc and its standard error."""
    _check_inputs(miss, cov2d, hbr)
    m = np.asarray(miss, dtype=float)
    chol = np.linalg.cholesky(np.asarray(cov2d, dtype=float))
    hits = 0
    remaining = n_samples
    while remaining > 0:
        k = min(chunk, remaining)
        pts = m + rng.standard_normal((k, 2)) @ chol.T
        hits += int(np.count_nonzero(np.einsum("ij,ij->i", pts, pts) < hbr * hbr))
        remaining -= k
    p = hits / n_samples
    return p, float(np.sqrt(p * (1.0 - p) / n_samples))
