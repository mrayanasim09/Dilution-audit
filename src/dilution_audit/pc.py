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
from scipy import integrate, special

Shape = Literal["circle", "square", "square_equal_area"]
FloatArray = NDArray[np.float64]

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))
_CLIP = 1e-4  # CARA: the smallest sigma allowed, as a share of the hard-body radius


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
    Raises ``ValueError`` for zero relative velocity, where the plane is undefined, and if either
    covariance has a clearly negative eigenvalue.
    """
    r = np.asarray(r1, dtype=float) - np.asarray(r2, dtype=float)
    v = np.asarray(v1, dtype=float) - np.asarray(v2, dtype=float)
    covs = [np.asarray(cov, dtype=float)[:3, :3] for cov in (cov1, cov2)]
    c = covs[0] + covs[1]
    _check_symmetric(c)
    for cov in covs:  # the sum can hide one covariance with the wrong sign
        _check_not_negative(np.linalg.eigvalsh(cov))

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


def _check_symmetric(cov: FloatArray) -> None:
    """A half-filled matrix would otherwise pass as a different covariance."""
    gap = np.abs(cov - np.swapaxes(cov, -1, -2)).max(axis=(-2, -1))
    if np.any(gap > 1e-9 * np.abs(cov).max(axis=(-2, -1))):
        raise ValueError("covariance must be symmetric")


def _check_not_negative(vals: FloatArray) -> None:
    """Clipping is for rounding errors only: a clearly negative eigenvalue is a wrong matrix.

    ``vals`` are in ascending order.
    """
    # shortcut: 1e-6 is a judgement. NASA's non-PD case is at 1e-9; raise it if real CDMs exceed it.
    if np.any(vals[..., 0] < -1e-6 * vals[..., -1]):
        raise ValueError("covariance must be positive definite")


def _check_inputs(miss: ArrayLike, cov2d: ArrayLike, hbr: ArrayLike) -> None:
    """A NaN Pc would compare as below any threshold, so bad inputs must raise."""
    m, c, h = (np.asarray(a, dtype=float) for a in (miss, cov2d, hbr))
    if not (np.isfinite(m).all() and np.isfinite(c).all() and np.all((h >= 0) & (h < np.inf))):
        raise ValueError("miss, cov2d and hbr must be finite, and hbr non-negative")
    _check_symmetric(c)


def _principal_axes(cov2d: ArrayLike, floor: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Eigenvalues (thin axis first) raised to ``floor``, and the axes as columns."""
    vals, axes = np.linalg.eigh(np.asarray(cov2d, dtype=float))
    _check_not_negative(vals)
    vals = np.maximum(vals, np.asarray(floor, dtype=float)[..., None])
    if not np.all(vals > 0.0):
        raise ValueError("cov2d must be positive definite")
    return vals, axes


def _interval_prob(lo: float, hi: float) -> float:
    """P(lo < Z < hi) for standard normal Z, accurate in both tails."""
    if lo > 0.0:
        return float(special.ndtr(-lo)) - float(special.ndtr(-hi))
    return float(special.ndtr(hi)) - float(special.ndtr(lo))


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
    vals, axes = _principal_axes(cov2d, floor)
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
    floor = (_CLIP * hbr) ** 2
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


# ----------------------------------------------------------------------------- many events at once

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_AT_ONCE = 20_000  # events; each needs about 5 kB while its Pc is computed


def _circle_many(
    miss: FloatArray, vals: FloatArray, hbr: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Pc for n events in principal axes, and E[squared Mahalanobis distance | collision]."""
    if len(hbr) > _AT_ONCE:
        parts = [slice(i, i + _AT_ONCE) for i in range(0, len(hbr), _AT_ONCE)]
        done = [_circle_many(miss[j], vals[j], hbr[j]) for j in parts]
        return np.concatenate([d[0] for d in done]), np.concatenate([d[1] for d in done])
    pc, mean = _disc_integral(miss, vals, hbr, split=False)
    # If both sigmas are tiny next to the radius, the edge of the disc is a step for 64 nodes.
    tiny = vals[:, 1] < (0.02 * hbr) ** 2
    if tiny.any():
        pc[tiny], mean[tiny] = _disc_integral(miss[tiny], vals[tiny], hbr[tiny], split=True)
    return pc, mean


def _disc_integral(
    miss: FloatArray, vals: FloatArray, hbr: FloatArray, split: bool
) -> tuple[FloatArray, FloatArray]:
    """``_circle_many`` with 64 nodes, or with 64 nodes on each side of the step and across it."""
    mu, mw = miss[:, :1], np.abs(miss[:, 1:])
    su, sw = np.sqrt(vals[:, :1]), np.sqrt(vals[:, 1:])
    h = hbr[:, None]
    # The part of the disc within 8.5 sigma of its point nearest to the miss along the thin axis.
    near = np.clip(mu, -h, h)
    lo = np.arcsin(np.clip((near - 8.5 * su) / h, -1.0, 1.0))
    hi = np.arcsin(np.clip((near + 8.5 * su) / h, -1.0, 1.0))
    cuts = np.hstack([lo, hi])
    if split:
        step = np.copysign(np.arccos(np.minimum(mw / h, 1.0)), mu)
        cuts = np.hstack([lo, np.clip(step + 8.5 * sw / h * [-1.0, 1.0], lo, hi), hi])
    middle, half = 0.5 * (cuts[:, 1:] + cuts[:, :-1]), 0.5 * np.diff(cuts)
    shape = len(cuts), half.shape[1] * len(_NODES)
    theta = (middle[..., None] + half[..., None] * _NODES).reshape(shape)
    chord = h * np.cos(theta)
    z = (h * np.sin(theta) - mu) / su
    weight = np.exp(-0.5 * z * z) / (su * _SQRT_2PI) * chord
    weight *= (half[..., None] * _WEIGHTS).reshape(shape)
    a, b = (-chord - mw) / sw, (chord - mw) / sw
    inside = special.ndtr(b) - special.ndtr(a)
    second = inside - (b * np.exp(-0.5 * b * b) - a * np.exp(-0.5 * a * a)) / _SQRT_2PI
    pc = (weight * inside).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.minimum(pc, 1.0), (weight * (z * z * inside + second)).sum(axis=1) / pc


def _to_principal(
    miss: ArrayLike, cov2d: ArrayLike, hbr: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    m, c = np.asarray(miss, dtype=float), np.asarray(cov2d, dtype=float)
    if m.shape[1:] != (2,) or c.shape[1:] != (2, 2):  # a flat miss would pass as two events
        raise ValueError("miss must have shape (n, 2) and cov2d shape (n, 2, 2)")
    _check_inputs(m, c, hbr)
    n = np.broadcast_shapes(m.shape[:1], c.shape[:1])  # one miss may go with many covariances
    m, h = np.broadcast_to(m, (*n, 2)), np.broadcast_to(np.asarray(hbr, dtype=float), n)
    if np.any(h == 0.0):
        raise ValueError("the hard-body radius must be positive")
    vals, axes = _principal_axes(c, (_CLIP * h) ** 2)
    return np.einsum("nji,nj->ni", axes, m), vals, h


def pc_circle_many(miss: ArrayLike, cov2d: ArrayLike, hbr: ArrayLike) -> FloatArray:
    """``pc_2d_plane`` (circle) for n events: ``miss`` (n, 2), ``cov2d`` (n, 2, 2), ``hbr`` (n,).

    The relative difference is below 1e-7 for Pc above 1e-11, but can reach 0.3% near 1e-24.
    """
    return _circle_many(*_to_principal(miss, cov2d, hbr))[0]


# ----------------------------------------------------------------------------- max Pc, dilution


def max_pc_over_scale_many(
    miss: ArrayLike, cov2d: ArrayLike, hbr: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """``max_pc_over_scale`` for n events; shapes as in ``pc_circle_many``.

    d(log Pc)/d(log alpha) = E[q | collision]/2 - 1, where q is the squared Mahalanobis distance
    under alpha * C. So Pc peaks where that mean is 2, and alpha* lies between half the smallest
    and half the largest q (under C) on the disc.
    """
    m, vals, h = _to_principal(miss, cov2d, hbr)
    dist = np.linalg.norm(m, axis=1)
    alpha, pc = np.zeros(len(m)), np.ones(len(m))
    todo = np.flatnonzero(dist >= h)
    m, vals, h, dist = m[todo], vals[todo], h[todo], dist[todo]
    d, r = np.sqrt((m * m / vals).sum(axis=1)), h / np.sqrt(vals[:, 0])
    hi = np.log(0.5 * (d + r) ** 2)
    nearest = np.maximum(d - r, (dist - h) / np.sqrt(vals[:, 1]))
    lo = np.log(np.maximum(0.5 * nearest**2, 1e-30 * np.exp(hi)))
    f_lo, f_hi = np.full(len(m), np.nan), np.full(len(m), np.nan)
    side = np.zeros(len(m))
    # Regula falsi (Illinois), with bisection until both ends have a finite value.
    for _ in range(200):
        with np.errstate(invalid="ignore", divide="ignore"):
            x = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
        x = np.where((x > lo) & (x < hi), x, 0.5 * (lo + hi))
        p, q = _circle_many(m, vals * np.exp(x)[:, None], h)
        with np.errstate(divide="ignore"):
            f = np.log(0.5 * q)
        up = ~(f <= 0.0)  # Pc still rises with alpha; also where Pc underflows to 0
        f_hi = np.where(up, np.where(side == 1, 0.5 * f_hi, f_hi), f)
        f_lo = np.where(up, f, np.where(side == -1, 0.5 * f_lo, f_lo))
        lo, hi, side = np.where(up, x, lo), np.where(up, hi, x), np.where(up, 1, -1)
        done = (np.abs(f) < 1e-10) | (hi - lo < 1e-10)
        alpha[todo[done]], pc[todo[done]] = np.exp(x[done]), p[done]
        if done.all():
            return alpha, pc
        go = ~done
        todo, m, vals, h, side = todo[go], m[go], vals[go], h[go], side[go]
        lo, hi, f_lo, f_hi = lo[go], hi[go], f_lo[go], f_hi[go]
    raise RuntimeError("maximum Pc search did not converge")


def dilution_coordinate_many(miss: ArrayLike, cov2d: ArrayLike, hbr: ArrayLike) -> FloatArray:
    """``dilution_coordinate`` for n events; shapes as in ``pc_circle_many``."""
    with np.errstate(divide="ignore"):
        coordinate: FloatArray = -0.5 * np.log10(max_pc_over_scale_many(miss, cov2d, hbr)[0])
    return coordinate


def max_pc_over_scale(miss: ArrayLike, cov2d: ArrayLike, hbr: float) -> tuple[float, float]:
    """Maximise Pc over a uniform scale of the covariance, ``C -> alpha * C``.

    Returns ``(alpha_star, pc_max)``. ``alpha_star`` scales *variances*; the
    corresponding standard-deviation scale is ``sqrt(alpha_star)``. If the miss
    vector lies inside the hard-body circle, Pc keeps rising as the covariance
    shrinks, and ``(0.0, 1.0)`` is returned. Eigenvalues are clipped once, before
    scaling, as in ``pc_2d_plane``.
    """
    alpha, pc = max_pc_over_scale_many(np.asarray(miss)[None], np.asarray(cov2d)[None], hbr)
    return float(alpha[0]), float(pc[0])


def dilution_coordinate(miss: ArrayLike, cov2d: ArrayLike, hbr: float) -> float:
    """Signed dilution coordinate ``s = log10(sigma / sigma_at_max_Pc)``.

    ``s > 0``: the covariance is larger than the one that maximises Pc (diluted
    region; shrinking the covariance would raise Pc). ``s < 0``: robust region.
    Returns ``+inf`` when the miss vector is inside the hard-body circle.
    """
    return float(dilution_coordinate_many(np.asarray(miss)[None], np.asarray(cov2d)[None], hbr)[0])


# ----------------------------------------------------------------------------- Monte Carlo


def pc_monte_carlo(
    miss: ArrayLike,
    cov2d: ArrayLike,
    hbr: float,
    n_samples: int,
    rng: np.random.Generator,
    chunk: int = 1_000_000,
) -> tuple[float, float]:
    """Monte Carlo estimate of ``pc_2d_plane`` (circle) and its standard error."""
    _check_inputs(miss, cov2d, hbr)
    if n_samples < 1 or chunk < 1:
        raise ValueError("n_samples and chunk must be at least 1")
    m = np.asarray(miss, dtype=float)
    vals, axes = _principal_axes(cov2d, (_CLIP * hbr) ** 2)
    root = axes * np.sqrt(vals)
    hits = 0
    remaining = n_samples
    while remaining > 0:
        k = min(chunk, remaining)
        pts = m + rng.standard_normal((k, 2)) @ root.T
        hits += int(np.count_nonzero(np.einsum("ij,ij->i", pts, pts) < hbr * hbr))
        remaining -= k
    p = hits / n_samples
    return p, float(np.sqrt(p * (1.0 - p) / n_samples))
