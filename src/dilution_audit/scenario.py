"""Simulated close passes, each followed at nine tracking updates before closest approach.

The ranges and models are those of section 8 of ``prereg/HYPOTHESES.md``. Units: km and hours.
Encounter-plane axes: x is the long axis of the secondary's covariance at the first update, and
the direction of a burn. z is the short axis.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import special

from dilution_audit.miscal import scale
from dilution_audit.pc import FloatArray

Generator = Literal["G-A", "G-B"]

HOURS: FloatArray = np.arange(72.0, 0.0, -8.0)

_PRIMARY = (0.005, 0.048)  # sigma, km
_LONG = (0.37, 75.0)  # secondary sigma along x, km
_RATIO = (0.0017, 0.19)  # short / long
_CORRELATION = -0.66  # normal copula of long axis and ratio
_GAP = 16.0  # G-B: mean hours between observations
_MEASUREMENT = 0.02  # G-B: variance of one observation, in units of the starting covariance
_NOISE = 0.5  # G-B: process noise at 72 h, in the same units
_FLOOR = 1e-7  # an event is a conjunction whose Pc at 72 h can be at least this
_OUTER = 1e-6  # Pc, with inflated sigma, up to which the wider region reaches


def _root(cov: FloatArray) -> FloatArray:
    """Symmetric square root of (n, 2, 2) covariances, in closed form."""
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] * cov[:, 1, 0]
    s = np.sqrt(np.maximum(det, 0.0))
    t = np.sqrt(np.maximum(cov[:, 0, 0] + cov[:, 1, 1] + 2.0 * s, 0.0))
    inverse = np.divide(1.0, t, out=np.zeros_like(t), where=t > 0.0)
    root: FloatArray = (cov + s[:, None, None] * np.eye(2)) * inverse[:, None, None]
    return root


def _start(rng: np.random.Generator, n: int) -> tuple[FloatArray, FloatArray]:
    """Primary and secondary covariance at 72 h."""

    def log_uniform(limits: tuple[float, float], u: FloatArray) -> FloatArray:
        low, high = limits
        return low * (high / low) ** u

    z1, z2 = rng.standard_normal((2, n))
    z2 = _CORRELATION * z1 + np.sqrt(1.0 - _CORRELATION**2) * z2
    long = log_uniform(_LONG, special.ndtr(z1))
    secondary = np.zeros((n, 2, 2))
    secondary[:, 0, 0] = long**2
    secondary[:, 1, 1] = (long * log_uniform(_RATIO, special.ndtr(z2))) ** 2
    sigma = log_uniform(_PRIMARY, rng.random(n))
    return sigma[:, None, None] ** 2 * np.eye(2), secondary


def _path_a(rng: np.random.Generator, primary: FloatArray, secondary: FloatArray) -> FloatArray:
    """G-A: the covariances shrink by factors at every update (Kuhl et al., with a power of 4.5)."""
    n, out = len(secondary), [primary + secondary]
    for _ in HOURS[1:]:
        primary = primary * 0.95
        seen = rng.random(n) < 0.5
        factor = np.where(seen, (1.0 - rng.uniform(0.05, 0.3, n)) ** 4.5, 1.0)
        secondary = secondary * factor[:, None, None]
        out.append(primary + secondary)
    return np.stack(out, 1)


def _path_b(rng: np.random.Generator, primary: FloatArray, secondary: FloatArray) -> FloatArray:
    """G-B: Kalman updates at random times with process noise, in units of the starting covariance.

    ``cov`` is the part that observations can remove. The rest, ``_NOISE * (t / 72)**3``, is the
    noise still to come after the last observation at ``t`` hours before closest approach.
    """
    n = len(secondary)
    cov = np.tile((1.0 - _NOISE) * np.eye(2), (n, 1, 1))
    last = np.full(n, HOURS[0])
    following = last - rng.exponential(_GAP, n)
    out = [cov + _NOISE * np.eye(2)]
    for hour in HOURS[1:]:
        while (due := following > hour).any():
            i = np.flatnonzero(due)
            grown = _NOISE * ((last[i] / HOURS[0]) ** 3 - (following[i] / HOURS[0]) ** 3)
            cov[i] += grown[:, None, None] * np.eye(2)
            last[i] = following[i]
            angle = rng.uniform(0.0, np.pi, len(i))
            look = np.stack([np.cos(angle), np.sin(angle)], -1)
            gain = np.einsum("nij,nj->ni", cov[i], look)
            innovation = (gain * look).sum(1) + _MEASUREMENT
            cov[i] -= np.einsum("ni,nj->nij", gain, gain) / innovation[:, None, None]
            following[i] -= rng.exponential(_GAP, len(i))
        out.append(cov + _NOISE * ((last / HOURS[0]) ** 3)[:, None, None] * np.eye(2))
    root = _root(primary + secondary)
    combined: FloatArray = np.einsum("nij,nkjl,nlm->nkim", root, np.stack(out, 1), root)
    return combined


def _half_axes(variance: FloatArray, hbr: FloatArray, c: float, limit: float) -> FloatArray:
    """Half-axes (n, 2) of the area of misses where Pc, with sigma times ``c``, is at least
    ``limit``; 0 where no miss reaches it.

    Small-target formula. It only decides which events are simulated; scores use the exact Pc.
    """
    padded = c**2 * variance + (hbr**2 / 4.0)[:, None]
    peak = hbr**2 / (2.0 * np.sqrt(padded.prod(1)))
    axes: FloatArray = np.sqrt(padded * 2.0 * np.log(np.maximum(peak / limit, 1.0))[:, None])
    return axes


def _region(variance: FloatArray, hbr: FloatArray, reach: float) -> FloatArray:
    """Half-axes of the ellipse that holds the floor and the area with Pc >= 1e-6 at every sigma
    scale 1, 1.41, 2, ... up to ``reach``. A larger sigma can also lower the largest Pc, so
    ``reach`` alone would not be enough."""
    scales = [*(2.0 ** (np.arange(0.0, 2.0 * np.log2(reach)) / 2.0)), reach]
    areas = [_half_axes(variance, hbr, c, _OUTER) for c in scales]
    region: FloatArray = np.max([_half_axes(variance, hbr, 1.0, _FLOOR), *areas], axis=0)
    return region


def _first_miss(
    rng: np.random.Generator, variance: FloatArray, hbr: FloatArray, reach: float
) -> tuple[FloatArray, FloatArray]:
    """Miss at 72 h and weight: even events uniform in the floor, odd ones uniform in the region.

    The weights give the same means as one uniform draw over the region, counted per event that
    passes the floor. Half of the events are drawn in the floor because nearly all risk is there.
    """
    floor, region = _half_axes(variance, hbr, 1.0, _FLOOR), _region(variance, hbr, reach)
    even = np.arange(len(hbr)) % 2 == 0
    angle, radius = rng.uniform(0.0, 2.0 * np.pi, len(hbr)), np.sqrt(rng.random(len(hbr)))
    unit = radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    miss = np.where(even[:, None], floor, region) * unit
    inside = even | (((miss / floor) ** 2).sum(1) <= 1.0)
    w = region.prod(1) / floor.prod(1)
    return miss, np.where(inside, 1.0 / (0.5 + 0.5 / w), 2.0 * w)


@dataclass(frozen=True, eq=False)
class Observed:
    """What a policy may see: read-only copies, without any true value.

    At time ``t`` a policy may only use ``until(t)``. The later updates are close to the truth, so
    reading them early is cheating.
    """

    hours: FloatArray  #: (m,), hours before closest approach, descending
    hbr: FloatArray  #: (n,), hard-body radius
    miss: FloatArray  #: (n, m, 2), estimated miss
    cov: FloatArray  #: (n, m, 2, 2), reported covariance

    def __post_init__(self) -> None:
        for field in fields(self):
            copy = np.array(getattr(self, field.name))
            copy.flags.writeable = False
            object.__setattr__(self, field.name, copy)

    def until(self, hours: float) -> Observed:
        """Only the updates up to ``hours`` before closest approach."""
        known = self.hours >= hours
        if not known.any():
            raise ValueError(f"there is no update yet at {hours} h before closest approach")
        return Observed(self.hours[known], self.hbr, self.miss[:, known], self.cov[:, known])


@dataclass(frozen=True, eq=False)
class Events:
    """The truth about n simulated close passes. Give a policy only ``observed(k)``."""

    hours: FloatArray  #: (9,), hours before closest approach, descending
    hbr: FloatArray  #: (n,), hard-body radius
    weight: FloatArray  #: (n,), use it through ``mean``
    estimate: FloatArray  #: (n, 9, 2), estimated miss at every update
    true_cov: FloatArray  #: (n, 9, 2, 2), covariance of the error of the estimate
    true_miss: FloatArray  #: (n, 2)
    reach: float  #: see ``simulate``

    def observed(self, k: float | tuple[float, float] = 1.0) -> Observed:
        """What a policy sees when the reported sigma is ``k`` times the true one."""
        return Observed(self.hours, self.hbr, self.estimate, scale(self.true_cov, k))

    def check_reach(self, factor: float) -> None:
        """Raise if a policy that sees the true sigma times ``factor`` could burn for passes that
        were not simulated."""
        if factor > self.reach * (1.0 + 1e-9):
            raise ValueError(f"simulate these events with a reach of at least {factor:.3g}")

    def mean(self, x: ArrayLike) -> float:
        """Mean of one value per event, per conjunction whose Pc at 72 h is at least 1e-7.

        This is ``sum(weight * x) / n``. ``np.mean`` and ``np.average`` give wrong answers here.
        """
        values = np.asarray(x, dtype=float)
        if values.shape != self.weight.shape or not np.isfinite(values).all():
            raise ValueError("x must hold one finite value per event")
        return float((self.weight * values).mean())


def simulate(
    generator: Generator,
    n: int,
    seed: int,
    reach: float = 4.0,
    radius: tuple[float, float] = (0.005, 0.010),
) -> Events:
    """Simulate ``n`` close passes, followed from 72 h to 8 h before closest approach.

    ``generator`` is the model of how tracking updates shrink the covariance: ``"G-A"`` by random
    factors, ``"G-B"`` by Kalman updates with process noise. ``radius`` is the range of the radius
    of each of the two objects.

    ``reach`` must be at least the largest factor by which a policy inflates sigma, times the
    largest ``k`` if that is above 1. Otherwise some of its burns are for passes that were never
    simulated, and it looks cheaper than it is. For a policy that doubles sigma, run at k = 1.5,
    use 3 or more. This assumes that policies do not burn below a Pc of about 1e-5.

    The same seed gives the same events only with the same NumPy version. An event takes about
    450 bytes; for very many events, call this several times with different seeds.
    """
    if generator not in ("G-A", "G-B"):
        raise ValueError(f"unknown generator {generator!r}")
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 1.0 <= reach < np.inf:
        raise ValueError("reach must be finite and at least 1")
    low, high = radius
    if not 0.0 < low <= high < np.inf:
        raise ValueError("radius must be a range (low, high) with 0 < low <= high")

    rng = np.random.default_rng(seed)
    hbr, primary, secondary = np.zeros(n), np.zeros((n, 2, 2)), np.zeros((n, 2, 2))
    todo = np.arange(n)
    for _ in range(100):
        hbr[todo] = rng.uniform(low, high, len(todo)) + rng.uniform(low, high, len(todo))
        primary[todo], secondary[todo] = _start(rng, len(todo))
        variance = np.diagonal(primary + secondary, axis1=1, axis2=2)
        todo = np.flatnonzero(_half_axes(variance, hbr, 1.0, _FLOOR)[:, 0] == 0.0)
        if not len(todo):
            break
    else:
        raise ValueError("radius is too small: some passes can never reach a Pc of 1e-7")

    path = _path_a if generator == "G-A" else _path_b
    cov = path(rng, primary, secondary)
    miss, weight = _first_miss(rng, variance, hbr, reach)
    estimate = np.empty((n, len(HOURS), 2))
    estimate[:, 0] = miss
    # Each error is the next one plus an independent step, so the steps add up to the covariances.
    for i in range(1, len(HOURS)):
        estimate[:, i] = estimate[:, i - 1] + _draw(rng, cov[:, i - 1] - cov[:, i])
    true_miss = estimate[:, -1] + _draw(rng, cov[:, -1])
    return Events(HOURS.copy(), hbr, weight, estimate, cov, true_miss, reach)


def _draw(rng: np.random.Generator, cov: FloatArray) -> FloatArray:
    step: FloatArray = np.einsum("nij,nj->ni", _root(cov), rng.standard_normal((len(cov), 2)))
    return step
