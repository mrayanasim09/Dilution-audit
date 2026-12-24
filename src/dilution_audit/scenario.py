"""Simulated close passes, each followed at nine tracking updates before closest approach.

The ranges and models are those of section 8 of ``prereg/HYPOTHESES.md``. Units: km and hours.
Encounter-plane axes: x is the long axis of the secondary's covariance at the first update, and
the direction of a burn. z is the short axis.
"""

from __future__ import annotations

import numpy as np
from scipy import special

from dilution_audit.pc import FloatArray

HOURS: FloatArray = np.arange(72.0, 0.0, -8.0)

_PRIMARY = (0.005, 0.048)  # sigma, km
_LONG = (0.37, 75.0)  # secondary sigma along x, km
_RATIO = (0.0017, 0.19)  # short / long
_CORRELATION = -0.66  # normal copula of long axis and ratio
_GAP = 16.0  # G-B: mean hours between observations
_MEASUREMENT = 0.02  # G-B: variance of one observation, in units of the starting covariance
_NOISE = 0.5  # G-B: process noise at 72 h, in the same units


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
