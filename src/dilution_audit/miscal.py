"""Make a covariance wrong on purpose."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from dilution_audit.pc import FloatArray, _check_symmetric


def scale(cov: ArrayLike, k: float | tuple[float, float]) -> FloatArray:
    """Multiply the sigmas of ``cov``, of shape (..., 2, 2), by ``k``.

    A single ``k`` gives ``k**2 * cov``. A pair scales the two encounter-plane axes separately:
    first x, the long axis of a simulated event at its first update, then z.
    """
    c, s = np.asarray(cov, dtype=float), np.asarray(k, dtype=float)
    if s.shape not in ((), (2,)) or not np.all((s > 0.0) & (s < np.inf)):
        raise ValueError("k must be one or two positive, finite numbers")
    if c.shape[-2:] != (2, 2) or not np.isfinite(c).all():
        raise ValueError("cov must be finite and have shape (..., 2, 2)")
    _check_symmetric(c)
    s = np.broadcast_to(s, (2,))
    out: FloatArray = c * np.outer(s, s)
    if np.any(np.linalg.eigvalsh(out)[..., 0] <= 0.0):
        raise ValueError("covariance must be positive definite")
    return out
