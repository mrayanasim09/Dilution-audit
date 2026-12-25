"""Invented close passes for testing the experiment. They are not part of the study."""

from __future__ import annotations

import numpy as np

from dilution_audit.scenario import HOURS, Events

#: Factor on sigma at every update
SHRINK = {"toy-A": 0.8, "toy-B": 0.75}


def toy_events(
    generator: str, n: int, seed: int, reach: float, radius: tuple[float, float]
) -> Events:
    """Round covariances that shrink by a fixed factor. Same draw and weights as ``simulate``:
    half of the misses fall in an inner area, half in an area that is ``reach`` times larger."""
    rng = np.random.default_rng([seed, len(generator), int(1000 * SHRINK[generator])])
    hbr = rng.uniform(*radius, n) + rng.uniform(*radius, n)
    sigma = 10 ** rng.uniform(np.log10(0.3), np.log10(1.0), n)[:, None] * (
        SHRINK[generator] ** np.arange(len(HOURS))
    )
    # Distance in units of the inner radius, uniform over the inner or the larger area.
    far = np.sqrt(rng.random(n) * np.where(rng.random(n) < 0.5, 1.0, reach))
    angle = rng.uniform(0.0, 2.0 * np.pi, n)
    estimate = np.empty((n, len(HOURS), 2))
    estimate[:, 0] = (2.5 * sigma[:, 0] * far)[:, None] * np.stack(
        [np.cos(angle), np.sin(angle)], axis=1
    )
    for i in range(1, len(HOURS)):
        step = np.sqrt(sigma[:, i - 1] ** 2 - sigma[:, i] ** 2)
        estimate[:, i] = estimate[:, i - 1] + step[:, None] * rng.standard_normal((n, 2))
    return Events(
        hours=HOURS.copy(),
        hbr=hbr,
        weight=np.where(far <= 1.0, 1.0 / (0.5 + 0.5 / reach), 2.0 * reach),
        estimate=estimate,
        true_cov=sigma[:, :, None, None] ** 2 * np.eye(2),
        true_miss=estimate[:, -1] + sigma[:, -1:] * rng.standard_normal((n, 2)),
        reach=reach,
    )
