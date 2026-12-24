"""Phase 2 gate: the simulated truth agrees with the covariances and the exact Pc.

The errors are checked directly. The total number of collisions would not show a wrong error,
because with a uniform miss it hardly depends on the covariance.
"""

from dataclasses import replace

import numpy as np
import pytest

from dilution_audit import Events, simulate
from dilution_audit.pc import pc_circle_many


def _check_errors(events: Events) -> None:
    """The errors have the claimed covariance, and each step is independent of all later errors."""
    n = len(events.hbr)
    root = np.linalg.cholesky(events.true_cov)
    error = events.estimate - events.true_miss[:, None]

    def whiten(r: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.linalg.solve(r, x[..., None])[..., 0]

    z = whiten(root, error)
    own = np.einsum("nki,nkj->kij", z, z) / n
    step = whiten(root[:, :-1], error[:, :-1] - error[:, 1:])
    cross = np.einsum("nki,nlj->klij", step, z[:, 1:]) / n
    cross = cross[np.triu_indices(len(cross))]  # step k against the errors at every update after it
    assert np.abs(own - np.eye(2)).max() <= 5 * np.sqrt(2 / n)
    assert np.abs(cross).max() <= 5 / np.sqrt(n)


@pytest.mark.parametrize("generator", ["G-A", "G-B"])
def test_errors_have_the_covariance_they_claim(generator: str) -> None:
    _check_errors(simulate(generator, 100_000, seed=1))


@pytest.mark.parametrize("fault", ["last error", "independent errors", "wrong axes", "late link"])
def test_the_gate_catches_wrong_simulators(fault: str) -> None:
    events = simulate("G-A", 100_000, seed=1)
    last, truth = events.estimate[:, -1], events.true_miss
    if fault == "last error":  # twice too large
        wrong = replace(events, true_miss=last + 2 * (truth - last))
    elif fault == "independent errors":  # drawn anew at every update, as in Kuhl et al.
        noise = np.random.default_rng(2).standard_normal((*events.estimate.shape, 1))
        draw = (np.linalg.cholesky(events.true_cov) @ noise)[..., 0]
        wrong = replace(events, estimate=truth[:, None] + draw)
    elif fault == "late link":  # the first error follows the last one, not the second
        z = np.linalg.solve(np.linalg.cholesky(events.true_cov[:, -1]), (last - truth)[..., None])
        first = truth + (np.linalg.cholesky(events.true_cov[:, 0]) @ z)[..., 0]
        wrong = replace(
            events, estimate=np.concatenate([first[:, None], events.estimate[:, 1:]], 1)
        )
    else:  # variances 1.6 and 0.4 times the true ones, so the determinant changes little
        error = (events.estimate - truth[:, None]) * np.sqrt([1.6, 0.4])
        wrong = replace(events, estimate=truth[:, None] + error)
    with pytest.raises(AssertionError):
        _check_errors(wrong)


@pytest.mark.parametrize("generator", ["G-A", "G-B"])
def test_counted_collisions_agree_with_the_exact_pc(generator: str) -> None:
    # Ten times the radius, so that collisions are common enough to count.
    events = simulate(generator, 300_000, seed=1, radius=(0.05, 0.10))
    parts = np.array_split(np.arange(len(events.hbr)), 15)
    p = np.concatenate(
        [
            pc_circle_many(events.estimate[i, -1], events.true_cov[i, -1], events.hbr[i])
            for i in parts
        ]
    )
    hot = p >= 1e-2
    hit = np.linalg.norm(events.true_miss, axis=1) < events.hbr
    weight, p, hit = events.weight[hot], p[hot], hit[hot]
    assert hit.sum() > 400
    error = np.sqrt((weight**2 * p * (1 - p)).sum())
    assert abs((weight * (hit - p)).sum()) <= 3 * error
