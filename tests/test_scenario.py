"""The simulator: covariance paths, the region of first misses, and the public classes."""

from collections.abc import Callable

import numpy as np
import pytest
from scipy.stats import spearmanr

from dilution_audit.scenario import _path_a, _path_b, _root, _start

# ---------------------------------------------------------------- covariance paths


def test_root() -> None:
    a = np.array([[4.0, 1.0], [1.0, 3.0]])
    one = np.ones((2, 2))
    almost = np.array([[1.0, 1.0], [1.0, 1.0 - 1e-16]])  # det slightly negative
    root = _root(np.stack([a, np.zeros((2, 2)), one, almost]))
    np.testing.assert_allclose(root[0] @ root[0], a, atol=1e-14)
    np.testing.assert_array_equal(root[1], 0.0)
    np.testing.assert_allclose(root[2] @ root[2], one, atol=1e-14)
    assert np.isfinite(root[3]).all()


def test_start_matches_the_plan() -> None:
    primary, secondary = _start(np.random.default_rng(1), 200_000)
    long, short = np.sqrt(secondary[:, 0, 0]), np.sqrt(secondary[:, 1, 1])
    assert long.min() >= 0.37
    assert long.max() <= 75.0
    assert (short / long).min() >= 0.0017 * (1 - 1e-12)
    assert (short / long).max() <= 0.19 * (1 + 1e-12)
    assert np.median(long) == pytest.approx(np.sqrt(0.37 * 75.0), rel=0.02)
    assert np.median(short / long) == pytest.approx(np.sqrt(0.0017 * 0.19), rel=0.02)
    assert spearmanr(long, short / long)[0] == pytest.approx(-0.64, abs=0.01)
    assert np.all(secondary[:, 0, 1] == 0.0)
    assert np.all(secondary[:, 1, 0] == 0.0)
    sigma = np.sqrt(primary[:, 0, 0])
    assert sigma.min() >= 0.005
    assert sigma.max() <= 0.048
    np.testing.assert_array_equal(primary, sigma[:, None, None] ** 2 * np.eye(2))


@pytest.mark.parametrize(("path", "shrink"), [(_path_a, 0.643), (_path_b, 0.606)])
def test_path(path: Callable[..., np.ndarray], shrink: float) -> None:
    rng = np.random.default_rng(2)
    primary, secondary = _start(rng, 50_000)
    cov = path(rng, primary, secondary)
    assert cov.shape == (50_000, 9, 2, 2)
    np.testing.assert_allclose(cov[:, 0], primary + secondary, rtol=1e-12)
    trace = np.trace(cov[:, :-1], axis1=2, axis2=3)
    lowest = np.linalg.eigvalsh(cov[:, :-1] - cov[:, 1:])[..., 0]
    assert np.all(lowest >= -1e-12 * trace)
    decades = 0.25 * np.log10(np.linalg.det(cov[:, 0]) / np.linalg.det(cov[:, -1]))
    assert np.median(decades) == pytest.approx(shrink, abs=0.02)


def test_one_observation_shrinks_the_secondary_by_the_published_factors() -> None:
    n = 50_000
    cov = _path_a(np.random.default_rng(4), np.zeros((n, 2, 2)), np.tile(np.eye(2), (n, 1, 1)))
    factor = (cov[:, 1:, 0, 0] / cov[:, :-1, 0, 0]).ravel()
    seen = factor[factor != 1.0]
    low, high = 0.7**4.5, 0.95**4.5
    assert len(seen) / len(factor) == pytest.approx(0.5, abs=0.01)
    assert low * (1 - 1e-12) <= seen.min() <= low * 1.02
    assert high * 0.98 <= seen.max() <= high * (1 + 1e-12)


def test_the_primary_shrinks_by_five_percent_at_every_update() -> None:
    cov = _path_a(np.random.default_rng(4), np.eye(2)[None], np.zeros((1, 2, 2)))
    np.testing.assert_allclose(cov[0, :, 0, 0], 0.95 ** np.arange(9))
