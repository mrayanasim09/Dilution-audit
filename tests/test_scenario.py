"""The simulator: covariance paths, the region of first misses, and the public classes."""

from collections.abc import Callable
from dataclasses import fields

import numpy as np
import pytest
from scipy.stats import spearmanr

from dilution_audit import Events, Observed, simulate
from dilution_audit.scenario import (
    _first_miss,
    _half_axes,
    _path_a,
    _path_b,
    _region,
    _root,
    _start,
)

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


# ---------------------------------------------------------------- the region

# Hand example: radius 15 m, sigma 1,000 m by 50 m.
VARIANCE, HBR = np.array([[1.0, 0.0025]]), np.array([0.015])


def _starts(seed: int, n: int) -> tuple[np.random.Generator, np.ndarray, np.ndarray]:
    """Starts that can reach the floor, as in ``simulate``."""
    rng = np.random.default_rng(seed)
    hbr = rng.uniform(0.005, 0.010, n) + rng.uniform(0.005, 0.010, n)
    variance = np.diagonal(sum(_start(rng, n)), axis1=1, axis2=2)
    keep = _half_axes(variance, hbr, 1.0, 1e-7)[:, 0] > 0.0
    return rng, variance[keep], hbr[keep]


def test_hand_example() -> None:
    assert _half_axes(VARIANCE, HBR, 1.0, 1e-7)[0, 0] == pytest.approx(4.4745, abs=1e-3)
    assert _half_axes(VARIANCE, HBR, 4.0, 1e-6)[0, 0] == pytest.approx(12.580, abs=1e-3)
    assert _region(VARIANCE, HBR, 4.0)[0, 0] == pytest.approx(12.580, abs=1e-3)
    # So a miss of 8 km is outside the region at reach 1 and inside it at reach 4.
    assert _region(VARIANCE, HBR, 1.0)[0, 0] < 8.0 < _region(VARIANCE, HBR, 4.0)[0, 0]


def test_the_region_holds_every_inflation_up_to_reach() -> None:
    _, variance, hbr = _starts(5, 20_000)
    floor = _half_axes(variance, hbr, 1.0, 1e-7)
    four, eight = _region(variance, hbr, 4.0), _region(variance, hbr, 8.0)
    assert np.all(four >= floor)
    assert np.all(eight >= four)
    for c in (1.0, 2**0.5, 2.0, 2**1.5, 4.0):
        assert np.all(four >= _half_axes(variance, hbr, c, 1e-6) * (1 - 1e-12))
    assert np.all(_region(variance, hbr, 3.3) >= _half_axes(variance, hbr, 3.3, 1e-6))


@pytest.mark.parametrize("reach", [1.0, 4.0, 8.0])
def test_weights_give_the_floor_its_own_area(reach: float) -> None:
    rng, variance, hbr = _starts(6, 200_000)
    miss, weight = _first_miss(rng, variance, hbr, reach)
    inside = ((miss / _half_axes(variance, hbr, 1.0, 1e-7)) ** 2).sum(1) <= 1.0
    x = weight * inside
    assert abs(x.mean() - 1.0) <= 4 * x.std() / np.sqrt(len(x)) + 1e-12


def test_weights_give_the_right_area_outside() -> None:
    n = 400_000
    variance, hbr = np.repeat(VARIANCE, n, 0), np.repeat(HBR, n)
    miss, weight = _first_miss(np.random.default_rng(7), variance, hbr, 4.0)
    region, floor = _region(VARIANCE, HBR, 4.0)[0], _half_axes(VARIANCE, HBR, 1.0, 1e-7)[0]
    assert abs(weight.mean() - region.prod() / floor.prod()) <= 4 * weight.std() / np.sqrt(n)
    assert np.all(((miss / region) ** 2).sum(1) <= 1 + 1e-12)
    # Uniform in the region: the weighted mean of (x / half-axis)^2 is 1/4 on both axes.
    spread = weight[:, None] * (miss / region) ** 2 / weight.mean()
    assert np.all(abs(spread.mean(0) - 0.25) <= 5 * spread.std(0) / np.sqrt(n))


# ---------------------------------------------------------------- simulate, Events, Observed


@pytest.fixture(scope="module")
def events() -> Events:
    return simulate("G-B", n=500, seed=3)


@pytest.mark.parametrize("generator", ["G-A", "G-B"])
def test_shapes_and_repeatability(generator: str) -> None:
    n = 1_000
    one, two = simulate(generator, n, seed=3), simulate(generator, n, seed=3)
    shapes = {
        "hours": (9,),
        "hbr": (n,),
        "weight": (n,),
        "estimate": (n, 9, 2),
        "true_cov": (n, 9, 2, 2),
        "true_miss": (n, 2),
    }
    assert {f.name for f in fields(one)} == {*shapes, "reach"}
    assert (one.reach, simulate(generator, 10, seed=3, reach=8).reach) == (4.0, 8)
    for name, shape in shapes.items():
        assert getattr(one, name).shape == shape
        assert np.isfinite(getattr(one, name)).all()
        np.testing.assert_array_equal(getattr(one, name), getattr(two, name))
    assert simulate(generator, 1, seed=3).true_miss.shape == (1, 2)


def test_neighbouring_seeds_share_no_event() -> None:
    one, two = simulate("G-A", 1_000, seed=1), simulate("G-A", 1_000, seed=2)
    assert not np.isin(one.hbr, two.hbr).any()


def test_the_arguments_are_used() -> None:
    a, b = simulate("G-A", 20_000, seed=1), simulate("G-B", 20_000, seed=1)
    assert np.all(a.true_cov[..., 0, 1] == 0.0)
    assert np.all(b.true_cov[:, 0, 0, 1] == 0.0)
    assert np.any(b.true_cov[:, 1:, 0, 1] != 0.0)
    assert simulate("G-A", 20_000, seed=1, reach=8).weight.mean() > a.weight.mean()
    assert simulate("G-A", 20_000, seed=1, reach=1).weight.mean() == pytest.approx(1.0, abs=1e-9)
    assert 0.010 <= a.hbr.min() < 0.011
    assert 0.019 < a.hbr.max() <= 0.020


def test_observed_has_no_true_value(events: Events) -> None:
    assert {f.name for f in fields(Observed)} == {"hours", "hbr", "miss", "cov"}
    for k in (0.5, 1.0, (2.0, 1.0)):
        seen = events.observed(k)
        np.testing.assert_array_equal(seen.miss, events.estimate)
        np.testing.assert_array_equal(seen.hbr, events.hbr)
        np.testing.assert_array_equal(seen.hours, events.hours)
    np.testing.assert_allclose(events.observed(0.5).cov, 0.25 * events.true_cov, rtol=1e-15)
    np.testing.assert_allclose(
        events.observed((2.0, 1.0)).cov[..., 0, 0], 4.0 * events.true_cov[..., 0, 0], rtol=1e-15
    )


def test_until(events: Events) -> None:
    seen = events.observed()
    now = seen.until(24)
    np.testing.assert_array_equal(now.hours, [72, 64, 56, 48, 40, 32, 24])
    np.testing.assert_array_equal(now.miss, events.estimate[:, :7])
    np.testing.assert_array_equal(now.cov, events.true_cov[:, :7])
    np.testing.assert_array_equal(seen.until(20).hours, now.hours)
    assert len(seen.until(8).hours) == 9
    assert now.miss.base is None  # a view would still hold the later updates
    for hours in (80.0, np.nan):
        with pytest.raises(ValueError, match="no update"):
            seen.until(hours)


def test_observed_is_read_only(events: Events) -> None:
    seen = events.observed()
    for view in (seen, seen.until(24)):
        for name in ("hours", "hbr", "miss", "cov"):
            with pytest.raises(ValueError, match="read-only"):
                getattr(view, name)[0] = 0.0
            for f in fields(events):
                assert not np.shares_memory(getattr(view, name), getattr(events, f.name))


def test_mean() -> None:
    two = Events(
        hours=np.array([72.0]),
        hbr=np.ones(2),
        weight=np.array([1.0, 3.0]),
        estimate=np.zeros((2, 1, 2)),
        true_cov=np.tile(np.eye(2), (2, 1, 1, 1)),
        true_miss=np.zeros((2, 2)),
        reach=4.0,
    )
    assert two.mean([2.0, 4.0]) == 7.0
    assert two.mean(np.array([False, True])) == 1.5
    for bad in ([1.0, 2.0, 3.0], np.ones((2, 2)), 1.0, [1.0, np.nan]):
        with pytest.raises(ValueError, match="one finite value per event"):
            two.mean(bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"generator": "G-C"},
        {"n": 0},
        {"reach": 0.5},
        {"reach": np.nan},
        {"reach": np.inf},
        {"radius": (0.010, 0.005)},
        {"radius": (0.0, 0.010)},
        {"radius": (0.005, np.nan)},
        {"radius": (1e-9, 1e-9)},  # too small for any covariance to reach the floor
    ],
)
def test_bad_arguments_raise(bad: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(bad))):
        simulate(**({"generator": "G-A", "n": 10, "seed": 1} | bad))


def test_fixed_radius_draws_unreachable_starts_again() -> None:
    small = simulate("G-A", 10_000, seed=1, radius=(0.0028, 0.0028))
    np.testing.assert_allclose(small.hbr, 0.0056)
    variance = np.diagonal(small.true_cov[:, 0], axis1=1, axis2=2)
    assert np.all(_half_axes(variance, small.hbr, 1.0, 1e-7) > 0.0)
