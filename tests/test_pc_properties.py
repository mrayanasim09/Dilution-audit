"""Gate G3 (Monte Carlo vs analytic Pc) and mathematical properties of the Pc routines."""

import itertools
import tracemalloc
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import ndtr
from scipy.stats import ncx2

from dilution_audit.pc import (
    dilution_coordinate,
    dilution_coordinate_many,
    max_pc_over_scale,
    max_pc_over_scale_many,
    pc2d,
    pc_2d_plane,
    pc_circle,
    pc_circle_many,
    pc_monte_carlo,
)

# ---------------------------------------------------------------- G3


@pytest.mark.parametrize(
    ("miss", "cov", "hbr", "n"),
    [
        ((10.0, 5.0), ((100.0, 30.0), (30.0, 50.0)), 8.0, 400_000),  # Pc ~ 0.2
        ((40.0, -10.0), ((400.0, 0.0), (0.0, 100.0)), 10.0, 400_000),  # Pc ~ 0.05
        ((150.0, 0.0), ((2500.0, -800.0), (-800.0, 900.0)), 20.0, 400_000),  # Pc ~ 0.01
        # Median ESA Kelvins shape: sigma 5.3 km by 0.11 km. Pc ~ 1e-4.
        ((3000.0, 90.0), ((28.1e6, 0.0), (0.0, 12100.0)), 15.0, 8_000_000),
        # Not positive definite by rounding, so clipped. Pc ~ 0.5
        ((1.0, 1.0), ((100.0 - 1e-9, 100.0), (100.0, 100.0 - 1e-9)), 10.0, 400_000),
    ],
)
def test_monte_carlo_agrees_with_analytic_within_3se(
    miss: tuple[float, float], cov: tuple[tuple[float, float], ...], hbr: float, n: int
) -> None:
    m, c = np.array(miss), np.array(cov)
    exact = pc_2d_plane(m, c, hbr)
    est, se = pc_monte_carlo(m, c, hbr, n_samples=n, rng=np.random.default_rng(12345))
    assert se == pytest.approx(np.sqrt(exact * (1 - exact) / n), rel=0.1)
    assert abs(est - exact) <= 3 * se, (est, exact, se)


@pytest.mark.parametrize(("n", "chunk"), [(0, 10), (-5, 10), (10, 0)])
def test_monte_carlo_needs_samples(n: int, chunk: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        pc_monte_carlo([5.0, 0.0], np.eye(2), 3.0, n, np.random.default_rng(0), chunk)


def test_monte_carlo_is_reproducible_from_seed() -> None:
    m, c = np.array([5.0, 0.0]), np.eye(2) * 25.0
    a = pc_monte_carlo(m, c, 3.0, n_samples=10_000, rng=np.random.default_rng(7))
    b = pc_monte_carlo(m, c, 3.0, n_samples=10_000, rng=np.random.default_rng(7))
    assert a == b


# ---------------------------------------------------------------- properties

pos = st.floats(min_value=1.0, max_value=1e4)
angle = st.floats(min_value=0.0, max_value=2 * np.pi)


def _cov(sx: float, sy: float, theta: float) -> np.ndarray:
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return rot @ np.diag([sx**2, sy**2]) @ rot.T


@settings(max_examples=60, deadline=None)
@given(sx=pos, sy=pos, theta=angle, mx=st.floats(-1e4, 1e4), hbr=st.floats(0.5, 50.0))
def test_pc_is_a_probability(sx: float, sy: float, theta: float, mx: float, hbr: float) -> None:
    pc = pc_circle(np.array([mx, 0.0]), _cov(sx, sy, theta), hbr)
    assert 0.0 <= pc <= 1.0


@settings(max_examples=40, deadline=None)
@given(sx=pos, sy=pos, theta=angle, phi=angle, mx=st.floats(-500, 500), hbr=st.floats(1.0, 30.0))
def test_pc_invariant_under_rotation_of_the_plane(
    sx: float, sy: float, theta: float, phi: float, mx: float, hbr: float
) -> None:
    m, c = np.array([mx, 0.3 * mx]), _cov(sx, sy, theta)
    rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    a = pc_circle(m, c, hbr)
    b = pc_circle(rot @ m, rot @ c @ rot.T, hbr)
    assert b == pytest.approx(a, rel=1e-6, abs=1e-14)


def test_pc_increases_with_hbr() -> None:
    m, c = np.array([50.0, 10.0]), _cov(30.0, 10.0, 0.4)
    pcs = [pc_circle(m, c, r) for r in (1.0, 5.0, 10.0, 20.0)]
    assert all(a < b for a, b in itertools.pairwise(pcs))


def test_small_hbr_limit_matches_closed_form() -> None:
    # For HBR << sigma: Pc ~ HBR^2 / (2 sqrt(det C)) * exp(-d^2 / 2).
    m, c, r = np.array([30.0, -20.0]), _cov(40.0, 25.0, 0.7), 0.05
    d2 = float(m @ np.linalg.solve(c, m))
    approx = r**2 / (2 * np.sqrt(np.linalg.det(c))) * np.exp(-d2 / 2)
    assert pc_circle(m, c, r) == pytest.approx(approx, rel=1e-4)


@pytest.mark.parametrize("shape", ["circle", "square"])
@pytest.mark.parametrize("mx", [-19.0, -6.0, 0.0, 6.0, 15.0, 19.0])
def test_clipped_covariance_keeps_all_of_the_probability(shape: str, mx: float) -> None:
    # Clipping leaves sigma_x = 1e-4 HBR, so x is effectively fixed at mx and Pc is a 1D normal.
    hbr, my, sy = 20.0, 8.0, 10.0
    half = np.sqrt(hbr**2 - mx**2) if shape == "circle" else hbr
    exact = ndtr((half - my) / sy) - ndtr((-half - my) / sy)
    pc = pc_2d_plane(np.array([mx, my]), np.diag([-1e-6, sy**2]), hbr, shape)
    assert pc == pytest.approx(exact, rel=1e-4)


@pytest.mark.parametrize(
    ("miss", "cov", "hbr", "exact"),
    [
        # Thin tilted ridges that cross only a sliver of the square. Exact values: a 1D normal
        # along the ridge, Phi(-1.95) - Phi(-2.05), and dense quadrature checked by Monte Carlo.
        ([1.0, 40.0], [[0.16000025, 8.0], [8.0, 400.0]], 1.0, 0.00540584),
        (
            [1.2010681060312414, 0.0],
            [[0.04402591643511365, -0.207550762870246], [-0.207550762870246, 0.9784304382204787]],
            1.0,
            0.0129481,
        ),
        (
            [-14.994326185303088, -655.7327618047877],
            [[517.3339926809712, 22739.093172792447], [22739.093172792447, 999482.666007219]],
            10.0,
            0.006436,
        ),
    ],
)
def test_square_catches_thin_tilted_ridges(
    miss: list[float], cov: list[list[float]], hbr: float, exact: float
) -> None:
    assert pc_2d_plane(miss, cov, hbr, "square") == pytest.approx(exact, rel=1e-4)


def test_clipping_uses_the_exact_cara_floor() -> None:
    # sigma_max = 5000 km rounds the CARA floor (2 mm) away if the matrix is ever rebuilt.
    hbr, big = 20.0, 5e6
    rot = np.array([[0.8, -0.6], [0.6, 0.8]])
    cov = rot @ np.diag([-1.0, big**2]) @ rot.T
    for offset, half in ((19.9, np.sqrt(hbr**2 - 19.9**2)), (20.1, 0.0)):
        exact = 2 * half / (big * np.sqrt(2 * np.pi))
        assert pc_2d_plane(rot @ [offset, 0.0], cov, hbr) == pytest.approx(
            exact, rel=1e-4, abs=1e-20
        )


@pytest.mark.parametrize("seconds_from_tca", [0.0, 10.0, 600.0])
def test_direct_hit_does_not_depend_on_being_exactly_at_tca(seconds_from_tca: float) -> None:
    x, cov = np.array([7e6, 0.0, 0.0]), np.eye(3) * 50.0
    v1, v2 = np.array([100.3, 7500.1, 0.0]), np.array([0.0, -2100.7, 7100.3])
    t = seconds_from_tca
    pc = pc2d(x + t * v1, v1, cov, x + t * v2, v2, cov, 20.0)
    assert pc == pytest.approx(1 - np.exp(-2), rel=1e-6)


@pytest.mark.parametrize(
    ("miss", "cov", "hbr"),
    [
        ([np.nan, 0.0], [[1.0, 0.0], [0.0, 1.0]], 1.0),
        ([5.0, 0.0], [[1.0, np.nan], [0.0, 1.0]], 1.0),  # eigh reads only the lower triangle
        ([5.0, 0.0], [[1.0, 0.0], [0.0, np.inf]], 1.0),
        ([5.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], np.nan),
        ([5.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], -1.0),
    ],
)
def test_bad_inputs_raise_instead_of_looking_safe(
    miss: list[float], cov: list[list[float]], hbr: float
) -> None:
    for call in (
        lambda: pc_2d_plane(miss, cov, hbr),
        lambda: pc_2d_plane(miss, cov, hbr, "square"),
        lambda: max_pc_over_scale(miss, cov, hbr),
        lambda: pc_monte_carlo(miss, cov, hbr, 10, np.random.default_rng(0)),
    ):
        with pytest.raises(ValueError, match="finite"):
            call()


@pytest.mark.parametrize(
    ("cov", "message"),
    [
        ([[400.0, 390.0], [0.0, 400.0]], "symmetric"),  # only the upper half filled in
        ([[-1e6, 0.0], [0.0, 100.0]], "positive definite"),  # wrong sign, not rounding
    ],
)
def test_wrong_covariances_raise(cov: list[list[float]], message: str) -> None:
    for call in (pc_2d_plane, max_pc_over_scale):
        with pytest.raises(ValueError, match=message):
            call([30.0, 30.0], cov, 10.0)


def test_half_filled_3d_covariance_raises() -> None:
    r, cov = np.array([7e6, 0.0, 0.0]), np.triu(np.full((3, 3), 50.0) + np.eye(3) * 50.0)
    with pytest.raises(ValueError, match="symmetric"):
        pc2d(r, [0, 7500, 0], cov, r + 10.0, [0, 0, 7500], np.eye(3), 20.0)


@pytest.mark.parametrize("wrong", [0, 1])
def test_one_wrong_sign_covariance_raises(wrong: int) -> None:
    # The sum of the two is still positive definite.
    covs = [np.eye(3) * 400.0, np.eye(3) * 400.0]
    covs[wrong] = -0.75 * covs[wrong]
    with pytest.raises(ValueError, match="positive definite"):
        pc2d([60.0, 0, 0], [0, 7500, 0], covs[0], [0, 0, 0], [0, 0, 7500], covs[1], 20.0)


def test_dilution_needs_a_positive_hard_body_radius() -> None:
    with pytest.raises(ValueError, match="hard-body radius"):
        dilution_coordinate([5.0, 3.0], np.eye(2), 0.0)


def test_square_axes_do_not_depend_on_being_exactly_at_tca() -> None:
    v, cov = [0.0, 0.0, 15000.0], np.diag([1e4, 1.0, 1e6])
    at_tca, far = (
        pc2d([0.35355, 0.35355, z], v, cov, [0, 0, 0], [0, 0, 0], np.zeros((3, 3)), 20.0, "square")
        for z in (0.0, 9e7)
    )
    assert far == pytest.approx(at_tca, rel=1e-6)


def test_near_direct_hit_far_from_tca() -> None:
    v = np.array([4100.0, -5200.0, 3300.0])
    miss = np.cross(v, [1.0, 2.0, 3.0])
    miss *= 0.002 / np.linalg.norm(miss)
    cov, zero = np.diag([1.0, 1e4, 1e6]), np.zeros((3, 3))
    at_tca, far = (pc2d(miss + t * v, v, cov, [0] * 3, [0] * 3, zero, 20.0) for t in (0.0, 5000.0))
    assert far == pytest.approx(at_tca, rel=1e-6)


def test_direct_hit_has_a_finite_pc() -> None:
    r, cov, hbr = np.array([7000.0, 0.0, 0.0]), np.eye(3) * 0.01**2, 0.02
    pc = pc2d(r, np.array([0, 7.5, 0]), cov, r, np.array([0, 0, 7.5]), cov, hbr)
    # Combined sigma^2 = 2 * 0.01^2 in every direction: Pc = 1 - exp(-HBR^2 / (2 sigma^2)).
    assert pc == pytest.approx(1 - np.exp(-(hbr**2) / (4 * 0.01**2)), rel=1e-9)


def test_zero_relative_velocity_raises() -> None:
    r, v, cov = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.0]), np.eye(3)
    with pytest.raises(ValueError, match="relative velocity"):
        pc2d(r, v, cov, r + 0.1, v, cov, 0.02)


# ---------------------------------------------------------------- max Pc and dilution


def test_max_pc_scale_matches_small_hbr_closed_form() -> None:
    # For small HBR, Pc(alpha * C) is maximised at alpha* = d^2 / 2.
    m, c, r = np.array([300.0, 100.0]), _cov(40.0, 25.0, 0.3), 0.5
    d2 = float(m @ np.linalg.solve(c, m))
    alpha, pc_max = max_pc_over_scale(m, c, r)
    assert alpha == pytest.approx(d2 / 2, rel=1e-3)
    assert pc_max >= pc_circle(m, c, r)


@pytest.mark.parametrize(
    ("gap", "exact"),
    [(1e-3, 1.0486), (1e-5, 2.0485), (1e-8, 3.5485), (-1e-12, np.inf), (-0.1, np.inf)],
)
def test_dilution_just_outside_the_disc(gap: float, exact: float) -> None:
    # Exact values: the chord across the miss direction integrated in closed form, then maximised.
    angle, hbr = np.linspace(0, 2 * np.pi, 50), 20.0
    miss = hbr * (1 + gap) * np.stack([np.cos(angle), np.sin(angle)], -1)
    s = dilution_coordinate_many(miss, [np.eye(2) * 100.0] * 50, hbr)
    assert s == pytest.approx(np.full(50, exact), abs=1e-4)


def test_dilution_sign() -> None:
    m, r = np.array([300.0, 0.0]), 5.0
    base = _cov(40.0, 25.0, 0.0)
    alpha_star, _ = max_pc_over_scale(m, base, r)
    # Covariance 10x larger (variance) than the Pc-maximising one -> diluted (s > 0).
    s_big = dilution_coordinate(m, base * alpha_star * 10, r)
    s_small = dilution_coordinate(m, base * alpha_star / 10, r)
    assert s_big == pytest.approx(0.5, abs=1e-3)
    assert s_small == pytest.approx(-0.5, abs=1e-3)


def _kelvins_like(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    long = 10 ** rng.uniform(np.log10(370), np.log10(75_000), n)
    short = long * 10 ** rng.uniform(np.log10(0.0017), np.log10(0.19), n)
    cov = np.array([_cov(*x) for x in zip(long, short, rng.uniform(0, np.pi, n), strict=True)])
    cov += np.eye(2) * rng.uniform(5, 48, n)[:, None, None] ** 2
    miss = np.einsum("nij,nj->ni", np.linalg.cholesky(cov), rng.normal(size=(n, 2)) * 1.5)
    miss[::5] *= (rng.uniform(1.0, 1.1, n) * 15.0 / np.linalg.norm(miss, axis=1))[::5, None]
    return miss, cov, rng.uniform(10, 20, n)


def test_many_events_match_one_at_a_time() -> None:
    miss, cov, hbr = _kelvins_like(200)
    # One covariance so thin that it is clipped, with the miss at the edge of the disc.
    miss = np.vstack([miss, [19.999, 1.0]])
    cov, hbr = np.concatenate([cov, [np.diag([1e-6, 100.0])]]), np.append(hbr, 20.0)
    one = [pc_2d_plane(m, c, h) for m, c, h in zip(miss, cov, hbr, strict=True)]
    assert pc_circle_many(miss, cov, hbr) == pytest.approx(one, rel=1e-9)


def test_many_events_are_computed_in_parts() -> None:
    rng = np.random.default_rng(0)
    miss, cov = rng.normal(size=(60_000, 2)), np.tile(np.eye(2), (60_000, 1, 1))
    tracemalloc.start()
    pc = pc_circle_many(miss, cov, 0.1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 2e8  # all at once: 3e8
    some = np.r_[0, 19_999, 20_000, 59_999]
    np.testing.assert_array_equal(pc[some], pc_circle_many(miss[some], cov[some], 0.1))
    assert len(pc_circle_many(miss[:0], cov[:0], 0.1)) == 0


def test_many_events_with_tiny_covariances_match_the_exact_pc() -> None:
    # Round covariance, so the squared miss is noncentral chi-squared. Misses near the disc's edge.
    rng, n, hbr = np.random.default_rng(4), 300, 20.0
    sigma = hbr * 10 ** rng.uniform(-3.5, -1, n)
    dist, angle = hbr + sigma * rng.uniform(-6, 5, n), rng.uniform(0, 2 * np.pi, n)
    miss = np.stack([dist * np.cos(angle), dist * np.sin(angle)], -1)
    exact = ncx2.cdf((hbr / sigma) ** 2, 2, (dist / sigma) ** 2)
    many = pc_circle_many(miss, np.eye(2) * sigma[:, None, None] ** 2, hbr)
    assert many == pytest.approx(exact, rel=1e-7)


def test_far_miss_has_the_same_pc_on_both_sides() -> None:
    miss, cov = [[0.0, 9000.0], [0.0, -9000.0]], np.diag([100.0**2, 1000.0**2])
    one = pc_circle(miss[0], cov, 10.0)
    assert 0.0 < one < 1e-20
    assert pc_circle_many(miss, [cov, cov], 10.0) == pytest.approx([one, one], rel=1e-6, abs=0.0)


def test_one_miss_with_many_covariances() -> None:
    miss, covs = [30.0, 1.0], np.eye(2) * np.array([50.0, 100.0, 200.0])[:, None, None]
    one = [max_pc_over_scale(miss, c, 10.0) for c in covs]
    assert np.transpose(max_pc_over_scale_many([miss], covs, 10.0)) == pytest.approx(np.array(one))


@pytest.mark.parametrize("call", [pc_circle_many, max_pc_over_scale_many, dilution_coordinate_many])
def test_many_events_need_an_event_dimension(call: Callable[..., object]) -> None:
    for miss, cov in (([30.0, 1.0], [np.eye(2)]), ([[30.0, 1.0]], np.eye(2))):
        with pytest.raises(ValueError, match="shape"):
            call(miss, cov, 10.0)


def test_max_pc_is_a_maximum() -> None:
    miss, cov, hbr = _kelvins_like(200)
    alpha, pc_max = max_pc_over_scale_many(miss, cov, hbr)
    inside = np.linalg.norm(miss, axis=1) < hbr
    assert inside.any()
    assert np.all(alpha[inside] == 0.0)
    assert np.all(np.isposinf(dilution_coordinate_many(miss, cov, hbr)[inside]))
    miss, cov, hbr, alpha, pc_max = (x[~inside] for x in (miss, cov, hbr, alpha, pc_max))
    scale = alpha[:, None, None]
    assert pc_circle_many(miss, cov * scale, hbr) == pytest.approx(pc_max, rel=1e-9)
    for factor in (0.01, 0.9, 1.1, 100.0):
        assert np.all(pc_circle_many(miss, cov * scale * factor, hbr) < pc_max)


@pytest.mark.parametrize("k", [0.5, 0.71, 1.0, 1.41, 2.0])
def test_risk_left_after_a_burn_sized_from_a_wrong_covariance(k: float) -> None:
    """Small target: a burn to reported Pc = goal leaves peak * (goal k^2 / peak)^(k^2)."""
    goal, hbr, long, short = 3.2e-6, 15.0, 2000.0, 60.0
    peak = hbr**2 / (2 * long * short)
    miss = k * long * np.sqrt(2 * np.log(peak / k**2 / goal))
    left = pc_circle([miss, 0.0], np.diag([long**2, short**2]), hbr)
    assert left == pytest.approx(peak * (goal * k**2 / peak) ** (k**2), rel=0.02)
