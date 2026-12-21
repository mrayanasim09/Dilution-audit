"""Gate G3 (Monte Carlo vs analytic Pc) and mathematical properties of the Pc routines."""

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import ndtr

from dilution_audit.pc import (
    dilution_coordinate,
    max_pc_over_scale,
    pc2d,
    pc_2d_plane,
    pc_circle,
    pc_monte_carlo,
)

# ---------------------------------------------------------------- G3


@pytest.mark.parametrize(
    ("miss", "cov", "hbr"),
    [
        ((10.0, 5.0), ((100.0, 30.0), (30.0, 50.0)), 8.0),  # Pc ~ 0.2
        ((40.0, -10.0), ((400.0, 0.0), (0.0, 100.0)), 10.0),  # Pc ~ 0.05
        ((150.0, 0.0), ((2500.0, -800.0), (-800.0, 900.0)), 20.0),  # Pc ~ 0.01
    ],
)
def test_monte_carlo_agrees_with_analytic_within_3se(
    miss: tuple[float, float], cov: tuple[tuple[float, float], ...], hbr: float
) -> None:
    m, c = np.array(miss), np.array(cov)
    exact = pc_circle(m, c, hbr)
    est, se = pc_monte_carlo(m, c, hbr, n_samples=400_000, rng=np.random.default_rng(12345))
    assert abs(est - exact) <= 3 * se, (est, exact, se)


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


def test_dilution_sign() -> None:
    m, r = np.array([300.0, 0.0]), 5.0
    base = _cov(40.0, 25.0, 0.0)
    alpha_star, _ = max_pc_over_scale(m, base, r)
    # Covariance 10x larger (variance) than the Pc-maximising one -> diluted (s > 0).
    s_big = dilution_coordinate(m, base * alpha_star * 10, r)
    s_small = dilution_coordinate(m, base * alpha_star / 10, r)
    assert s_big == pytest.approx(0.5, abs=1e-3)
    assert s_small == pytest.approx(-0.5, abs=1e-3)
