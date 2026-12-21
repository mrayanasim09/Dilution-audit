"""Gate G2: agreement with two independent implementations (test-only oracles).

- pyrmathconjunction (https://github.com/ricemath/ricemath-conjunction), MIT OR Apache-2.0
- keepout-ca (https://github.com/Kyrtap1309/keepout), MIT

Neither is a runtime dependency; install with ``pip install -e ".[oracle]"``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from dilution_audit.pc import encounter_plane, max_pc_over_scale, pc_2d_plane, pc_circle

FIXTURE = json.loads((Path(__file__).parent / "data" / "cara_pc2d_cases.json").read_text())
CASES = FIXTURE["alfano"]

# Synthetic encounter-plane cases with miss >> HBR (where maximum Pc is defined).
PLANE_CASES = [
    (300.0, 100.0, 1600.0, 200.0, 625.0, 0.5),
    (1200.0, -50.0, 40000.0, -9000.0, 9000.0, 5.0),
    (80.0, 0.0, 100.0, 0.0, 100.0, 1.0),
    (2500.0, 400.0, 250000.0, 60000.0, 90000.0, 10.0),
]


def _arrays(case: dict) -> list[np.ndarray]:
    return [np.array(case[k]) for k in ("r1", "v1", "cov1", "r2", "v2", "cov2")]


# ----------------------------------------------------------------- pyrmathconjunction


def _rmath() -> object:
    return pytest.importorskip("pyrmathconjunction")


def _rmath_cov(m: np.ndarray) -> object:
    rmath = _rmath()
    return rmath.Cov3(m[0, 0], m[0, 1], m[0, 2], m[1, 1], m[1, 2], m[2, 2])


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_pc_matches_pyrmathconjunction(case: dict) -> None:
    rmath = _rmath()
    r1, v1, c1, r2, v2, c2 = _arrays(case)
    enc = rmath.encounter_plane(
        rmath.State(tuple(r1), tuple(v1)),
        rmath.State(tuple(r2), tuple(v2)),
        _rmath_cov(c1),
        _rmath_cov(c2),
    )
    miss, cov = encounter_plane(r1, v1, c1, r2, v2, c2)
    assert abs(enc.xm) == pytest.approx(abs(miss[0]), rel=1e-9)
    assert enc.sxx == pytest.approx(cov[0, 0], rel=1e-9)
    assert enc.szz == pytest.approx(cov[1, 1], rel=1e-9)
    assert pc_2d_plane(miss, cov, case["hbr"]) == pytest.approx(
        rmath.pc_foster(enc, case["hbr"]), rel=1e-6
    )


@pytest.mark.parametrize("plane", PLANE_CASES)
def test_max_pc_matches_pyrmathconjunction_small_radius(plane: tuple[float, ...]) -> None:
    rmath = _rmath()
    xm, zm, sxx, sxz, szz, hbr = plane
    m, c = np.array([xm, zm]), np.array([[sxx, sxz], [sxz, szz]])
    ref = rmath.pc_max_small_radius(rmath.Encounter(xm, zm, sxx, sxz, szz), hbr)
    alpha, pc_max = max_pc_over_scale(m, c, hbr)
    # rmath's k is a standard-deviation scale; ours (alpha) scales variances.
    assert np.sqrt(alpha) == pytest.approx(ref.k, rel=1e-4)
    assert pc_max == pytest.approx(ref.pc, rel=1e-4)
    assert pc_circle(m, c, hbr) == pytest.approx(
        rmath.pc_foster(rmath.Encounter(xm, zm, sxx, sxz, szz), hbr), rel=1e-6
    )


# ----------------------------------------------------------------- keepout-ca


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_pc_and_max_pc_match_keepout(case: dict) -> None:
    keepout = pytest.importorskip("keepout")
    from astropy.time import Time

    r1, v1, c1, r2, v2, c2 = _arrays(case)
    epoch = Time("2020-01-01T00:00:00", scale="utc")

    def obj(name: str, r: np.ndarray, v: np.ndarray, c: np.ndarray) -> object:
        return keepout.ObjectState(
            name,
            keepout.StateVector(epoch, r, v, "GCRF"),
            keepout.make_covariance(c, "GCRF", epoch),
        )

    conj = keepout.Conjunction(obj("1", r1, v1, c1), obj("2", r2, v2, c2), case["hbr"])
    ref = keepout.compute_pc(conj, method="foster").value
    ref_max = keepout.compute_pc(conj, method="dilution")
    miss, cov = encounter_plane(r1, v1, c1, r2, v2, c2)
    assert pc_2d_plane(miss, cov, case["hbr"]) == pytest.approx(ref, rel=1e-5)
    alpha, pc_max = max_pc_over_scale(miss, cov, case["hbr"])
    assert pc_max == pytest.approx(ref_max.value, rel=1e-6)
    assert alpha == pytest.approx(ref_max.details["scale_factor"], rel=1e-3)
