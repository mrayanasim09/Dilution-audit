"""Gate G1: reproduce NASA CARA's 2D Pc (Foster) unit-test values.

Fixture: tests/data/cara_pc2d_cases.json, built by scripts/build_cara_fixtures.py
from nasa/CARA_Analysis_Tools (Pc2D_Foster_UnitTest.m and the Alfano 2009 test cases).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from dilution_audit.pc import dilution_coordinate, encounter_plane, pc2d, pc_circle

FIXTURE = json.loads((Path(__file__).parent / "data" / "cara_pc2d_cases.json").read_text())
RTOL = FIXTURE["relative_tolerance"]


@pytest.mark.parametrize("case", FIXTURE["alfano"], ids=lambda c: c["name"])
def test_alfano_2009_cases(case: dict) -> None:
    pc = pc2d(
        np.array(case["r1"]),
        np.array(case["v1"]),
        np.array(case["cov1"]),
        np.array(case["r2"]),
        np.array(case["v2"]),
        np.array(case["cov2"]),
        hbr=case["hbr"],
    )
    assert pc == pytest.approx(case["expected_pc"], rel=RTOL)


@pytest.mark.parametrize("shape", ["circle", "square", "square_equal_area"])
def test_omitron_case(shape: str) -> None:
    c = FIXTURE["omitron"]
    pc = pc2d(
        np.array(c["r1"]),
        np.array(c["v1"]),
        np.array(c["cov1"]),
        np.array(c["r2"]),
        np.array(c["v2"]),
        np.array(c["cov2"]),
        hbr=c["hbr"],
        shape=shape,
    )
    assert pc == pytest.approx(c["expected_pc"][shape], rel=RTOL)


def test_non_positive_definite_case_is_remediated() -> None:
    c = FIXTURE["non_pd"]
    args = [np.array(c[k]) for k in ("r1", "v1", "cov1", "r2", "v2", "cov2")]
    with pytest.raises(ValueError, match="positive definite"):
        pc_circle(*encounter_plane(*args), c["hbr"])
    assert pc2d(*args, hbr=c["hbr"]) == pytest.approx(c["expected_pc"], abs=c["absolute_tolerance"])
    assert np.isfinite(dilution_coordinate(*encounter_plane(*args), c["hbr"]))


def test_invalid_shape_raises() -> None:
    c = FIXTURE["omitron"]
    args = [np.array(c[k]) for k in ("r1", "v1", "cov1", "r2", "v2", "cov2")]
    with pytest.raises(ValueError, match="shape"):
        pc2d(*args, hbr=c["hbr"], shape="ellipse")
