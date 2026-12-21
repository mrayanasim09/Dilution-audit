"""Build the G1 test fixture from NASA CARA's Alfano (2009) test-case spreadsheets.

Source: https://github.com/nasa/CARA_Analysis_Tools
  - DataFiles/AlfanoInputData/Alfano_2009_Test_Cases/Case<N> data at TCA.xls
  - Cell layout from DistributedMatlab/ProbabilityOfCollision/Utils/get_alfano_test_case.m
    (1-based rows: R1 row 5, V1 row 9, P1 rows 13-18, R2 row 23, V2 row 27, P2 rows 31-36)
  - Expected 2D Pc and HBR from
    DistributedMatlab/ProbabilityOfCollision/UnitTests/Pc2D_Foster_UnitTest.m
  - Non-positive-definite case: DataFiles/SampleCDMs/OmitronTestCase_Test07_NonPDCovariance.cdm

Usage (requires `xlrd`, not a package dependency):
    python scripts/build_cara_fixtures.py <dir with .xls and .cdm files> <out.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xlrd

# From Pc2D_Foster_UnitTest.m (AlfanoHBR, AlfanoExpSolution), cases 1-11, RelTol 1e-3.
ALFANO_HBR = [15, 4, 15, 15, 10, 10, 10, 4, 6, 6, 4]
ALFANO_EXPECTED_PC = [
    1.46749549e-01,
    6.22226700e-03,
    1.00351176e-01,
    4.93234060e-02,
    4.44873860e-02,
    4.33545500e-03,
    1.58147000e-04,
    3.69480080e-02,
    2.90146291e-01,
    2.90146291e-01,
    2.67202600e-03,
]


def _row(sheet: xlrd.sheet.Sheet, row_1based: int, ncols: int) -> list[float]:
    return [float(sheet.cell_value(row_1based - 1, c)) for c in range(ncols)]


def read_case(path: Path) -> dict[str, list[float] | list[list[float]]]:
    sheet = xlrd.open_workbook(str(path)).sheet_by_index(0)
    return {
        "r1": _row(sheet, 5, 3),
        "v1": _row(sheet, 9, 3),
        "cov1": [_row(sheet, r, 6) for r in range(13, 19)],
        "r2": _row(sheet, 23, 3),
        "v2": _row(sheet, 27, 3),
        "cov2": [_row(sheet, r, 6) for r in range(31, 37)],
    }


def read_cdm(path: Path) -> dict[str, list[float] | list[list[float]]]:
    """Positions, velocities (m, m/s) and inertial position covariances (m^2) from a CDM."""
    objects: list[dict[str, str]] = []
    for line in path.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "OBJECT":
            objects.append({})
        if objects and value:
            objects[-1][key.strip()] = value.split("[")[0].strip()
    case: dict[str, list[float] | list[list[float]]] = {}
    for i, obj in enumerate(objects, start=1):
        r = np.array([float(obj[k]) for k in ("X", "Y", "Z")]) * 1e3
        v = np.array([float(obj[k]) for k in ("X_DOT", "Y_DOT", "Z_DOT")]) * 1e3
        rr, rt, tt, rn, tn, nn = (
            float(obj[k]) for k in ("CR_R", "CT_R", "CT_T", "CN_R", "CN_T", "CN_N")
        )
        rtn = np.array([[rr, rt, rn], [rt, tt, tn], [rn, tn, nn]])
        r_hat, n_hat = r / np.linalg.norm(r), np.cross(r, v) / np.linalg.norm(np.cross(r, v))
        axes = np.vstack([r_hat, np.cross(n_hat, r_hat), n_hat])
        case |= {
            f"r{i}": r.tolist(),
            f"v{i}": v.tolist(),
            f"cov{i}": (axes.T @ rtn @ axes).tolist(),
        }
    return case


def main(src_dir: str, out_path: str) -> None:
    cases = []
    for i, (hbr, pc) in enumerate(zip(ALFANO_HBR, ALFANO_EXPECTED_PC, strict=True), start=1):
        case = read_case(Path(src_dir) / f"Case{i} data at TCA.xls")
        cases.append({"name": f"alfano2009_case{i:02d}", "hbr": hbr, "expected_pc": pc, **case})

    # Omitron test case, values copied from Pc2D_Foster_UnitTest.m (km, km^2, HBR in km).
    omitron = {
        "name": "omitron_case01",
        "r1": [378.39559, 4305.721887, 5752.767554],
        "v1": [2.360800244, 5.580331936, -4.322349039],
        "cov1": [
            [44.5757544811362, 81.6751751052616, -67.8687662707124],
            [81.6751751052616, 158.453402956163, -128.616921644857],
            [-67.8687662707124, -128.616921644858, 105.490542562701],
        ],
        "r2": [374.5180598, 4307.560983, 5751.130418],
        "v2": [-5.388125081, -3.946827739, 3.322820358],
        "cov2": [
            [2.31067077720423, 1.69905293875632, -1.4170164577661],
            [1.69905293875632, 1.24957388457206, -1.04174164279599],
            [-1.4170164577661, -1.04174164279599, 0.869260558223714],
        ],
        "hbr": 0.020,
        "expected_pc": {
            "circle": 2.70601573490125e-05,
            "square": 3.44534649703584e-05,
            "square_equal_area": 2.70601573490111e-05,
        },
    }

    # testNonPositiveDefinite in Pc2D_Foster_UnitTest.m: HBR 20 m, expected Pc 0 (AbsTol 1e-10).
    non_pd = {
        "name": "omitron_test07_non_pd",
        "hbr": 20,
        "expected_pc": 0.0,
        "absolute_tolerance": 1e-10,
        **read_cdm(Path(src_dir) / "OmitronTestCase_Test07_NonPDCovariance.cdm"),
    }

    fixture = {
        "source": "https://github.com/nasa/CARA_Analysis_Tools (NASA Open Source Agreement); "
        "Pc2D_Foster_UnitTest.m, DataFiles/AlfanoInputData/Alfano_2009_Test_Cases and "
        "DataFiles/SampleCDMs/OmitronTestCase_Test07_NonPDCovariance.cdm",
        "relative_tolerance": 1e-3,
        "alfano_units": "m, m/s, m^2 (HBR in m)",
        "omitron": omitron,
        "non_pd": non_pd,
        "alfano": cases,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(fixture, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
