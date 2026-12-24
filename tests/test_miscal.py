"""The scale that makes a covariance wrong on purpose."""

import numpy as np
import pytest

from dilution_audit.miscal import scale
from dilution_audit.pc import dilution_coordinate

C = np.array([[4.0, 0.6], [0.6, 1.0]])


def test_scale_one_changes_nothing() -> None:
    np.testing.assert_array_equal(scale(C, 1.0), C)


def test_scale_acts_on_sigma() -> None:
    np.testing.assert_allclose(scale(C, 0.5), 0.25 * C)


def test_one_axis_changes_only_the_named_axis() -> None:
    np.testing.assert_allclose(scale(C, (2.0, 1.0)), [[16.0, 1.2], [1.2, 1.0]])
    np.testing.assert_allclose(scale(C, (1.0, 2.0)), [[4.0, 1.2], [1.2, 4.0]])


def test_dilution_coordinate_moves_by_log10_k() -> None:
    before = dilution_coordinate([5.0, 1.0], C, 0.01)
    after = dilution_coordinate([5.0, 1.0], scale(C, 0.5), 0.01)
    assert after - before == pytest.approx(np.log10(0.5), abs=1e-6)


@pytest.mark.parametrize("k", [0.0, -1.0, np.nan, np.inf, (1.0, 0.0), (1.0, 1.0, 1.0)])
def test_bad_k_raises(k: float | tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="k must"):
        scale(C, k)


@pytest.mark.parametrize(
    "cov",
    [
        [[1.0, 2.0], [2.0, 1.0]],
        [[1.0, 0.5], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, 0.0]],
        [[1.0, 0.0], [0.0, np.nan]],
        np.eye(3),
    ],
)
def test_bad_covariance_raises(cov: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="cov"):
        scale(cov, 0.5)


def test_many_covariances() -> None:
    many = C * np.arange(1.0, 28.0).reshape(3, 9, 1, 1)
    out = scale(many, (0.5, 2.0))
    assert out.shape == (3, 9, 2, 2)
    np.testing.assert_array_equal(out[2, 4], scale(many[2, 4], (0.5, 2.0)))
