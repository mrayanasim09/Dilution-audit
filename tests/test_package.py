import math

import dilution_audit
from dilution_audit.constants import MU_EARTH, R_EARTH


def test_version_is_set() -> None:
    assert isinstance(dilution_audit.__version__, str)
    assert dilution_audit.__version__


def test_circular_period_500km_is_about_94_6_minutes() -> None:
    # Sanity check on units: a 500 km circular orbit has a period of roughly 94.6 min.
    r = R_EARTH + 500.0
    period_min = 2 * math.pi * math.sqrt(r**3 / MU_EARTH) / 60
    assert 94.0 < period_min < 95.0
