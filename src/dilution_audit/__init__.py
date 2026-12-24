"""dilution-audit: audit collision-avoidance decision policies under covariance miscalibration."""

from dilution_audit.miscal import scale
from dilution_audit.scenario import Events, Observed, simulate

__version__ = "0.0.1.dev0"

__all__ = ["Events", "Observed", "__version__", "scale", "simulate"]
