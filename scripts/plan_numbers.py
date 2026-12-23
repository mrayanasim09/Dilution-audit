"""Two numbers quoted in prereg/HYPOTHESES.md. No policy is run. NOT a study result.

Prints (1) the chance of each H1 verdict for a given true Q, if the 95% interval of Q has an average
half-width of 2% in both generators; (2) the median shrink of the combined covariance in G-A and
G-B with the two axes drawn separately and jointly.
Units: metres and hours, as in feasibility.py.

Usage: python scripts/plan_numbers.py    (about 5 seconds)
"""

from __future__ import annotations

from math import gamma, sqrt

import feasibility as f
import numpy as np
from scipy.stats import norm, t

PAIRS, HALF_WIDTH, MARGIN = 10, 0.02, np.log(1.05)


def verdicts(q, rng, repeats=200_000):
    """Shares of supported and refuted: support needs both generators, refutation needs one."""
    factor = t.ppf(0.975, PAIRS - 1) / sqrt(PAIRS)
    # The mean of a sample SD is c4 times the true SD.
    c4 = sqrt(2 / (PAIRS - 1)) * gamma(PAIRS / 2) / gamma((PAIRS - 1) / 2)
    noise = rng.standard_normal((repeats, 2, PAIRS)) * HALF_WIDTH / factor / c4
    mean, half = np.log(q) + noise.mean(2), factor * noise.std(2, ddof=1)
    return (mean + half <= MARGIN).all(1).mean(), (mean - half > MARGIN).any(1).mean()


def joint_start(rng, n, correlation=-0.66):
    z = rng.multivariate_normal([0, 0], [[1, correlation], [correlation, 1]], n)
    long, ratio = (
        a * (b / a) ** norm.cdf(z[:, i]) for i, (a, b) in enumerate(((370, 75_000), (0.0017, 0.19)))
    )
    secondary = np.zeros((n, 2, 2))
    secondary[:, 0, 0], secondary[:, 1, 1] = long**2, (long * ratio) ** 2
    return f.log_uniform(rng, 5, 48, n)[:, None, None] ** 2 * np.eye(2), secondary


def main() -> None:
    rng = np.random.default_rng(1)
    print("true Q: supported / refuted / inconclusive")
    for q in (1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08):
        yes, no = verdicts(q, rng)
        print(f"  {q:.2f}: {yes:.1%} / {no:.1%} / {1 - yes - no:.1%}")
    print("median shrink from 72 h to 8 h, decades of sigma")
    for label, start in (("separate", f.start), ("joint", joint_start)):
        for name, path in (("G-A", f.path_a), ("G-B", f.path_b)):
            det = np.linalg.det(path(rng, *start(rng, 200_000)))
            print(
                f"  {label} draw, {name}: {np.median(0.25 * np.log10(det[:, 0] / det[:, -1])):.3f}"
            )


if __name__ == "__main__":
    main()
