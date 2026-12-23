"""Numbers quoted in prereg/HYPOTHESES.md. NOT a study result.

Prints (1) the chance of each H1 verdict for a given true Q, if the 95% interval of Q has an average
half-width of 2% in both generators; (2) the median shrink of the combined covariance in G-A and
G-B with the two axes drawn separately and jointly; (3) the share of burns that come from events
outside the population, for the most sensitive rules. (3) runs rules, but prints no fuel or risk.
Units: metres and hours, as in feasibility.py.

Usage: python scripts/plan_numbers.py    (about 20 seconds)
"""

from __future__ import annotations

import itertools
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


def burns_outside(path, seed, scale, n=200_000):
    """Share of burns from events outside two 72 h regions, for rules that see sigma x scale:
    Pc >= 1e-7 alone, and that joined with Pc >= 1e-6 at sigma x4 (or x scale, if larger).
    Events are drawn from a region wider than both, and weighted as in section 8 of the plan."""
    rng = np.random.default_rng(seed)
    hbr = rng.uniform(5, 10, n) + rng.uniform(5, 10, n)
    cov = path(rng, *joint_start(rng, n))

    def region(c, pc):
        """Squared radius, in sigmas at 72 h, inside which Pc at sigma x c is at least pc."""
        g = c**2 * cov[:, 0] + (hbr**2 / 4)[:, None, None] * np.eye(2)
        peak = hbr**2 / (2 * np.sqrt(np.linalg.det(g)))
        return 2 * c**2 * np.log(np.maximum(peak / pc, 1))

    keep = region(1, f.FLOOR) > 0
    cov, hbr, n = cov[keep], hbr[keep], keep.sum()
    reach, floor = max(scale, 4), region(1, f.FLOOR)
    chosen, wide = (np.maximum(floor, region(reach, pc)) for pc in (1e-6, 1e-8))
    wide = wide + 20
    d2, angle = wide * rng.random(n), rng.uniform(0, 2 * np.pi, n)
    miss = np.empty((n, len(f.HOURS), 2))
    unit = np.sqrt(d2)[:, None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    miss[:, 0] = np.einsum("nij,nj->ni", np.linalg.cholesky(cov[:, 0]), unit)
    for i in range(len(f.HOURS) - 1):
        miss[:, i + 1] = miss[:, i] + f.step(rng, cov[:, i] - cov[:, i + 1])
    q = f.observe(miss, cov, hbr, scale)
    for cutoff, threshold in itertools.product((72, 24), f.THRESHOLDS[[0, 10]]):
        stop = (q["pc"] >= threshold) & (cutoff >= f.HOURS) & ~q["zero"]
        burns = stop.any(1) * wide / floor
        yield cutoff, threshold, *(burns[d2 > r].sum() / burns.sum() for r in (floor, chosen))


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

    print("share of burns from events outside: Pc >= 1e-7 alone / the region of section 8")
    for name, path, seed in (("G-A", f.path_a, 8121), ("G-B", f.path_b, 8131)):
        for scale in (2, 4, 8):
            for cutoff, threshold, floor, chosen in burns_outside(path, seed + scale, scale):
                rule = f"{name} sigma x{scale} {cutoff} h {threshold:.0e}"
                print(f"  {rule}: {floor:.1%} / {chosen:.2%}")


if __name__ == "__main__":
    main()
