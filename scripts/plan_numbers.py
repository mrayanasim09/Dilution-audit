"""Numbers quoted in prereg/HYPOTHESES.md. NOT a study result.

Prints (1) the chance of each H1 verdict for a given true Q, if the 95% interval of Q has an average
half-width of 2% in both generators; (2) the median shrink of the combined covariance in G-A and
G-B with the two axes drawn separately and jointly; (3) the share of burns that come from events
outside the population. (3) runs rules, but prints no fuel or risk.
Units: metres and hours, as in feasibility.py.

Usage: python scripts/plan_numbers.py    (about 20 seconds)
"""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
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


def burns_outside(job, n=200_000):
    """Shares of burns from events below the 1e-7 floor, and from events outside the region of
    section 8, for policies that see sigma x scale. A threshold of 0 stands for the extreme
    case of an MDP: it burns whenever the reported Pc is above the lowest burn goal."""
    name, radius, scale, seed = job
    path = {"G-A": f.path_a, "G-B": f.path_b}[name]
    rng = np.random.default_rng(seed)
    hbr = np.full(n, radius) if radius else rng.uniform(5, 10, n) + rng.uniform(5, 10, n)
    cov = path(rng, *joint_start(rng, n))

    def at_72h(c):
        """Covariance of the Pc formula, and the largest Pc, at sigma x c."""
        g = c**2 * cov[:, 0] + (hbr**2 / 4)[:, None, None] * np.eye(2)
        return g, hbr**2 / (2 * np.sqrt(np.linalg.det(g)))

    keep = at_72h(1)[1] > f.FLOOR
    cov, hbr, n = cov[keep], hbr[keep], keep.sum()
    reach = max(scale, 4)
    (true, peak), (wide, peak_wide) = at_72h(1), at_72h(reach)
    # Uniform draws in an ellipse that holds the region with a margin: 1e-8 instead of 1e-6.
    floor_size = 2 * np.log(peak / f.FLOOR)
    size = 2 * np.log(np.maximum(peak_wide / 1e-8, 1)) + floor_size
    angle = rng.uniform(0, 2 * np.pi, n)
    unit = np.sqrt(size * rng.random(n))[:, None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    first = np.einsum("nij,nj->ni", np.linalg.cholesky(wide), unit)
    weight = size / floor_size * np.sqrt(np.linalg.det(wide) / np.linalg.det(true))

    def pc(g, largest):
        return largest * np.exp(-np.einsum("ni,nij,nj->n", first, np.linalg.inv(g), first) / 2)

    below = pc(true, peak) < f.FLOOR
    assert abs((weight * ~below).mean() - 1) < 0.05  # the weights give the floor its own area
    outside = below & (pc(wide, peak_wide) < 1e-6)
    q = f.observe(f.follow(rng, first, cov), cov, hbr, scale)
    rows = []
    for cutoff, threshold in itertools.product((72, 24), (1e-5, 1e-4, 0)):
        burns = f.may_burn(q, cutoff, threshold).any(1) * weight
        rows.append([burns[x].sum() / burns.sum() for x in (below, outside)])
    return rows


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

    print("% of burns from events below the floor / outside the region of section 8,")
    print("for thresholds 1e-5, 1e-4 and 0, from 72 h | from 24 h")
    cases = itertools.product(("G-A", "G-B"), (None, 5.6), (0.5, 1, 2, 4, 8))
    jobs = [(*case, 8161 + i) for i, case in enumerate(cases)]
    with ProcessPoolExecutor(4) as pool:
        for (name, radius, scale, _), rows in zip(jobs, pool.map(burns_outside, jobs), strict=True):
            cells = [f"{100 * a:.1f}/{100 * b:.2f}" for a, b in rows]
            label = f"{name} radius {radius or '10-20'} m, sigma x{scale}"
            print(f"  {label}: {' '.join(cells[:3])} | {' '.join(cells[3:])}")


if __name__ == "__main__":
    main()
