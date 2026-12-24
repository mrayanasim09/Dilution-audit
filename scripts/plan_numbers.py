"""Numbers quoted in prereg/HYPOTHESES.md. NOT a study result.

Prints (1) the chance of each H1 verdict for a given true Q, if the 95% interval of Q has an average
half-width of 2% in both generators; (2) the median shrink of the combined covariance in G-A and
G-B with the two axes drawn separately and jointly; (3) how often an along-track burn moves
the miss mostly in height; (4) how well the moves between CDMs reveal k; (5) the share of burns
that come from events outside the population. (5) runs rules, but prints no fuel or risk.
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


def verdicts(q, rng, half_width=HALF_WIDTH, repeats=200_000):
    """Shares of supported and refuted: support needs both generators, refutation needs one."""
    factor = t.ppf(0.975, PAIRS - 1) / sqrt(PAIRS)
    # The mean of a sample SD is c4 times the true SD.
    c4 = sqrt(2 / (PAIRS - 1)) * gamma(PAIRS / 2) / gamma((PAIRS - 1) / 2)
    noise = rng.standard_normal((repeats, 2, PAIRS)) * half_width / factor / c4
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

    variance = np.diagonal(cov[:, 0], axis1=1, axis2=2)  # the axes are x and z at 72 h
    keep = f.half_axes(variance, hbr, 1, f.FLOOR).all(1)
    cov, hbr, variance, n = cov[keep], hbr[keep], variance[keep], keep.sum()
    floor, reach = f.half_axes(variance, hbr, 1, f.FLOOR), max(scale, 4)
    wide = f.region(variance, hbr, reach, 1e-8)  # a wider ellipse, to see what the region misses
    angle = rng.uniform(0, 2 * np.pi, n)
    first = wide * np.sqrt(rng.random(n))[:, None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    weight = wide.prod(1) / floor.prod(1)

    below = ((first / floor) ** 2).sum(1) > 1
    assert abs((weight * ~below).mean() - 1) < 0.05  # the weights give the floor its own area
    outside = ((first / f.region(variance, hbr, reach)) ** 2).sum(1) > 1
    q = f.observe(f.follow(rng, first, cov), cov, hbr, scale)
    rows = []
    for cutoff, threshold in itertools.product((72, 24), (1e-5, 1e-4, 0)):
        burns = f.may_burn(q, cutoff, threshold).any(1) * weight
        rows.append([burns[x].sum() / burns.sum() for x in (below, outside)])
    return rows


def height_part(path, rng, n=200_000):
    """Share of events where the height part of an along-track burn is larger, in sigmas, than its
    along-track part: at a random moment of the orbit and at the best one. Circular orbit."""
    cov = path(rng, *joint_start(rng, n))
    out = []
    for hours in (24, 8):
        turn = 2 * np.pi * hours * 60 / 98 + rng.uniform(-np.pi, np.pi, n)  # 98 min per orbit
        sigma = np.sqrt(np.diagonal(cov[:, f.HOURS == hours][:, 0], axis1=1, axis2=2))
        along = np.abs(4 * np.sin(turn) - 3 * turn) / sigma[:, 0]
        out += [np.mean(x / sigma[:, 1] > along) for x in (2 * (1 - np.cos(turn)), 4)]
    return out


def tells_k(path, rng, n=60_000):
    """How often the moves between CDMs tell k = 0.5 from k = 1 correctly, by 24 h and by 8 h
    (likelihood ratio, both values equally likely)."""
    cov = path(rng, *joint_start(rng, n))
    vals = np.linalg.eigvalsh(cov[:, :-1] - cov[:, 1:])
    real = vals > 1e-9 * np.trace(cov[:, 0], axis1=1, axis2=2)[:, None, None]
    square = real * rng.standard_normal(vals.shape) ** 2  # moves in units of the true sigma
    out = []
    for hours in (24, 8):
        steps = f.HOURS[1:] >= hours
        q, d = square[:, steps].sum((1, 2)), real[:, steps].sum((1, 2))
        small = (0.375 * 4 * q > d * np.log(2), 0.375 * q > d * np.log(2))  # says "k = 0.5"
        out.append((small[0].mean() + 1 - small[1].mean()) / 2)
    return out


def main() -> None:
    rng = np.random.default_rng(1)
    for width in (HALF_WIDTH, HALF_WIDTH / sqrt(2)):  # the target, and the target at twice the N
        print(f"true Q: supported / refuted / inconclusive, half-width {width:.1%}")
        for q in (1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08):
            yes, no = verdicts(q, rng, width)
            print(f"  {q:.2f}: {yes:.1%} / {no:.1%} / {1 - yes - no:.1%}")
    print("median shrink from 72 h to 8 h, decades of sigma")
    for label, start in (("separate", f.start), ("joint", joint_start)):
        for name, path in (("G-A", f.path_a), ("G-B", f.path_b)):
            det = np.linalg.det(path(rng, *start(rng, 200_000)))
            print(
                f"  {label} draw, {name}: {np.median(0.25 * np.log10(det[:, 0] / det[:, -1])):.3f}"
            )

    print("height part of an along-track burn larger: 24 h random/best, 8 h random/best")
    for name, path in (("G-A", f.path_a), ("G-B", f.path_b)):
        print(f"  {name}:", " ".join(f"{x:.0%}" for x in height_part(path, rng)))

    print("k = 0.5 told from k = 1 by the moves between CDMs, by 24 h and by 8 h")
    for name, path in (("G-A", f.path_a), ("G-B", f.path_b)):
        print(f"  {name}:", " ".join(f"{x:.0%}" for x in tells_k(path, rng)))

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
