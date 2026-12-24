"""The early look at the split of section 6 that section 12 of the plan discloses. NOT a result.

One fixed rule that is not one of the three policies of the study: cutoff 40 h, threshold 1e-4, no
inflation, burn goal 3.2e-6. It prints risk only, never fuel, with the small-target Pc formula and
events above the floor only. "changing" means that k moves from the first to the second value
between 72 h and 8 h; "thin axis" means that the burn moves the miss along the short axis.
Units: metres and hours, as in feasibility.py.

Usage: python scripts/early_split.py    (about 3 minutes, 4 processes)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import feasibility as f
import numpy as np
from plan_numbers import joint_start

PART = (72 - f.HOURS) / 64
CASES = {
    "k = 0.5": np.full(9, 0.5),
    "k = 0.71": np.full(9, 0.71),
    "changing 0.5 to 1": 0.5 ** (1 - PART),
    "changing 1 to 0.5": 0.5**PART,
    "changing 0.25 to 1": 0.25 ** (1 - PART),
    "0.5, then 1 from 32 h": np.where(f.HOURS > 32, 0.5, 1.0),
    "0.5, then 1 from 16 h": np.where(f.HOURS > 16, 0.5, 1.0),
}


def risks(job):
    """Mean risk R(t,t), R(r,t), R(t,r), R(r,r) for every case."""
    name, seed, thin = job
    path = {"G-A": f.path_a, "G-B": f.path_b}[name]
    rng = np.random.default_rng(seed)
    total = np.zeros((len(CASES), 4))
    for _ in range(6):
        n = 60_000
        hbr = rng.uniform(5, 10, n) + rng.uniform(5, 10, n)
        cov = path(rng, *joint_start(rng, n))
        floor = f.half_axes(np.diagonal(cov[:, 0], axis1=1, axis2=2), hbr, 1, f.FLOOR)
        keep = floor.all(1)
        cov, hbr, floor = cov[keep], hbr[keep], floor[keep]
        angle, radius = rng.uniform(0, 2 * np.pi, len(hbr)), np.sqrt(rng.random(len(hbr)))
        first = floor * np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1)
        miss = f.follow(rng, first, cov)
        if thin:
            miss, cov = miss[:, :, ::-1], cov[:, :, ::-1, ::-1]
        wait = f.observe(miss, cov, hbr, 1.0)["risk_wait"]

        def seen(k, miss=miss, cov=cov, hbr=hbr, done={}):  # noqa: B006 (the cache of this loop)
            for i in range(9):
                if (i, k[i]) not in done:
                    done[i, k[i]] = f.observe(miss[:, [i]], cov[:, [i]], hbr, k[i])
            views = [done[i, k[i]] for i in range(9)]
            return {
                key: np.concatenate([v[key][:, :1] for v in views], 1)
                for key in ("pc", "zero", "risk_burn")
            }

        def risk(decide, size, wait=wait):
            burn = (decide["pc"] >= 1e-4) & (f.HOURS <= 40) & ~decide["zero"] & ~size["zero"]
            after = size["risk_burn"][np.arange(len(burn)), burn.argmax(1)]
            return np.where(burn.any(1), after, wait).mean()

        true = seen(np.ones(9))
        for i, k in enumerate(CASES.values()):
            reported = seen(k)
            total[i] += [risk(d, b) for b in (true, reported) for d in (true, reported)]
    return total


def main() -> None:
    runs = {
        "G-A": [("G-A", 8351 + i, False) for i in range(5)],
        "G-B": [("G-B", 8388 + i, False) for i in range(5)],
        "G-A, thin axis": [("G-A", 8351 + i, True) for i in range(2)],
    }
    with ProcessPoolExecutor(4) as pool:
        for label, jobs in runs.items():
            total = np.array(list(pool.map(risks, jobs)))
            tt, rt, tr, rr = np.moveaxis(total, 2, 0)
            share = ((rr - rt) + (tr - tt)).mean(0) / (2 * (rr - tt).mean(0))
            for case, times, s in zip(CASES, (rr / tt).mean(0), share, strict=True):
                print(f"{label}, {case}: risk x{times:.1f}, burn-size share {s:.0%}")


if __name__ == "__main__":
    main()
