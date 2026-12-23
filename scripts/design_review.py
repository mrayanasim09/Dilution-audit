"""Runs seen while the design was reviewed (tables in decisions/0006). NOT a study result.

Builds on scripts/feasibility.py, with the burn along the secondary's long axis, as in Kelvins.
Units: metres and hours, as there.
Prints (1) rules and MDP at k = 1 with the same freedoms: sigma inflation, burn goal, and mixing of
two policies to reach one risk cap; (2) policies tuned at k = 1, run at other k.

Usage: python scripts/design_review.py    (about 1 minute, 6 processes)
"""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor

import feasibility as f
import numpy as np

RULES = list(itertools.product(f.HOURS, f.THRESHOLDS))
REFERENCE = RULES.index((24.0, f.THRESHOLDS[10]))  # 24 h, 1e-4
SETTINGS = ((1.0, f.GOAL), (1.41, f.GOAL), (1.0, 3e-5), (1.41, 3e-5), (2.0, 3e-5), (2.0, 1e-4))
SCALES = {
    "1": 1.0, "0.5": 0.5, "2": 2.0,
    "0.5 on the long axis": (0.5, 1.0), "0.5 on the short axis": (1.0, 0.5),
}  # fmt: skip


def start(rng, n):
    long, ratio = f.log_uniform(rng, 370, 75_000, n), f.log_uniform(rng, 0.0017, 0.19, n)
    rng.uniform(size=n)  # the unused angle of feasibility.start: keeps the random order
    secondary = np.zeros((n, 2, 2))
    secondary[:, 0, 0], secondary[:, 1, 1] = long**2, (long * ratio) ** 2
    return f.log_uniform(rng, 5, 48, n)[:, None, None] ** 2 * np.eye(2), secondary


def scan(q):
    return np.array([[x.mean() for x in f.rule(q, *r)] for r in RULES]).T


# ------------------------------------------------------------------ MDP


def buckets(q, state, edges):
    if state == "dilution":
        return f.bins(q, True)
    return f.bins(q, False) * 12 + np.digitize(np.log10(np.maximum(q["fuel"], 1e-9)), edges)


def fit(q, state, targets):
    """One pair of weights and a mixing share per (mask, risk target)."""
    used = q["fuel"][(q["fuel"] > 0) & (q["pc"] > 1e-5)]
    edges = np.r_[-8, np.quantile(np.log10(used), np.linspace(0, 1, 12)[1:-1])]
    repeat = {"dilution": 8, "cost": 12}[state]

    models = []
    for mask, target in targets:
        part = f.subset(q, mask)
        fine, coarse = buckets(part, state, edges), f.bins(part, False)
        models.append(f.match_risk(part, fine, coarse, repeat, target, 1.0, 11.0, 13, 100))

    def apply(new, masks):
        """Mean fuel and risk over all events."""
        total = np.zeros(2)
        for mask, (p_a, p_b, w) in zip(masks, models, strict=True):
            part = f.subset(new, mask)
            fine = buckets(part, state, edges)
            a, b = (np.array([x.sum() for x in f.act(part, p, fine)]) for p in (p_a, p_b))
            total += w * a + (1 - w) * b
        return total / len(new["pc"])

    return apply


# ------------------------------------------------------------------ runs


def equal_freedoms(job):
    """Fuel relative to the reference rule and risk relative to the cap, at k = 1."""
    name, seed = job
    f.start = start
    path, n = {"G-A": f.path_a, "G-B": f.path_b}[name], 200_000
    tuning, test = f.events(path, n, seed), f.events(path, n, seed + 1)
    everything = [np.ones(n, bool)]
    reference = [f.rule(f.observe(*x, 1.0), *RULES[REFERENCE]) for x in (tuning, test)]
    cap, unit = reference[0][1].mean(), np.array([x.mean() for x in reference[1]])
    rows = []
    for inflation, goal in SETTINGS:
        q, e = f.observe(*tuning, inflation, goal), f.observe(*test, inflation, goal)
        fuel, risk = scan(q)
        low, high = np.flatnonzero(risk <= cap), np.flatnonzero(risk > cap)
        if not len(low):
            rows.append((name, seed, inflation, goal, None))
            continue
        single = np.array([x.mean() for x in f.rule(e, *RULES[low[fuel[low].argmin()]])])
        w = (cap - risk[low])[:, None] / (risk[high][None] - risk[low][:, None])
        mixed = fuel[low][:, None] * (1 - w) + fuel[high][None] * w
        i, j = np.unravel_index(mixed.argmin(), mixed.shape)
        a, b = (np.array([x.mean() for x in f.rule(e, *RULES[r])]) for r in (low[i], high[j]))
        values = {"rule": single, "two rules": (1 - w[i, j]) * a + w[i, j] * b}
        for state in ("dilution", "cost"):
            values[f"MDP+{state}"] = fit(q, state, [(everything[0], cap)])(e, everything)
        rows.append((name, seed, inflation, goal, {key: v / unit for key, v in values.items()}))
    return rows


def across_k(seed):
    """Policies tuned at k = 1 and run at other k (G-A), relative to the best rule at k = 1."""
    f.start = start
    tuning, test = f.events(f.path_a, 250_000, seed), f.events(f.path_a, 250_000, seed + 1)
    q = f.observe(*tuning, 1.0)
    fuel, risk = scan(q)
    best = RULES[np.where(risk <= risk[REFERENCE] * (1 + 1e-12), fuel, np.inf).argmin()]
    matched = f.rule(q, *best)[1]
    masks = (q["diluted"], ~q["diluted"])
    mdp = fit(q, "dilution", [(m, matched[m].mean()) for m in masks])
    out = {}
    for label, k in SCALES.items():
        e = f.observe(*test, k)
        wide = f.observe(*test, 1.41 * np.asarray(k), 3e-5)
        out[label] = np.array([
            [x.mean() for x in f.rule(e, *best)],
            [x.mean() for x in f.rule(wide, 24.0, f.THRESHOLDS[12])],
            mdp(e, (e["diluted"], ~e["diluted"])),
        ])  # fmt: skip
    return {label: v / out["1"][0] for label, v in out.items()}


def main() -> None:
    with ProcessPoolExecutor(6) as pool:
        first = [
            pool.submit(equal_freedoms, j) for j in itertools.product(("G-A", "G-B"), (501, 511))
        ]
        second = [pool.submit(across_k, seed) for seed in (951, 961)]
        print("k = 1: fuel relative to the reference rule / risk relative to the cap")
        for name, seed, inflation, goal, values in itertools.chain(*(x.result() for x in first)):
            cells = [f"{key} {v[0]:.2f}/{v[1]:.2f}" for key, v in (values or {}).items()]
            print(
                f"  {name} {seed} sigma x{inflation} goal {goal:.1e}:",
                "  ".join(cells) or "no rule",
            )
        runs = [x.result() for x in second]
    print("tuned at k = 1, run at other k (G-A): fuel / risk relative to the best rule at k = 1")
    for label in SCALES:
        mean = np.mean([r[label] for r in runs], 0)
        names = ("best rule", "sigma x1.41, 1.6e-4, goal 3e-5", "MDP+dilution")
        cells = [f"{n} {v[0]:.2f}/{v[1]:.2f}" for n, v in zip(names, mean, strict=True)]
        print(f"  k = {label}:", "  ".join(cells))


if __name__ == "__main__":
    main()
