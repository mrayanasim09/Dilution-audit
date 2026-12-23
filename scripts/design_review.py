"""Runs seen while the design was reviewed (tables in decisions/0006). NOT a study result.

Builds on scripts/feasibility.py, with the burn along the secondary's long axis, as in Kelvins.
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


def quad(w, x):
    return np.einsum("nki,nkij,nkj->nk", x, w, x)


def observe(miss, cov, hbr, k, goal=f.GOAL):
    """As feasibility.observe, for a scale k per axis and a free burn goal."""

    def terms(scale):
        s = np.broadcast_to(np.asarray(scale, float), (2,))
        c = cov * np.outer(s, s) + (hbr**2 / 4)[:, None, None, None] * np.eye(2)
        return np.linalg.inv(c), hbr[:, None] ** 2 / (2 * np.sqrt(np.linalg.det(c)))

    (w, peak), (w_true, peak_true) = terms(k), terms(1.0)
    d2 = quad(w, miss)
    a, b = w[..., 0, 0], np.einsum("nki,nki->nk", w[..., 0, :], miss)
    c = d2 - 2 * np.log(np.maximum(peak / goal, 1))
    root = np.sqrt(np.maximum(b * b - a * c, 0))
    right, left = (-b + root) / a, (-b - root) / a
    move = np.where(c >= 0, 0, np.where(np.abs(right) < np.abs(left), right, left))
    after = miss.copy()
    after[..., 0] += move
    d2_true = quad(w_true, miss)
    burned = np.minimum(peak_true * np.exp(-quad(w_true, after) / 2), 1)
    return {
        "pc": np.minimum(peak * np.exp(-d2 / 2), 1),
        "s": 0.5 * np.log10(2 / np.maximum(d2, 1e-6)),
        "fuel": np.abs(move) / f.HOURS,
        "risk_burn": burned,
        "risk_wait": np.minimum(peak_true[:, -1] * np.exp(-d2_true[:, -1] / 2), 1),
        "diluted": d2[:, 0] < 2,
        "zero": move == 0,
    }


def subset(q, mask):
    return {key: v[mask] for key, v in q.items()}


def rule(q, cutoff, threshold):
    return f.outcome(q, (q["pc"] >= threshold) & (cutoff >= f.HOURS) & ~q["zero"])


def scan(q):
    return np.array([[x.mean() for x in rule(q, *r)] for r in RULES]).T


# ------------------------------------------------------------------ MDP


def pc_bucket(q):
    return np.clip(((np.log10(np.maximum(q["pc"], 1e-9)) + 9) * 5).astype(int), 0, 44)


def buckets(q, state, edges):
    if state == "dilution":
        return pc_bucket(q) * 8 + np.digitize(q["s"], [-0.6, -0.3, -0.15, 0, 0.15, 0.3, 0.6])
    return pc_bucket(q) * 12 + np.digitize(np.log10(np.maximum(q["fuel"], 1e-9)), edges)


def train(q, fine, coarse, repeat, weight):
    """Backward induction; thin buckets fall back on the coarse Pc bucket."""
    policy = np.zeros((45 * repeat, len(f.HOURS)), bool)
    cost, ok = weight * q["risk_wait"], ~q["zero"]
    for i in reversed(range(len(f.HOURS))):
        burn = q["fuel"][:, i] + weight * q["risk_burn"][:, i]
        gain = np.where(ok[:, i], burn - cost, 0)
        x, y = coarse[:, i], fine[:, i]
        fallback = np.where(
            np.bincount(x, minlength=45) >= 200, np.bincount(x, gain, 45) < 0, np.arange(45) >= 25
        )
        size = 45 * repeat
        policy[:, i] = np.where(
            np.bincount(y, minlength=size) >= 100,
            np.bincount(y, gain, size) < 0,
            np.repeat(fallback, repeat),
        )
        cost = np.where(policy[y, i] & ok[:, i], burn, cost)
    return policy


def fit(q, state, targets):
    """One pair of weights and a mixing share per (mask, risk target)."""
    used = q["fuel"][(q["fuel"] > 0) & (q["pc"] > 1e-5)]
    edges = np.r_[-8, np.quantile(np.log10(used), np.linspace(0, 1, 12)[1:-1])]
    repeat = {"dilution": 8, "cost": 12}[state]

    def act(part, policy):
        go = policy[buckets(part, state, edges), np.arange(len(f.HOURS))]
        return f.outcome(part, go & ~part["zero"])

    models = []
    for mask, target in targets:
        part = subset(q, mask)
        fine, coarse = buckets(part, state, edges), pc_bucket(part)

        def at(x, part=part, fine=fine, coarse=coarse):
            policy = train(part, fine, coarse, repeat, 10**x)
            return policy, act(part, policy)[1].mean()

        low, high = 1.0, 11.0
        (p_a, r_a), (p_b, r_b) = at(low), at(high)
        for _ in range(13):
            mid = (low + high) / 2
            p, r = at(mid)
            if r > target:
                low, p_a, r_a = mid, p, r
            else:
                high, p_b, r_b = mid, p, r
        models.append((p_a, p_b, float(np.clip((target - r_b) / (r_a - r_b), 0, 1))))

    def apply(new, masks):
        """Mean fuel and risk over all events."""
        total = np.zeros(2)
        for mask, (p_a, p_b, w) in zip(masks, models, strict=True):
            part = subset(new, mask)
            a, b = (np.array([x.sum() for x in act(part, p)]) for p in (p_a, p_b))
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
    cap, cap_test = (rule(observe(*x, 1.0), *RULES[REFERENCE])[1].mean() for x in (tuning, test))
    unit, rows = None, []
    for inflation, goal in SETTINGS:
        q, e = observe(*tuning, inflation, goal), observe(*test, inflation, goal)
        fuel, risk = scan(q)
        low, high = np.flatnonzero(risk <= cap), np.flatnonzero(risk > cap)
        if not len(low):
            rows.append((name, seed, inflation, goal, None))
            continue
        single = np.array([x.mean() for x in rule(e, *RULES[low[fuel[low].argmin()]])])
        unit = np.array([single[0], cap_test]) if unit is None else unit
        w = (cap - risk[low])[:, None] / (risk[high][None] - risk[low][:, None])
        mixed = fuel[low][:, None] * (1 - w) + fuel[high][None] * w
        i, j = np.unravel_index(mixed.argmin(), mixed.shape)
        a, b = (np.array([x.mean() for x in rule(e, *RULES[r])]) for r in (low[i], high[j]))
        values = {"rule": single, "two rules": (1 - w[i, j]) * a + w[i, j] * b}
        for state in ("dilution", "cost"):
            values[f"MDP+{state}"] = fit(q, state, [(everything[0], cap)])(e, everything)
        rows.append((name, seed, inflation, goal, {key: v / unit for key, v in values.items()}))
    return rows


def across_k(seed):
    """Policies tuned at k = 1 and run at other k (G-A), relative to the best rule at k = 1."""
    f.start = start
    tuning, test = f.events(f.path_a, 250_000, seed), f.events(f.path_a, 250_000, seed + 1)
    q = observe(*tuning, 1.0)
    fuel, risk = scan(q)
    best = RULES[np.where(risk <= risk[REFERENCE] * (1 + 1e-12), fuel, np.inf).argmin()]
    matched = rule(q, *best)[1]
    masks = (q["diluted"], ~q["diluted"])
    mdp = fit(q, "dilution", [(m, matched[m].mean()) for m in masks])
    out = {}
    for label, k in SCALES.items():
        e = observe(*test, k)
        wide = observe(*test, 1.41 * np.asarray(k), 3e-5)
        out[label] = np.array([
            [x.mean() for x in rule(e, *best)],
            [x.mean() for x in rule(wide, 24.0, f.THRESHOLDS[12])],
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
