"""Feasibility run on the final generator inputs (table in decisions/0005). NOT a study result.

It uses the small-target Pc formula and a small tabular policy, and it is not the package's
generator. It is kept so that the numbers seen before registration can be reproduced.
Units: metres and hours (the study itself uses km). Fuel is displacement / lead time.

Usage: python scripts/feasibility.py    (about 2 minutes, 6 processes)
"""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HOURS = np.arange(72, 0, -8.0)
THRESHOLDS = np.logspace(-5, -2, 31)
GOAL = 1e-4 * 10**-1.5
FLOOR = 1e-7
SHRINK_POWER = 4.5  # G-A: matches the Kelvins median shrink, 0.61 decades
MEASUREMENT_VARIANCE = 0.02  # G-B: the same
SEEDS = (111, 121, 131)
EVENTS = 250_000
MIN_BIN = 200


# ------------------------------------------------------------------ events


def log_uniform(rng, low, high, n):
    return 10 ** rng.uniform(np.log10(low), np.log10(high), n)


def start(rng, n):
    """Primary and secondary covariances at 72 h."""
    long, ratio = log_uniform(rng, 370, 75_000, n), log_uniform(rng, 0.0017, 0.19, n)
    t = rng.uniform(0, np.pi, n)
    rot = np.stack([np.stack([np.cos(t), -np.sin(t)], -1), np.stack([np.sin(t), np.cos(t)], -1)], 1)
    secondary = np.einsum("nij,nj,nkj->nik", rot, np.stack([long, long * ratio], -1) ** 2, rot)
    return log_uniform(rng, 5, 48, n)[:, None, None] ** 2 * np.eye(2), secondary


def path_a(rng, primary, secondary):
    out = [primary + secondary]
    n = len(secondary)
    for _ in HOURS[1:]:
        primary = primary * 0.95
        seen = rng.random(n) < 0.5
        factor = np.where(seen, (1 - rng.uniform(0.05, 0.3, n)) ** SHRINK_POWER, 1)
        secondary = secondary * factor[:, None, None]
        out.append(primary + secondary)
    return np.stack(out, 1)


def path_b(rng, primary, secondary):
    """Kalman updates with process noise, in units of the starting covariance."""
    start_cov = primary + secondary
    n = len(start_cov)
    noise = 0.5 * np.broadcast_to(np.eye(2), (n, 2, 2))
    cov = noise.copy()
    t = np.full(n, 72.0)
    out = [cov + noise]
    following = 72 - rng.exponential(16, n)
    for hour in HOURS[1:]:
        while (due := following > hour).any():
            i = np.where(due)[0]
            grown = (t[i] / 72) ** 3 - (following[i] / 72) ** 3
            cov[i] += noise[i] * grown[:, None, None]
            t[i] = following[i]
            a = rng.uniform(0, np.pi, len(i))
            look = np.stack([np.cos(a), np.sin(a)], -1)
            gain = np.einsum("nij,nj->ni", cov[i], look)
            innovation = (gain * look).sum(1) + MEASUREMENT_VARIANCE
            cov[i] -= np.einsum("ni,nj->nij", gain, gain) / innovation[:, None, None]
            following[i] -= rng.exponential(16, len(i))
        out.append(cov + noise * ((t / 72) ** 3)[:, None, None])
    root = np.linalg.cholesky(start_cov)
    return np.einsum("nij,nkjl,nml->nkim", root, np.stack(out, 1), root)


def half_axes(variance, hbr, c, limit):
    """Half-axes of the area where Pc at sigma x c is at least limit (0 if nowhere). ``variance``
    holds the variances along the principal axes."""
    padded = c**2 * variance + (hbr**2 / 4)[:, None]
    peak = hbr**2 / (2 * np.sqrt(padded.prod(1)))
    return np.sqrt(padded * 2 * np.log(np.maximum(peak / limit, 1))[:, None])


def region(variance, hbr, reach, limit=1e-6):
    """Half-axes of the ellipse of section 8 that events are drawn from. It holds the floor and
    the area with Pc >= limit at every sigma x 1, 1.41, 2, ... up to reach."""
    scales = [c for c in 2 ** (np.arange(12) / 2) if c < reach * 0.999] + [reach]
    return np.max(
        [half_axes(variance, hbr, 1, FLOOR), *(half_axes(variance, hbr, c, limit) for c in scales)],
        axis=0,
    )


def step(rng, cov):
    vals, vecs = np.linalg.eigh(cov)
    root = vecs * np.sqrt(np.maximum(vals, 0))[..., None, :]
    return np.einsum("nij,nj->ni", root, rng.standard_normal((len(cov), 2)))


def follow(rng, first_miss, cov):
    """Estimated miss at every CDM, from the one at 72 h, with sequential errors."""
    miss = np.empty((*cov.shape[:2], 2))
    miss[:, 0] = first_miss
    for k in range(len(HOURS) - 1):
        miss[:, k + 1] = miss[:, k] + step(rng, cov[:, k] - cov[:, k + 1])
    return miss


def events(path, n, seed):
    rng = np.random.default_rng(seed)
    m = 4 * n
    hbr = rng.uniform(5, 10, m) + rng.uniform(5, 10, m)
    cov = path(rng, *start(rng, m))
    first = cov[:, 0] + (hbr**2 / 4)[:, None, None] * np.eye(2)
    peak = hbr**2 / (2 * np.sqrt(np.linalg.det(first)))
    r2 = 2 * np.log(np.maximum(peak / FLOOR, 1))  # squared radius of the region with Pc >= FLOOR
    ok = (r2 > 0) * 1.0
    i = rng.choice(m, n, p=ok / ok.sum())
    cov, first, hbr, r2 = cov[i], first[i], hbr[i], r2[i]
    angle = rng.uniform(0, 2 * np.pi, n)
    radius = np.sqrt(r2 * rng.random(n))
    unit = np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1)
    return follow(rng, np.einsum("nij,nj->ni", np.linalg.cholesky(first), unit), cov), cov, hbr


def observe(miss, cov, hbr, k, goal=GOAL):
    """What a policy sees at scale k (a number, or one per axis), and what a burn at each epoch
    costs and leaves (true risk)."""

    def terms(scale):
        s = np.broadcast_to(np.asarray(scale, float), (2,))
        g = np.outer(s, s) * cov + (hbr**2 / 4)[:, None, None, None] * np.eye(2)
        return np.linalg.inv(g), hbr[:, None] ** 2 / (2 * np.sqrt(np.linalg.det(g)))

    def quad(w, x):
        return np.einsum("nki,nkij,nkj->nk", x, w, x)

    (w, peak), (w_true, peak_true) = terms(k), terms(1.0)
    d2 = quad(w, miss)
    # Smallest move along x that brings the reported Pc down to the goal.
    a, b = w[..., 0, 0], np.einsum("nki,nki->nk", w[..., 0, :], miss)
    c = d2 - 2 * np.log(np.maximum(peak / goal, 1))
    root = np.sqrt(np.maximum(b * b - a * c, 0))
    right, left = (-b + root) / a, (-b - root) / a
    move = np.where(c >= 0, 0, np.where(abs(right) < abs(left), right, left))
    after = miss.copy()
    after[..., 0] += move
    d2_true = quad(w_true, miss)
    return {
        "pc": np.minimum(peak * np.exp(-d2 / 2), 1),
        "s": 0.5 * np.log10(2 / np.maximum(d2, 1e-6)),
        "fuel": abs(move) / HOURS,
        "risk_burn": np.minimum(peak_true * np.exp(-quad(w_true, after) / 2), 1),
        "risk_wait": np.minimum(peak_true[:, -1] * np.exp(-d2_true[:, -1] / 2), 1),
        "diluted": d2[:, 0] < 2,  # reported: the label a policy sees. At k = 1 it is the true one
        "zero": move == 0,  # reported Pc already at or below the goal: no burn allowed
    }


# ------------------------------------------------------------------ policies


def outcome(q, stop):
    hit, j, row = stop.any(1), stop.argmax(1), np.arange(len(stop))
    return np.where(hit, q["fuel"][row, j], 0), np.where(
        hit, q["risk_burn"][row, j], q["risk_wait"]
    )


def may_burn(q, cutoff, threshold):
    return (q["pc"] >= threshold) & (cutoff >= HOURS) & ~q["zero"]


def rule(q, cutoff, threshold):
    return outcome(q, may_burn(q, cutoff, threshold))


def bins(q, use_dilution):
    b = np.clip(((np.log10(np.maximum(q["pc"], 1e-9)) + 9) * 5).astype(int), 0, 44)
    if use_dilution:
        b = b * 8 + np.digitize(q["s"], [-0.6, -0.3, -0.15, 0, 0.15, 0.3, 0.6])
    return b


def train(q, fine, coarse, repeat, weight, min_bin=MIN_BIN):
    """Backward induction on bins. Sparse bins use the Pc-only decision, then Pc >= 1e-4."""
    size = 45 * repeat
    policy = np.zeros((size, len(HOURS)), bool)
    cost = weight * q["risk_wait"]
    for i in reversed(range(len(HOURS))):
        burn = q["fuel"][:, i] + weight * q["risk_burn"][:, i]
        ok = ~q["zero"][:, i]
        gain = np.where(ok, burn - cost, 0)
        x, y = coarse[:, i], fine[:, i]
        fallback = np.where(
            np.bincount(x, minlength=45) >= MIN_BIN,
            np.bincount(x, gain, 45) < 0,
            np.arange(45) >= 25,
        )
        policy[:, i] = np.where(
            np.bincount(y, minlength=size) >= min_bin,
            np.bincount(y, gain, size) < 0,
            np.repeat(fallback, repeat),
        )
        cost = np.where(policy[y, i] & ok, burn, cost)
    return policy


def act(q, policy, fine):
    return outcome(q, policy[fine, np.arange(len(HOURS))] & ~q["zero"])


def subset(q, mask):
    return {name: v[mask] for name, v in q.items()}


def match_risk(q, fine, coarse, repeat, target, low=2.0, high=10.0, steps=14, min_bin=MIN_BIN):
    """Two neighbouring risk weights around the target, and their average that hits it."""

    def at(log_weight):
        policy = train(q, fine, coarse, repeat, 10**log_weight, min_bin)
        return policy, act(q, policy, fine)[1].mean()

    (p_a, r_a), (p_b, r_b) = at(low), at(high)
    for _ in range(steps):
        middle = (low + high) / 2
        p, r = at(middle)
        if r > target:
            low, p_a, r_a = middle, p, r
        else:
            high, p_b, r_b = middle, p, r
    return p_a, p_b, float(np.clip((target - r_b) / (r_a - r_b), 0, 1))


# ------------------------------------------------------------------ run


def run(job):
    name, seed = job
    path = {"G-A": path_a, "G-B": path_b}[name]
    tuning = observe(*events(path, EVENTS, seed), 1.0)
    rules = list(itertools.product(HOURS, THRESHOLDS))
    scores = [rule(tuning, *r) for r in rules]
    fuel, risk = np.array([(f.mean(), r.mean()) for f, r in scores]).T
    allowed = risk <= risk[rules.index((24.0, THRESHOLDS[10]))] * (1 + 1e-12)
    best = np.where(allowed, fuel, np.inf).argmin()
    data = events(path, EVENTS, seed + 1)
    cov = data[1]
    shrink = 0.25 * np.log10(np.linalg.det(cov[:, 0]) / np.linalg.det(cov[:, -1]))
    diluted = observe(*data, 1.0)["diluted"]
    everything = np.ones(EVENTS, bool)
    out = {"best": rules[best], "shrink": np.median(shrink)}
    for use_dilution in (False, True):
        matched = []
        for mask in (tuning["diluted"], ~tuning["diluted"]):
            part = subset(tuning, mask)
            fine, repeat = bins(part, use_dilution), 8 if use_dilution else 1
            target = scores[best][1][mask].mean()
            matched.append(match_risk(part, fine, bins(part, False), repeat, target))
        for k in (0.5, 1.0, 1.41, 2.0) if use_dilution else (1.0,):
            q = observe(*data, k)
            f0, r0 = rule(q, *rules[best])
            f1, r1 = np.empty(EVENTS), np.empty(EVENTS)
            for mask, (p_a, p_b, w) in zip((q["diluted"], ~q["diluted"]), matched, strict=True):
                part = subset(q, mask)
                fine = bins(part, use_dilution)
                (fa, ra), (fb, rb) = (act(part, p, fine) for p in (p_a, p_b))
                f1[mask], r1[mask] = w * fa + (1 - w) * fb, w * ra + (1 - w) * rb
            groups = (everything, diluted, ~diluted)
            out[use_dilution, k] = [
                *(100 * (1 - f1[g].mean() / f0[g].mean()) for g in groups),
                *(r1[g].mean() / r0[g].mean() for g in groups[1:]),
                *(r0[g].mean() for g in groups[1:]),
            ]
    return out


def main() -> None:
    jobs = [(name, seed) for name in ("G-A", "G-B") for seed in SEEDS]
    with ProcessPoolExecutor(len(jobs)) as pool:
        results = list(pool.map(run, jobs))
    for i, name in enumerate(("G-A", "G-B")):
        runs = results[3 * i : 3 * i + 3]
        best = ", ".join(f"{t:.0f} h at {p:.0e}" for t, p in (r["best"] for r in runs))
        shrink = np.mean([r["shrink"] for r in runs])
        print(f"{name}: best rule {best}; median shrink {shrink:.2f} decades")
        base = np.mean([r[True, 1.0][5:] for r in runs], 0)
        for key in [k for k in runs[0] if isinstance(k, tuple)]:
            x = np.array([r[key] for r in runs])
            x = np.column_stack([x[:, :3], x[:, 1] - x[:, 2], x[:, 3:]])
            mean, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
            cells = [f"{m:.1f}±{s:.1f}" for m, s in zip(mean[:4], se[:4], strict=True)]
            cells += [f"{m:.2f}±{s:.2f}" for m, s in zip(mean[4:6], se[4:6], strict=True)]
            label = "with dilution" if key[0] else "Pc and time only"
            print(
                f"  {label}, k={key[1]}: saving % all/diluted/robust {' '.join(cells[:3])}, ",
                end="",
            )
            print(f"difference {cells[3]}; risk ratio {cells[4]} {cells[5]}; ", end="")
            print(f"best rule's risk x{mean[6] / base[0]:.1f} x{mean[7] / base[1]:.1f}")


if __name__ == "__main__":
    main()
