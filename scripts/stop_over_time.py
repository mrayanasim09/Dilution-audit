"""Alarm, dismiss or wait over four updates, against published counts. NOT a study result.

Carpenter and Markley (2014), "Wald Sequential Probability Ratio Test for Analysis of Orbital
Conjunction Data", ntrs.nasa.gov/citations/20140008874, section VI.A, pp. 19-22: 10,000 trials,
978 hits, 2 of them dismissed, 705 false alarms, 71 trials without a decision. The decisions run
through ``evaluate`` and ``pc_circle_many`` of the package. States and covariances: Alfano's case
3, tests/data/cara_pc2d_cases.json. The pass rule has to be public before the first run.

Usage: python stop_over_time.py --check   (other thresholds, radius and covariances)
       python stop_over_time.py --run     (the test; one attempt)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import binom

from dilution_audit.pc import pc_circle_many
from dilution_audit.policy import evaluate
from dilution_audit.scenario import Events

MU, DAY = 398600.4418, 86400.0
DAYS = np.array([3.25, 2.25, 1.25, 0.25])
REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
CASES = REPO / "tests/data/cara_pc2d_cases.json"


def fly(state, seconds):
    """Two-body state after ``seconds`` and its 6x6 transition matrix. km, s."""

    def rate(_, y):
        r = y[:3]
        d = np.linalg.norm(r)
        a = np.zeros((6, 6))
        a[:3, 3:] = np.eye(3)
        a[3:, :3] = MU * (3 * np.outer(r, r) / d**5 - np.eye(3) / d**3)
        return np.r_[y[3:6], -MU * r / d**3, (a @ y[6:].reshape(6, 6)).ravel()]

    y = solve_ivp(
        rate, (0, seconds), np.r_[state, np.eye(6).ravel()], "DOP853", None, rtol=1e-11, atol=1e-12
    )
    return y.y[:6, -1], y.y[6:, -1].reshape(6, 6)


def alfano():
    """Relative state and covariance at closest approach, and the covariance of each prediction."""
    case = next(c for c in json.loads(CASES.read_text())["alfano"] if c["name"].endswith("03"))
    mean, prior, predicted = np.zeros(6), np.zeros((6, 6)), np.zeros((len(DAYS), 6, 6))
    for i, sign in (("1", 1), ("2", -1)):
        state = np.r_[case[f"r{i}"], case[f"v{i}"]] / 1e3
        cov = np.array(case[f"cov{i}"]) / 1e6
        mean += sign * state
        prior += cov
        # Alfano's epoch covariance, held in inertial axes, is where each prediction starts.
        back = fly(state, -DAYS[0] * DAY)[1]
        epoch = back @ cov @ back.T
        for j, days in enumerate(DAYS):
            forward = fly(fly(state, -days * DAY)[0], days * DAY)[1]
            predicted[j] += forward @ epoch @ forward.T
    return mean, prior, predicted, case["hbr"] / 1e3


def trials(rng, n, mean, prior, predicted, hbr):
    """True states from the prior, one noisy prediction per update, combined as in Eqs. 23-24."""
    u = mean[3:] / np.linalg.norm(mean[3:])
    plane = np.zeros((2, 6))
    plane[:, :3] = np.linalg.svd(u[None])[2][1:]  # two axes across the relative velocity
    true = mean + rng.standard_normal((n, 6)) @ np.linalg.cholesky(prior).T
    info = np.linalg.inv(prior)
    total = np.tile(info @ mean, (n, 1))
    miss, cov = np.empty((n, len(DAYS), 2)), np.empty((n, len(DAYS), 2, 2))
    for j, p in enumerate(predicted):
        seen = true + rng.standard_normal((n, 6)) @ np.linalg.cholesky(p).T
        info = info + np.linalg.inv(p)
        total += seen @ np.linalg.inv(p)
        now = np.linalg.inv(info)
        miss[:, j] = total @ now @ plane.T
        cov[:, j] = plane @ now @ plane.T
    base = pc_circle_many((plane @ mean)[None], (plane @ prior @ plane.T)[None], np.array([hbr]))[0]
    events = Events(24 * DAYS, np.full(n, hbr), np.ones(n), miss, cov, true @ plane.T, 1.0)
    return events, base


class Wald:
    """Alarm if Pc now is at or above ``high``, dismiss if it is below ``low``, else wait.

    As a policy it "burns" 1 km for an alarm and 2 km for a dismissal. It looks at the latest
    update only, so ``evaluate`` has to keep the first answer.
    """

    def __init__(self, base, false_alarm, missed):
        rest = (1 - missed - false_alarm) * base
        self.high = (1 - missed) * base / (false_alarm + rest)  # Eq. 19
        self.low = missed * base / (1 - false_alarm - rest)  # Eq. 20

    def pc(self, seen):
        return pc_circle_many(seen.miss[:, -1], seen.cov[:, -1], seen.hbr)

    def burn(self, seen):
        pc = self.pc(seen)
        return (pc >= self.high) | (pc < self.low)

    def size(self, seen):
        return np.where(self.pc(seen) >= self.high, 1.0, 2.0)


def answers(events, rule, k=1.0, burns=1):
    """Per event and update: alarmed there, dismissed there. Read from fuel = move / time left."""
    move = evaluate(rule, events, k, burns=burns).fuel[:, None] * 3600 * events.hours
    return np.isclose(move, 1.0), np.isclose(move, 2.0)


def counts(events, base, false_alarm, missed, k=1.0, burns=1):
    """Shares: hits, false alarms among misses, dismissed among hits, undecided."""
    found = answers(events, Wald(base, false_alarm, missed), k, burns)
    alarm, dismissed = (x.any(axis=1) for x in found)
    hit = np.linalg.norm(events.true_miss, axis=1) < events.hbr
    undecided = ~(alarm | dismissed)
    return hit.mean(), alarm[~hit].mean(), dismissed[hit].mean(), undecided.mean()


def check():
    rng = np.random.default_rng(9601)
    mean, prior, predicted, _ = alfano()
    predicted = predicted * np.array([1.5, 2.0, 2.5, 3.0])[:, None, None]
    n, hbr, fa, md = 100_000, 0.025, 0.1, 0.05
    events, base = trials(rng, n, mean, prior, predicted, hbr)
    good = np.array(counts(events, base, fa, md))
    print("hits, false alarms, missed, undecided:", good.round(4), "prior Pc", round(base, 4))
    # Truth check: a combined Pc has to be right on average, overall and in groups.
    hit = np.linalg.norm(events.true_miss, axis=1) < hbr
    groups = 0
    for j in range(len(DAYS)):
        pc = pc_circle_many(events.estimate[:, j], events.true_cov[:, j], events.hbr)
        for lo, hi in ((0, 1.1), (0.02, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 1.1)):
            g = (pc >= lo) & (pc < hi)
            if g.sum() < 1000:  # the first Pc values are never high
                continue
            groups += 1
            z = (hit[g].sum() - pc[g].sum()) / np.sqrt((pc[g] * (1 - pc[g])).sum())
            assert abs(z) < 4, (j, lo, z)
    assert groups >= 12
    # The same decisions, event by event, without `evaluate`.
    rule = Wald(base, fa, md)
    slow = np.zeros((2, 3000, len(DAYS)), dtype=bool)
    for i in range(3000):
        for j in range(len(DAYS)):
            pc = pc_circle_many(
                events.estimate[i, j][None], events.true_cov[i, j][None], events.hbr[:1]
            )[0]
            if pc >= rule.high or pc < rule.low:
                slow[0 if pc >= rule.high else 1, i, j] = True
                break
    fast = np.array([x[:3000] for x in answers(events, rule)])
    assert (fast == slow).all()
    print("alarmed and dismissed at each update:", *slow.sum(axis=1).tolist())
    assert slow.any(axis=(0, 1)).sum() >= 3  # the rule really stops at different updates
    print("Pc is right on average, and a plain loop stops the same 3000 trials the same way")
    # Would the limits of the test notice a mistake? Change in units of the limit (1 = at it).
    limit = np.array([0.0085, 0.0025])
    fuse_less, _ = trials(rng, n, mean, prior * 100, predicted, hbr)
    noisy, _ = trials(rng, n, mean, prior, predicted * 1.5, hbr)
    cut = Events(
        events.hours[:3],
        events.hbr,
        events.weight,
        events.estimate[:, :3],
        events.true_cov[:, :3],
        events.true_miss,
        1.0,
    )
    for name, bad in {
        "sigma 0.7 times too small": counts(events, base, fa, md, 0.7),
        "sigma 0.9 times too small": counts(events, base, fa, md, 0.9),
        "the two targets swapped": counts(events, base, md, fa),
        "last update left out": counts(cut, base, fa, md),
        "prior ignored": counts(fuse_less, base, fa, md),
        "predictions 1.5 times the variance": counts(noisy, base, fa, md),
        "later answers added to the first": counts(events, base, fa, md, burns=4),
    }.items():
        print(f"{name}: {np.abs((np.array(bad) - good)[[1, 3]] / limit).round(1)}")


def run():
    entry = ["git", "show", "origin/main:prereg/HYPOTHESES.md"]
    log = subprocess.run(entry, cwd=REPO, capture_output=True, check=True).stdout
    if b"stop_over_time.py" not in log:
        sys.exit("publish the pass rule in the deviations log first")
    rng = np.random.default_rng(20261229)
    mean, prior, predicted, hbr = alfano()
    events, base = trials(rng, 400_000, mean, prior, predicted, hbr)
    hits, false, missed, undecided = counts(events, base, 0.20, 0.01)
    ok = True
    for name, got, count, of in (
        ("hits", hits, 978, 10_000),
        ("false alarms among misses", false, 705, 9022),
        ("dismissed among hits", missed, 2, 978),
        ("undecided", undecided, 71, 10_000),
    ):
        # Two-sided exact chance of a published count at least this far out, if ours is the truth.
        p = min(1.0, 2 * min(binom.cdf(count, of, got), binom.sf(count - 1, of, got)))
        ok &= p >= 0.0027
        print(f"{name}: ours {got:.4%}, published {count}/{of} = {count / of:.4%}, p = {p:.3f}")
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    {"--check": check, "--run": run}[sys.argv[1] if len(sys.argv) > 1 else "--check"]()
