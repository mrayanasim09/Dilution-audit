"""Score many candidate policies on the same events, and find the cheapest one under a risk cap.

The study uses this to tune the static rules and the MDP. To score one policy, use ``evaluate``.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

from dilution_audit.mdp import MDP, Grid, IntArray, induct, levels, reached, state
from dilution_audit.pc import FloatArray, dilution_coordinate_many, pc_circle_many
from dilution_audit.policy import BoolArray, burn_size
from dilution_audit.scenario import HOURS, Events

INFLATIONS = (1.0, 1.41, 2.0, 2.83, 4.0)
GOALS = (10**-5.5, 1e-5, 3e-5, 1e-4)
#: (cutoff, threshold) of the static rules
RULES = tuple(itertools.product(HOURS.tolist(), np.logspace(-5, -2, 31).tolist()))

#: The risk weights are for fuel in m per hour of lead time; costs here are in km/s.
WEIGHT_UNIT = 3.6e6


class Table(NamedTuple):
    """What every update offers, for one inflation and one burn goal. Shapes (updates, events)."""

    pc: FloatArray  #: the Pc that the policy uses
    cost: FloatArray  #: km/s of a burn now, 0 where no burn is possible
    risk: FloatArray  #: true Pc after a burn now
    s: FloatArray  #: the dilution coordinate that the policy uses
    wait: FloatArray  #: (events,), true Pc if no burn ever happens
    weight: FloatArray  #: (events,)


def dilution(events: Events) -> FloatArray:
    """Dilution coordinate at k = 1, shape (updates, events). Slow, so compute it once."""
    return np.stack(
        [
            dilution_coordinate_many(events.estimate[:, i], events.true_cov[:, i], events.hbr)
            for i in range(len(events.hours))
        ]
    )


def tables(
    events: Events,
    k: float | FloatArray,
    inflation: float,
    goals: Sequence[float],
    s: FloatArray,
) -> Iterator[Table]:
    """One table per burn goal, one at a time. Pc is the slow part, and the goals share it.

    ``k`` is one number or one per event, and ``s`` comes from ``dilution(events)``.
    """
    used = np.broadcast_to(np.asarray(k, dtype=float) * inflation, events.hbr.shape)
    if not np.all(used > 0.0):
        raise ValueError("k and inflation must be positive")
    events.check_reach(np.max(used))
    cov = used[:, None, None, None] ** 2 * events.true_cov
    pc = np.stack(
        [pc_circle_many(events.estimate[:, i], cov[:, i], events.hbr) for i in range(len(s))]
    )
    wait = pc_circle_many(events.estimate[:, -1], events.true_cov[:, -1], events.hbr)
    # s = log10(sigma / sigma at the largest Pc), so a factor on sigma only shifts it.
    shifted = s + np.log10(used)
    for goal in goals:
        cost, risk = np.zeros(s.shape), np.zeros(s.shape)
        for i, hours in enumerate(events.hours):
            j = np.flatnonzero(pc[i] > goal)
            after = events.estimate[j, i]
            move = burn_size(after, cov[j, i], events.hbr[j], goal)
            cost[i, j] = np.abs(move) / (3600.0 * hours)
            after[:, 0] += move
            risk[i, j] = pc_circle_many(after, events.true_cov[j, i], events.hbr[j])
        yield Table(pc, cost, risk, shifted, wait, events.weight)


def join(parts: Iterable[Table], count: int) -> Table:
    """One table for ``count`` equal blocks of events, as float32. Holds one block extra."""
    out: Any = []
    filled = n = 0
    for part in parts:
        n = n or len(part.wait)
        if not out:
            out = [np.empty((*x.shape[:-1], count * n), np.float32) for x in part]
        if len(part.wait) != n or filled == count:
            filled = -1
            break
        for whole, x in zip(out, part, strict=True):
            whole[..., filled * n : (filled + 1) * n] = x
        filled += 1
    if filled != count:
        raise ValueError(f"expected {count} blocks of equal size")
    return Table(*out)


def rule_scores(t: Table) -> FloatArray:
    """Mean fuel and risk of every rule in ``RULES``, shape (279, 2)."""
    updates, thresholds = len(HOURS), len(RULES) // len(HOURS)
    out = np.empty((updates, thresholds, 2))
    for j in range(thresholds):
        fuel, risk = np.zeros(len(t.wait)), t.wait.astype(float)
        # From the last cutoff to the first: an earlier burn replaces a later one.
        for i in reversed(range(updates)):
            burn = np.flatnonzero((t.pc[i] >= RULES[j][1]) & (t.cost[i] > 0.0))
            fuel[burn], risk[burn] = t.cost[i, burn], t.risk[i, burn]
            out[i, j] = (t.weight * fuel).mean(), (t.weight * risk).mean()
    return out.reshape(-1, 2)


def score(
    policy: BoolArray, level: IntArray, states: IntArray, t: Table
) -> tuple[float, float, float, float]:
    """Mean fuel, risk, burns, and burns that a fallback of thin bins decided."""
    fuel, risk = np.zeros(len(t.wait)), t.wait.astype(float)
    thin = np.zeros(len(t.wait), dtype=bool)
    for i in reversed(range(len(states))):
        burn = np.flatnonzero(policy[i][states[i]] & (t.cost[i] > 0.0))
        fuel[burn], risk[burn] = t.cost[i, burn], t.risk[i, burn]
        thin[burn] = level[i][states[i, burn]] > 0
    means = (float((t.weight * x).mean()) for x in (fuel, risk, 1.0 * (fuel > 0.0), 1.0 * thin))
    return next(means), next(means), next(means), next(means)


def cost_edges(t: Table, grid: Grid) -> FloatArray:
    """Quantiles of the cost over all updates and events with a possible burn, without weights."""
    used = t.cost[t.cost > 0.0]
    if not len(used):
        return np.full(grid.cost_bins - 1, np.inf)
    edges: FloatArray = np.quantile(used, np.arange(1, grid.cost_bins) / grid.cost_bins)
    return edges


def draw_k(ks: int, n: int, seed: int) -> IntArray:
    """Which of ``ks`` values of k each training event gets. Not the stream of ``simulate``."""
    return np.random.default_rng([seed, 1]).integers(0, ks, n, dtype=np.intp)


def splits(parts: int, ks: int) -> FloatArray:
    """All ways to share a total weight over ``ks`` values of k in steps of 1 / ``parts``."""
    rows = [x for x in itertools.product(range(parts + 1), repeat=ks) if sum(x) == parts]
    out: FloatArray = np.array(rows) / parts
    return out


class Candidate(NamedTuple):
    """A trained MDP with its scores on the tuning events, one per k."""

    policy: MDP
    fuel: FloatArray
    risk: FloatArray
    burns: FloatArray
    fallback: FloatArray  #: burns that a fallback of thin bins decided


def search_mdps(
    train: Table,
    which: IntArray,
    tune: Sequence[Table],
    shares: FloatArray,
    cap: float,
    grid: Grid,
    inflation: float,
    goal: float,
    with_dilution: bool,
    hours: FloatArray,
    only_reached: bool = False,
) -> list[Candidate]:
    """Train 15 MDPs per row of ``shares``, for one setting and one version of the state.

    Event i of ``train`` was seen at the k number ``which[i]``. ``tune`` has one table per k.
    The risk at k number j has the weight 10**x * shares[row, j]. x is searched from 1 to 11
    (both ends, then 13 bisection steps) towards a largest risk over all k equal to ``cap``.
    With ``only_reached``, every policy is improved by ``reached`` before it is scored.
    """
    edges = cost_edges(train, grid)
    repeat = (grid.cost_bins + 1) * (len(grid.dilution_edges) + 1 if with_dilution else 1)
    # Bins too thin to learn from: burn from Pc = 1e-4 on.
    fixed = np.arange(grid.pc_bins) >= 5 * grid.pc_per_decade

    def states_of(t: Table) -> IntArray:
        # One update at a time and as int32, because a study has millions of events.
        rows = (
            state(grid, t.pc[i], t.cost[i], t.s[i] if with_dilution else None, edges)
            for i in range(len(t.pc))
        )
        return np.stack([x.astype(np.int32) for x in rows])

    states, tuning = states_of(train), [states_of(t) for t in tune]
    level = levels(states, repeat, train.weight, grid.pc_bins)
    possible = train.cost > 0.0
    found: list[Candidate] = []

    def largest_risk(x: float, share: FloatArray) -> float:
        weight = 10**x * share[which]
        wait = weight * train.wait

        def burn(i: int) -> FloatArray:
            out: FloatArray = WEIGHT_UNIT * train.cost[i] + weight * train.risk[i]
            return out

        learned = induct(states, repeat, burn, wait, train.weight, possible, fixed, level)
        if only_reached:
            learned = reached(learned, level, states, burn, wait, train.weight, possible)
        policy = MDP(learned, level, grid, edges, inflation, goal, with_dilution, hours)
        scores = [score(learned, level, x, t) for x, t in zip(tuning, tune, strict=True)]
        found.append(Candidate(policy, *np.array(scores).T))
        return float(np.max(found[-1].risk))

    for share in shares:
        low, high = 1.0, 11.0
        largest_risk(low, share)
        largest_risk(high, share)
        for _ in range(13):
            middle = 0.5 * (low + high)
            if largest_risk(middle, share) > cap:
                low = middle
            else:
                high = middle
    return found


class Mixture(NamedTuple):
    """Use candidate ``second`` with chance ``share`` and ``first`` otherwise."""

    first: int
    second: int
    share: float
    met: bool  #: whether the cap is met at every k


def mix(fuel: FloatArray, risk: FloatArray, cap: float) -> Mixture:
    """Cheapest mixture of two candidates whose risk is at most ``cap`` at every k.

    ``fuel`` (m,) is the mean over all k, and ``risk`` has the shape (m, ks). If nothing meets the
    cap, the mixture with the lowest largest risk is returned, with ``met=False``.
    """
    best, least = (np.inf, 0, 0, 0.0), (np.inf, 0, 0, 0.0)
    pairs = list(itertools.combinations(range(risk.shape[1]), 2))
    for i in range(len(fuel)):
        # Along the way from i to j the risk at each k is a straight line.
        step, room = risk[i:] - risk[i], cap - risk[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            at = room / step
        blocked = (step == 0.0) & (room < 0.0)
        low = np.where(blocked, np.inf, np.where(step < 0.0, at, 0.0)).max(axis=1)
        high = np.where(step > 0.0, at, 1.0).min(axis=1)
        low, high = np.maximum(low, 0.0), np.minimum(high, 1.0)
        share = np.where(fuel[i:] < fuel[i], high, low)
        total = np.where(
            low <= high, fuel[i] + np.minimum(share, 1.0) * (fuel[i:] - fuel[i]), np.inf
        )
        j = int(np.argmin(total))
        if total[j] < best[0]:
            best = (float(total[j]), i, i + j, float(share[j]))
        if best[0] < np.inf:
            continue
        # The largest of several lines is lowest at an end or where two of them cross.
        ends = [np.zeros(len(step)), np.ones(len(step))]
        for a, b in pairs:
            with np.errstate(divide="ignore", invalid="ignore"):
                cross = (risk[i, a] - risk[i, b]) / (step[:, b] - step[:, a])
            ends.append(np.clip(np.nan_to_num(cross, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0))
        shares = np.array(ends)
        worst = (risk[i] + shares[..., None] * step).max(axis=2)
        w, j = divmod(int(np.argmin(worst)), len(step))
        if worst[w, j] < least[0]:
            least = (float(worst[w, j]), i, i + j, float(shares[w, j]))
    met = best[0] < np.inf
    _, first, second, chance = best if met else least
    return Mixture(first, second, chance, met)
