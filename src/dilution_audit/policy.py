"""Burn sizes, static rules, and the evaluator that runs any policy on simulated events."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

from dilution_audit.pc import FloatArray, dilution_coordinate_many, pc_circle_many
from dilution_audit.scenario import Events, Observed

BoolArray = NDArray[np.bool_]


def burn_size(miss: FloatArray, cov: FloatArray, hbr: FloatArray, goal: float) -> FloatArray:
    """Shortest move along x, in km, that brings Pc down to ``goal``; 0 if Pc is not above it.

    ``miss`` (n, 2), ``cov`` (n, 2, 2) and ``hbr`` (n,) describe n events. The sign is the
    direction. Pc is log-concave along a line, so there is exactly one way out on each side.
    """
    _check_goal(goal)
    out = np.zeros(len(hbr))
    i = np.flatnonzero(_pc(miss, cov, hbr) > goal)
    right = _way_out(miss[i], cov[i], hbr[i], goal, 1.0)
    left = _way_out(miss[i], cov[i], hbr[i], goal, -1.0)
    out[i] = np.where(left < right, -left, right)
    return out


def _check_goal(goal: float) -> None:
    if not 1e-12 <= goal < 1.0:
        raise ValueError("goal must be a probability from 1e-12 to below 1")


def _in_chunks(
    function: Callable[[FloatArray, FloatArray, FloatArray], FloatArray],
) -> Callable[[FloatArray, FloatArray, FloatArray], FloatArray]:
    """The functions for many events need 5 kB per event, so give them 20,000 at a time."""

    def chunked(miss: FloatArray, cov: FloatArray, hbr: FloatArray) -> FloatArray:
        out = np.empty(len(hbr))
        for i in range(0, len(hbr), 20_000):
            j = slice(i, i + 20_000)
            out[j] = function(miss[j], cov[j], hbr[j])
        return out

    return chunked


_pc = _in_chunks(pc_circle_many)
_dilution = _in_chunks(dilution_coordinate_many)


def _way_out(
    miss: FloatArray, cov: FloatArray, hbr: FloatArray, goal: float, sign: float
) -> FloatArray:
    """Distance along ``sign * x`` at which Pc falls to ``goal``, for events above it."""
    # Small-target formula: Pc = peak * exp(-(a d^2 + 2 b d + c) / 2) at distance d.
    w = np.linalg.inv(cov + (hbr**2 / 4.0)[:, None, None] * np.eye(2))
    a = w[:, 0, 0]
    b = sign * (w[:, 0] * miss).sum(axis=1)
    c = np.einsum("ni,nij,nj->n", miss, w, miss)
    peak = hbr**2 / 2.0 * np.sqrt(np.linalg.det(w))
    c = c - 2.0 * np.log(np.maximum(peak / goal, 1.0))
    x = (np.sqrt(np.maximum(b * b - a * c, 0.0)) - b) / a
    # 12 sigma beyond the disc, Pc is below 1e-32.
    low, high = np.zeros(len(hbr)), np.abs(miss[:, 0]) + hbr + 12.0 * np.sqrt(cov[:, 0, 0])
    x = np.where((x > 0.0) & (x < high), x, 0.5 * high)
    last, todo = np.full(len(hbr), np.inf), np.arange(len(hbr))
    # Newton steps with the slope of the formula, and bisection where they do not help.
    while len(todo):
        t, at = todo, miss[todo].copy()
        at[:, 0] += sign * x[t]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            f = np.log(_pc(at, cov[t], hbr[t])) - np.log(goal)
            step = x[t] + f / (a[t] * x[t] + b[t])
        low[t], high[t] = np.where(f > 0.0, x[t], low[t]), np.where(f > 0.0, high[t], x[t])
        done = (np.abs(f) < 1e-9) | (high[t] - low[t] < 1e-12 * high[t])
        good = (step > low[t]) & (step < high[t]) & (np.abs(f) < 0.5 * last[t])
        x[t] = np.where(done, x[t], np.where(good, step, 0.5 * (low[t] + high[t])))
        last[t] = np.abs(f)
        todo = t[~done]
    return x


class Policy(Protocol):
    """Anything that can say when to burn and how far.

    Both methods get the updates up to now and must give the same answer for the same data. After
    a burn, all estimates in ``seen`` include the move. ``size`` is asked only about the events
    for which ``burn`` said yes, and possibly with a different reported covariance, to separate
    the two errors: do not carry it over.
    """

    def burn(self, seen: Observed) -> BoolArray:
        """(n,): burn now?"""

    def size(self, seen: Observed) -> FloatArray:
        """One number per event in ``seen``: move along x in km, with a sign. 0 means no burn."""


@dataclass(frozen=True)
class Rule:
    """Burn at the first update at or after ``cutoff`` hours where Pc is at least ``threshold``.

    The rule multiplies the reported sigma by ``inflation`` and sizes burns to a Pc of ``goal``.
    """

    cutoff: float
    threshold: float
    inflation: float = 1.0
    goal: float = 10**-5.5

    def __post_init__(self) -> None:
        if not 0.0 < self.cutoff < np.inf:
            raise ValueError("cutoff must be a positive number of hours")
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError("threshold must be a probability above 0")
        if not 0.0 < self.inflation < np.inf:
            raise ValueError("inflation must be positive and finite")
        _check_goal(self.goal)

    def burn(self, seen: Observed) -> BoolArray:
        if seen.hours[-1] > self.cutoff:
            return np.zeros(len(seen.hbr), dtype=bool)
        burn: BoolArray = (
            _pc(seen.miss[:, -1], self.inflation**2 * seen.cov[:, -1], seen.hbr) >= self.threshold
        )
        return burn

    def size(self, seen: Observed) -> FloatArray:
        cov = self.inflation**2 * seen.cov[:, -1]
        return burn_size(seen.miss[:, -1], cov, seen.hbr, self.goal)


class Outcome(NamedTuple):
    """Result per event. Average with ``events.mean``, never with ``np.mean``."""

    fuel: FloatArray  #: (n,), km/s
    risk: FloatArray  #: (n,), true Pc after the last decision


def evaluate(
    policy: Policy,
    events: Events,
    k: float | tuple[float, float] = 1.0,
    size_k: float | tuple[float, float] | None = None,
    burns: int = 1,
) -> Outcome:
    """Run a policy that sees sigma wrong by the factor ``k``, and score it with the truth.

    With ``size_k``, burns are sized from a covariance that is wrong by ``size_k`` instead, while
    the decision still uses ``k``. ``burns`` is the largest number of burns per event.
    Fuel is |move| / lead time, so it is meant for ratios.
    """
    if burns < 1:
        raise ValueError("burns must be at least 1")
    n, last = len(events.hbr), len(events.hours) - 1
    decide = events.observed(k)
    act = None if size_k is None or size_k == k else events.observed(size_k)
    fuel, move = np.zeros(n), np.zeros(n)
    count, end = np.zeros(n, dtype=int), np.full(n, last)

    def size_of(who: NDArray[np.intp], reported: Observed) -> FloatArray:
        seen = Observed(
            reported.hours, *(x[who] for x in (reported.hbr, reported.miss, reported.cov))
        )
        size = np.asarray(policy.size(_after(seen, move[who])), dtype=float)
        if size.shape != who.shape or not np.isfinite(size).all():
            raise ValueError("size must return one finite number per event")
        return size

    for i, hours in enumerate(events.hours):
        now = decide.until(hours)
        seen = _after(now, move)
        burn = np.asarray(policy.burn(seen))
        if burn.shape != (n,) or burn.dtype != bool:
            raise ValueError("burn must return one bool per event")
        who = np.flatnonzero(burn & (count < burns))
        size = size_of(who, now) if len(who) else np.zeros(0)
        who, size = who[size != 0.0], size[size != 0.0]
        if act is not None and len(who):
            size = size_of(who, act.until(hours))
            who, size = who[size != 0.0], size[size != 0.0]
        fuel[who] += np.abs(size) / (3600.0 * hours)
        move[who] += size
        count[who] += 1
        end[who[count[who] == burns]] = i
    # Once no burn is left, later updates change nothing, so the risk is known at that point.
    row = np.arange(n)
    miss = events.estimate[row, end]
    miss[:, 0] += move
    return Outcome(fuel, _pc(miss, events.true_cov[row, end], events.hbr))


def _after(seen: Observed, move: FloatArray) -> Observed:
    if not move.any():
        return seen
    miss = seen.miss.copy()
    miss[..., 0] += move[:, None]
    return replace(seen, miss=miss)
