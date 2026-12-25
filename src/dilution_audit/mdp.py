"""A Markov decision process without memory, solved by backward induction on binned states."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from dilution_audit.pc import FloatArray, dilution_coordinate_many, pc_circle_many
from dilution_audit.policy import BoolArray, burn_size
from dilution_audit.scenario import Observed

IntArray = NDArray[np.signedinteger[Any]]


@dataclass(frozen=True)
class Grid:
    """Bins of the state: Pc from 1e-9 to 1, the cost of a burn now, and the dilution coordinate."""

    pc_per_decade: int = 3
    cost_bins: int = 4  #: plus one for "no burn possible"
    dilution_edges: tuple[float, ...] = (-0.3, 0.0, 0.3)

    @property
    def pc_bins(self) -> int:
        return 9 * self.pc_per_decade

    def doubled(self, axis: Literal["pc", "cost", "dilution"]) -> Grid:
        if axis == "pc":
            return replace(self, pc_per_decade=2 * self.pc_per_decade)
        if axis == "cost":
            return replace(self, cost_bins=2 * self.cost_bins)
        if not self.dilution_edges:
            raise ValueError("this grid has no dilution bins to double")
        e = np.array(self.dilution_edges)
        finer = np.sort(np.r_[2.0 * e[0], e, 0.5 * (e[1:] + e[:-1]), 2.0 * e[-1]])
        return replace(self, dilution_edges=tuple(finer.tolist()))


def state(
    grid: Grid, pc: FloatArray, cost: FloatArray, s: FloatArray | None, cost_edges: FloatArray
) -> IntArray:
    """Number of the bin. The states of one Pc bin are neighbours. ``s=None``: no dilution."""
    decades = np.log10(np.maximum(pc, 1e-9)) + 9.0
    out: IntArray = np.minimum((decades * grid.pc_per_decade).astype(np.intp), grid.pc_bins - 1)
    out = out * (grid.cost_bins + 1) + np.where(cost > 0.0, 1 + np.digitize(cost, cost_edges), 0)
    if s is not None:
        out = out * (len(grid.dilution_edges) + 1) + np.digitize(s, grid.dilution_edges)
    return out


def levels(
    states: IntArray, repeat: int, weight: FloatArray, pc_bins: int, min_count: float = 200.0
) -> IntArray:
    """What decides in each state: 0 its own events, 1 those of its Pc bin, 2 the fixed rule.

    Own events are used if they count like at least ``min_count`` equal ones: (sum w)^2 / sum w^2.
    """

    weight = np.asarray(weight, dtype=float)

    def enough(x: IntArray, size: int) -> BoolArray:
        total = np.bincount(x, weight, size)
        # The small factor keeps 200 equal weights at 200 despite rounding.
        full: BoolArray = total**2 * (1 + 1e-9) >= min_count * np.bincount(x, weight**2, size)
        return full & (total > 0.0) if min_count > 0.0 else full

    out = np.empty((len(states), pc_bins * repeat), dtype=np.intp)
    for i, x in enumerate(states):
        own, pc_bin = enough(x, pc_bins * repeat), enough(x // repeat, pc_bins)
        out[i] = np.where(own, 0, np.where(np.repeat(pc_bin, repeat), 1, 2))
    return out


def induct(
    states: IntArray,
    repeat: int,
    burn: Callable[[int], FloatArray],
    wait: FloatArray,
    weight: FloatArray,
    possible: BoolArray,
    fallback: BoolArray,
    level: IntArray,
) -> BoolArray:
    """Train from the last update back to the first. Returns "burn?" per update and state.

    ``states`` and ``possible`` have the shape (updates, events). ``burn(i)`` is the total cost of
    every event if the burn happens at update i, and ``wait`` if no burn ever happens. ``repeat``
    is the number of states per Pc bin, and ``fallback`` the fixed rule per Pc bin.
    """
    size = len(fallback) * repeat
    policy = np.empty((len(states), size), dtype=bool)
    cost = np.asarray(wait, dtype=float)
    for i in reversed(range(len(states))):
        now = burn(i)
        gain = np.bincount(states[i], np.where(possible[i], (now - cost) * weight, 0.0), size)
        pc_bin = np.repeat(gain.reshape(-1, repeat).sum(axis=1), repeat)
        policy[i] = np.choose(level[i], [gain < 0.0, pc_bin < 0.0, np.repeat(fallback, repeat)])
        cost = np.where(policy[i][states[i]] & possible[i], now, cost)
    return policy


def reached(
    policy: BoolArray,
    level: IntArray,
    states: IntArray,
    burn: Callable[[int], FloatArray],
    wait: FloatArray,
    weight: FloatArray,
    possible: BoolArray,
    min_count: float = 200.0,
    passes: int = 20,
) -> BoolArray:
    """Improve a trained policy with the events that really get to each update.

    ``induct`` also learns from events that an earlier update has already burned. Each pass goes
    from the first update to the last and decides every state again, from the events not burned
    before. States that were decided by a fallback, or that now have fewer than ``min_count``
    events, keep their decision. The cost of the training events can only fall. It stops when a pass
    changes nothing, or after ``passes`` passes.
    """
    policy, weight = policy.copy(), np.asarray(weight, dtype=float)
    size = policy.shape[1]
    for _ in range(passes):
        before = policy.copy()
        # later[i]: cost of every event if it waits at update i and then follows the policy.
        later = [np.asarray(wait, dtype=float)]
        for i in reversed(range(1, len(states))):
            later.append(np.where(policy[i][states[i]] & possible[i], burn(i), later[-1]))
        free = np.ones(len(wait), dtype=bool)
        for i, x in enumerate(states):
            w = np.where(free, weight, 0.0)
            gain = np.bincount(x, np.where(possible[i], (burn(i) - later.pop()) * w, 0.0), size)
            own = levels(x[None], 1, w, size, min_count)[0] == 0
            policy[i] = np.where(own & (level[i] == 0), gain < 0.0, policy[i])
            free &= ~(policy[i][x] & possible[i])
        if np.array_equal(policy, before):
            break
    return policy


@dataclass(frozen=True, eq=False)
class MDP:
    """A trained policy. It decides from the current update only."""

    table: BoolArray  #: (updates, states): burn?
    level: IntArray  #: (updates, states): see ``levels``
    grid: Grid
    cost_edges: FloatArray  #: km/s
    inflation: float
    goal: float
    dilution: bool  #: whether the state has the dilution coordinate
    hours: FloatArray  #: the updates it was trained on

    def burn(self, seen: Observed) -> BoolArray:
        now = np.flatnonzero(self.hours == seen.hours[-1])
        if len(now) != 1:
            raise ValueError(f"the policy was not trained for {seen.hours[-1]} h")
        miss, cov = seen.miss[:, -1], self.inflation**2 * seen.cov[:, -1]
        cost = np.abs(self.size(seen)) / (3600.0 * seen.hours[-1])
        s = np.zeros(len(cost)) if self.dilution else None
        if s is not None:  # slow, so only where a burn is possible
            j = np.flatnonzero(cost)
            s[j] = dilution_coordinate_many(miss[j], cov[j], seen.hbr[j])
        x = state(self.grid, pc_circle_many(miss, cov, seen.hbr), cost, s, self.cost_edges)
        burn: BoolArray = self.table[now[0]][x] & (cost > 0.0)
        return burn

    def size(self, seen: Observed) -> FloatArray:
        cov = self.inflation**2 * seen.cov[:, -1]
        return burn_size(seen.miss[:, -1], cov, seen.hbr, self.goal)
