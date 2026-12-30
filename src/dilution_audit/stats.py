"""The registered statistics of the study: fuel at equal risk, intervals, verdicts, the split.

Every function works on finished numbers, one value per pair of seeds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from dilution_audit.pc import FloatArray

MARGIN = 1.05  #: H1: the rule needs at most this many times the fuel of the MDP
ALLOWED_RISK = 1.10  #: risk of a valid side, in units of the cap
CELLS = 12  #: headline cells that are judged together


class Moved(NamedTuple):
    share: float
    fuel: float
    missed: bool  #: no point of the line has its largest risk at the cap


def equal_risk(fuel: FloatArray, risk: FloatArray, share: float, cap: float) -> Moved:
    """Move a mixture along its own line until its largest risk over all k equals ``cap``.

    ``fuel`` (2,) and ``risk`` (2, ks) belong to the two candidates, and ``share`` is the chance
    of the second. The line may leave the range from 0 to 1. Of two solutions the nearer one is
    taken. Without a solution it is the point with the lowest largest risk. A single candidate
    stays where it is.
    """
    step = risk[1] - risk[0]
    if share in (0.0, 1.0) or (fuel[0] == fuel[1] and not step.any()):
        return Moved(share, float(fuel[0] + share * (fuel[1] - fuel[0])), False)

    def largest(w: FloatArray) -> FloatArray:
        out: FloatArray = (risk[0] + w[:, None] * step).max(axis=1)
        return out

    with np.errstate(divide="ignore", invalid="ignore"):
        w = (cap - risk[0]) / step
        i, j = np.triu_indices(len(step), 1)
        cross = (risk[0, i] - risk[0, j]) / (step[j] - step[i])
    w = w[np.isfinite(w)]
    w = w[largest(w) <= cap * (1.0 + 1e-9)]
    if len(w):
        best = float(w[np.argmin(np.abs(w - share))])
    else:
        # The largest of several lines is lowest where two of them cross, or it is flat.
        cross = np.append(cross[np.isfinite(cross)], share)
        best = float(cross[np.argmin(largest(cross))])
    return Moved(best, float(fuel[0] + best * (fuel[1] - fuel[0])), not len(w))


class Interval(NamedTuple):
    mean: float
    low: float
    high: float


def t_interval(x: FloatArray, level: float = 0.95) -> Interval:
    """Two-sided t interval of the mean of one value per pair of seeds."""
    mean, error = float(np.mean(x)), float(np.std(x, ddof=1)) / len(x) ** 0.5
    half = float(stats.t.ppf(0.5 + level / 2.0, len(x) - 1)) * error
    return Interval(mean, mean - half, mean + half)


def upper_bound(x: FloatArray, level: float = 0.95) -> float:
    """Upper end of a one-sided t interval."""
    return t_interval(x, 2.0 * level - 1.0).high


def ratio_interval(rule: FloatArray, mdp: FloatArray) -> Interval:
    """Q = rule / mdp with its 95% interval, computed on the logarithm."""
    if not (np.all(rule > 0.0) and np.all(mdp > 0.0)):
        raise ValueError("fuel must be positive in every pair")
    return Interval(*np.exp(t_interval(np.log(rule / mdp))).tolist())


def valid(risk: FloatArray, met: NDArray[np.bool_], cap: float) -> bool:
    """Whether one side kept to the cap: ``risk`` (pairs, ks) before the move, ``met`` (pairs,)."""
    bounds = [upper_bound(risk[:, j]) for j in range(risk.shape[1])]
    return bool(met.all()) and max(bounds) <= ALLOWED_RISK * cap


Verdict = Literal["supported", "refuted", "inconclusive", "not tested"]


def verdict(intervals: Sequence[Interval], ok: bool) -> Verdict:
    """H1 from the interval of Q in every generator. ``ok``: whether every side is valid."""
    if not ok:
        return "not tested"
    if all(q.high <= MARGIN for q in intervals):
        return "supported"
    if any(q.low > MARGIN for q in intervals):
        return "refuted"
    return "inconclusive"


class Split(NamedTuple):
    """Added risk (or fuel) in both orders, one value per pair of seeds."""

    decision_first: FloatArray
    sizing_second: FloatArray
    sizing_first: FloatArray
    decision_second: FloatArray
    interaction: FloatArray

    @property
    def decision(self) -> FloatArray:
        return 0.5 * (self.decision_first + self.decision_second)

    @property
    def sizing(self) -> FloatArray:
        return 0.5 * (self.sizing_first + self.sizing_second)

    @property
    def sizing_share(self) -> float:
        """Mean sizing part over the mean added risk."""
        return float(self.sizing.mean() / (self.sizing + self.decision).mean())


def split(rr: FloatArray, rt: FloatArray, tr: FloatArray, tt: FloatArray) -> Split:
    """``rt``: the decision uses the reported covariance and the burn size the true one."""
    return Split(rt - tt, rr - rt, tr - tt, rr - tr, rr - rt - tr + tt)


def claim(s: Split) -> Literal["burn size", "decision", "no clear difference"]:
    """Which error adds more risk in one headline cell. Both orders must agree.

    The named part must also be above zero itself: an error that lowers the risk adds none.
    """

    def clear(*parts: FloatArray) -> bool:
        return all(t_interval(x, 1.0 - 0.05 / CELLS).low > 0.0 for x in parts)

    first, second = s.sizing_second - s.decision_first, s.sizing_first - s.decision_second
    if clear(first, second, s.sizing_second, s.sizing_first):
        return "burn size"
    if clear(-first, -second, s.decision_first, s.decision_second):
        return "decision"
    return "no clear difference"


class Judged(NamedTuple):
    adopt: tuple[str, ...]
    unresolved: tuple[str, ...]  #: not adopted, but the fuel rose or the fallback decides a lot


GAIN = 0.01  #: a doubling that saves this much fuel is adopted
THIN = 0.10  #: a larger share of burns decided by the fallback means too few training events


def judge(gains: Mapping[str, Sequence[float]], fallback: Mapping[str, float]) -> Judged:
    """One round of a convergence check. ``gains``: fuel saved by each doubling, per generator."""
    adopt = tuple(axis for axis, g in gains.items() if max(g) >= GAIN)
    return Judged(
        adopt,
        tuple(
            a
            for a, g in gains.items()
            if a not in adopt and (fallback[a] > THIN or min(g) <= -GAIN)
        ),
    )


def events_needed(widths: FloatArray, blocks: int, target: float = 0.02) -> int:
    """Blocks of events for the main run: twice what the widest pilot result asks for.

    Always more than ``blocks``, because the pilot has to use fewer events than the main run.
    """
    if not np.isfinite(widths).all():
        raise ValueError("every width must be finite")
    return max(
        blocks + 1, int(np.ceil(2.0 * blocks * (float(np.max(widths)) / target) ** 2 - 1e-9))
    )
