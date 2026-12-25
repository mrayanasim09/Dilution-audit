import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from dilution_audit import Events, Observed, scale, simulate
from dilution_audit.pc import pc_circle_many
from dilution_audit.policy import Outcome, Policy, Rule, burn_size, evaluate

GOAL = 10**-5.5


def moved(miss: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = miss.copy()
    out[..., 0] += x
    return out


# ---------------------------------------------------------------- burn size


@pytest.mark.parametrize("generator", ["G-A", "G-B"])
@pytest.mark.parametrize("cdm", [0, 8])
@pytest.mark.parametrize(("k", "goal"), [(0.5, GOAL), (1.0, GOAL), (4.0, 1e-4)])
def test_burn_size_brings_pc_to_the_goal(generator: str, cdm: int, k: float, goal: float) -> None:
    events = simulate(generator, 4_000, seed=5)
    miss, cov, hbr = events.estimate[:, cdm], scale(events.true_cov[:, cdm], k), events.hbr
    x = burn_size(miss, cov, hbr, goal)
    before = pc_circle_many(miss, cov, hbr)
    np.testing.assert_array_equal(x != 0.0, before > goal)
    i = np.flatnonzero(x)
    assert len(i) > 30
    miss, cov, hbr, x = miss[i], cov[i], hbr[i], x[i]
    np.testing.assert_allclose(pc_circle_many(moved(miss, x), cov, hbr), goal, rtol=1e-6)
    far = before[i] > 1.001 * goal
    assert np.all(pc_circle_many(moved(miss, 0.99 * x), cov, hbr)[far] > goal)
    # The way out on the other side is not shorter: there, Pc is still above the goal.
    assert np.all(pc_circle_many(moved(miss, -0.999 * x), cov, hbr)[far] > goal)


def test_burn_size_edge_cases() -> None:
    def size(miss: tuple[float, float], sigma: float, goal: float = GOAL) -> float:
        cov = np.eye(2)[None] * sigma**2
        return float(burn_size(np.array([miss]), cov, np.array([0.015]), goal)[0])

    assert size((50.0, 0.0), 1.0) == 0.0  # Pc already below the goal
    assert size((0.0, 0.0), 100.0, 1e-4) == 0.0  # the peak itself is below the goal
    inside = size((0.005, 0.0), 0.00015)  # inside the disc, sigma 1% of the radius
    assert 0.010 < inside < 0.011
    assert size((0.0, 0.0), 1.0) > 0.0  # both ways are equally long
    assert size((0.1, 0.0), 1.0) == pytest.approx(-size((-0.1, 0.0), 1.0), rel=1e-9)
    assert burn_size(np.empty((0, 2)), np.empty((0, 2, 2)), np.empty(0), GOAL).shape == (0,)
    for goal in (0.0, 1.0, np.nan):
        with pytest.raises(ValueError, match="goal"):
            size((0.1, 0.0), 1.0, goal)


# ---------------------------------------------------------------- rules


def observed(hours: list[float], miss_x: list[list[float]], sigma: float = 1.0) -> Observed:
    x = np.array(miss_x)
    cov = np.broadcast_to(np.eye(2) * sigma**2, (*x.shape, 2, 2))
    return Observed(
        np.array(hours), np.full(len(x), 0.015), np.stack([x, np.zeros_like(x)], -1), cov
    )


def test_rule_waits_for_cutoff_and_threshold() -> None:
    seen = observed([32.0, 24.0], [[0.1, 0.1], [9.0, 9.0]])
    assert Rule(24.0, 1e-5).burn(seen).tolist() == [True, False]
    assert Rule(24.0, 1e-5).burn(seen.until(32)).tolist() == [False, False]
    pc = float(pc_circle_many(seen.miss[:1, 1], seen.cov[:1, 1], seen.hbr[:1])[0])
    assert Rule(24.0, pc).burn(seen)[0]
    assert not Rule(24.0, np.nextafter(pc, 1)).burn(seen)[0]
    wide = replace(seen, cov=4.0 * seen.cov)
    np.testing.assert_array_equal(Rule(24, 1e-5, 2.0).size(seen), Rule(24, 1e-5).size(wide))
    assert Rule(24.0, 0.5 * pc, 2.0).burn(seen)[0] == Rule(24.0, 0.5 * pc).burn(wide)[0]
    assert Rule(24.0, 1e-9, 4.0).burn(seen)[1] != Rule(24.0, 1e-9).burn(seen)[1]


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        *(("cutoff", x) for x in (np.nan, np.inf, 0.0)),
        *(("threshold", x) for x in (np.nan, 0.0, 1.1)),
        *(("inflation", x) for x in (np.nan, 0.0, -2.0)),
        *(("goal", x) for x in (np.nan, 0.0, 1.0)),
    ],
)
def test_bad_rules_raise(name: str, bad: float) -> None:
    good = {"cutoff": 24.0, "threshold": 1e-4, "inflation": 1.0, "goal": 1e-5}
    with pytest.raises(ValueError, match=name):
        Rule(**(good | {name: bad}))


def test_rule_is_kuhl_algorithm_4() -> None:
    """The rule-based planner of Kuhl et al. (arXiv:2501.02667), as a loop over the updates."""
    rng, n, hours = np.random.default_rng(7), 2_000, np.arange(72.0, 0.0, -8.0)
    # In the manner of their Algorithm 7: growth backwards in time and independent draws.
    growth = 1.05 * (1.0 + rng.uniform(0.05, 0.3, (n, 9)) * (rng.random((n, 9)) < 0.5))
    var = np.cumprod(growth, axis=1)[:, ::-1, None] * np.array([1.0, 0.0016])
    truth = rng.normal(size=(n, 1, 2)) * np.array([3.0, 0.1])
    miss = truth + rng.normal(size=(n, 9, 2)) * np.sqrt(var)
    seen = Observed(hours, rng.uniform(0.01, 0.02, n), miss, var[..., None] * np.eye(2))
    pc = np.stack([pc_circle_many(miss[:, i], seen.cov[:, i], seen.hbr) for i in range(9)], 1)
    for cutoff in hours:
        ours = np.stack([Rule(cutoff, 1e-5).burn(seen.until(t)) for t in hours], 1)
        for event in range(n):
            first = None
            for i, t in enumerate(hours):
                if t <= cutoff and pc[event, i] > 1e-5:
                    first = i
                    break
            assert first == (int(ours[event].argmax()) if ours[event].any() else None)


# ---------------------------------------------------------------- evaluator


def plain_loop(
    rule: Rule, events: Events, k: object, size_k: object, burns: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same as ``evaluate`` for a rule, one event at a time."""

    def pc(miss: np.ndarray, cov: np.ndarray, hbr: float) -> float:
        return float(pc_circle_many(miss[None], cov[None], np.array([hbr]))[0])

    def size(miss: np.ndarray, cov: np.ndarray, hbr: float) -> float:
        return float(burn_size(miss[None], cov[None], np.array([hbr]), rule.goal)[0])

    n = len(events.hbr)
    fuel, risk, count = np.zeros(n), np.zeros(n), np.zeros(n, int)
    for e in range(n):
        shift, end = np.zeros(2), 8
        for i, t in enumerate(events.hours):
            miss, true, hbr = events.estimate[e, i] + shift, events.true_cov[e, i], events.hbr[e]
            d = scale(true, k) * rule.inflation**2  # type: ignore[arg-type]
            b = scale(true, size_k) * rule.inflation**2  # type: ignore[arg-type]
            if t > rule.cutoff or pc(miss, d, hbr) < rule.threshold or size(miss, d, hbr) == 0:
                continue
            if (x := size(miss, b, hbr)) == 0:
                continue
            fuel[e] += abs(x) / (3600.0 * t)
            shift = shift + np.array([x, 0.0])
            count[e] += 1
            if count[e] == burns:
                end = i
                break
        risk[e] = pc(events.estimate[e, end] + shift, events.true_cov[e, end], events.hbr[e])
    return fuel, risk, count


@pytest.mark.parametrize(
    ("k", "size_k", "burns"),
    [(1.0, None, 1), (0.5, None, 1), (0.5, 1.0, 1), (1.0, 0.5, 2), ((0.5, 1.0), 1.0, 2)],
)
def test_evaluate_matches_a_plain_loop(k: object, size_k: object, burns: int) -> None:
    events = simulate("G-B", 600, seed=6, radius=(0.02, 0.04))
    rule = Rule(72.0, 1e-5, 1.41, 1e-4)
    out = evaluate(rule, events, k, size_k, burns)  # type: ignore[arg-type]
    fuel, risk, count = plain_loop(rule, events, k, k if size_k is None else size_k, burns)
    assert np.sum(count > 0) > 20
    assert burns == 1 or np.sum(count == 2) > 5
    np.testing.assert_allclose(out.fuel, fuel, rtol=1e-9)
    np.testing.assert_allclose(out.risk, risk, rtol=1e-7)


def test_equal_k_equals_the_plain_run() -> None:
    events = simulate("G-A", 2_000, seed=6)
    plain, split = (evaluate(Rule(24, 1e-4), events, 0.5, s) for s in (None, 0.5))
    np.testing.assert_array_equal(plain.fuel, split.fuel)
    np.testing.assert_array_equal(plain.risk, split.risk)


class Stub:
    """Always burns, by a size that depends on the reported sigma and on the time."""

    def __init__(self, size: Callable[[float, float], float]) -> None:
        self.rule, self.seen = size, list[Observed]()

    def burn(self, seen: Observed) -> np.ndarray:
        self.seen.append(seen)
        return np.ones(len(seen.hbr), bool)

    def size(self, seen: Observed) -> np.ndarray:
        sigma = math.sqrt(seen.cov[0, -1, 0, 0])
        return np.full(len(seen.hbr), self.rule(sigma, float(seen.hours[-1])))


@pytest.fixture
def one_event() -> Events:
    return Events(
        hours=np.array([16.0, 8.0]),
        hbr=np.array([0.015]),
        weight=np.ones(1),
        estimate=np.array([[[0.5, 0.01], [0.7, 0.02]]]),
        true_cov=np.array([np.diag([1.0, 0.01]), np.diag([0.5, 0.005])])[None],
        true_miss=np.zeros((1, 2)),
        reach=4.0,
    )


def test_second_burn_by_hand(one_event: Events) -> None:
    def risk(x: float, i: int) -> float:
        at = np.array([[one_event.estimate[0, i, 0] + x, one_event.estimate[0, i, 1]]])
        return float(pc_circle_many(at, one_event.true_cov[:, i], one_event.hbr)[0])

    stub = Stub(lambda sigma, t: 1.0 if t == 16.0 else -2.0)
    two, one = evaluate(stub, one_event, burns=2), evaluate(stub, one_event)
    assert two.fuel[0] == pytest.approx(1 / (3600 * 16) + 2 / (3600 * 8), rel=1e-12)
    assert two.risk[0] == pytest.approx(risk(-1.0, 1), rel=1e-12)
    assert one.fuel[0] == pytest.approx(1 / (3600 * 16), rel=1e-12)
    assert one.risk[0] == pytest.approx(risk(1.0, 0), rel=1e-12)
    # A second burn is allowed but does not happen: the policy still watched until 8 h.
    first = evaluate(Stub(lambda sigma, t: float(t == 16.0)), one_event, burns=2)
    assert first.risk[0] == pytest.approx(risk(1.0, 1), rel=1e-12)


def test_both_sizes_must_be_nonzero(one_event: Events) -> None:
    small = Stub(lambda sigma, t: float(sigma < 0.6))  # a size only where sigma is reported small
    waited = pc_circle_many(one_event.estimate[:, 1], one_event.true_cov[:, 1], one_event.hbr)
    for k, size_k in ((0.5, 1.5), (1.5, 0.5)):
        out = evaluate(small, one_event, k, size_k)
        assert out.fuel[0] == 0.0
        assert out.risk[0] == waited[0]
    assert evaluate(small, one_event, 0.5, 0.4).fuel[0] > 0.0


def test_policy_sees_only_the_past(one_event: Events) -> None:
    stub = Stub(lambda sigma, t: 1.0)
    evaluate(stub, one_event, k=0.5, burns=2)
    assert all(type(seen) is Observed for seen in stub.seen)
    assert [seen.hours.tolist() for seen in stub.seen] == [[16.0], [16.0, 8.0]]
    np.testing.assert_allclose(stub.seen[1].miss[0, :, 0], [1.5, 1.7])
    np.testing.assert_allclose(stub.seen[1].cov, 0.25 * one_event.true_cov)


def test_too_small_a_region_raises() -> None:
    events = simulate("G-A", 200, seed=6, reach=4)
    evaluate(Rule(24.0, 1e-4, 4.0), events, 1.0)
    evaluate(Rule(24.0, 1e-4, 2.0), events, (0.5, 2.0))
    for inflation, k in ((4.0, 1.41), (2.83, (0.5, 2.0)), (8.0, 1.0), (1.0, 5.0)):
        with pytest.raises(ValueError, match="reach"):
            evaluate(Rule(24.0, 1e-4, inflation), events, k)
    evaluate(Rule(24.0, 1e-4, 4.0), events, 1.0, size_k=2.0)  # sizing adds no new events


def test_size_k_may_be_an_array() -> None:
    events = simulate("G-A", 200, seed=6)
    pair = np.array([0.5, 1.0])
    a = evaluate(Rule(24.0, 1e-4), events, pair, pair)  # type: ignore[arg-type]
    np.testing.assert_array_equal(a.risk, evaluate(Rule(24.0, 1e-4), events, (0.5, 1.0)).risk)


def test_size_is_asked_only_where_the_policy_burns() -> None:
    events = simulate("G-A", 500, seed=6)
    asked: list[int] = []

    class Counting(Rule):
        def size(self, seen: Observed) -> np.ndarray:
            asked.append(len(seen.hbr))
            assert np.all(self.burn(seen))
            return super().size(seen)

    out = evaluate(Counting(24.0, 1e-4), events, 0.5)
    plain = evaluate(Rule(24.0, 1e-4), events, 0.5)
    np.testing.assert_array_equal(out.fuel, plain.fuel)
    assert 0 < sum(asked) < 500


def test_bad_policy_output_raises(one_event: Events) -> None:
    good = Stub(lambda sigma, t: 1.0)
    assert isinstance(evaluate(good, one_event), Outcome)
    with pytest.raises(ValueError, match="burns"):
        evaluate(good, one_event, burns=0)
    with pytest.raises(ValueError, match="finite"):
        evaluate(Stub(lambda sigma, t: math.nan), one_event)

    class Whole(Stub):
        def burn(self, seen: Observed) -> np.ndarray:
            return np.ones(1, int)

    class Wide(Stub):
        def burn(self, seen: Observed) -> np.ndarray:
            return np.ones((1, 1), bool)

    for kind in (Whole, Wide):
        policy: Policy = kind(lambda sigma, t: 1.0)
        with pytest.raises(ValueError, match="one bool per event"):
            evaluate(policy, one_event)


@pytest.mark.parametrize("burns", [0, 1.5, np.nan, np.inf])
def test_burns_must_be_a_whole_number(burns: float) -> None:
    with pytest.raises(ValueError, match="whole number"):
        evaluate(Rule(24.0, 1e-4), simulate("G-A", 10, seed=1), burns=burns)
