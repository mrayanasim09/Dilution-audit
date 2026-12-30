"""The registered statistics, on invented numbers only."""

import numpy as np
import pytest
from scipy import stats as sps

from dilution_audit.search import mix
from dilution_audit.stats import (
    Interval,
    claim,
    equal_risk,
    events_needed,
    judge,
    ratio_interval,
    split,
    t_interval,
    upper_bound,
    valid,
    verdict,
)

# ---------------------------------------------------------------- fuel at equal risk


@pytest.mark.parametrize("ks", [1, 3])
def test_equal_risk_against_a_dense_search(ks: int) -> None:
    rng = np.random.default_rng(ks)
    seen = {"at cap": 0, "two points": 0, "never": 0}
    grid = np.linspace(-6.0, 7.0, 260_001)
    for _ in range(300):
        fuel, risk = rng.uniform(1.0, 2.0, 2), rng.uniform(0.8, 1.3, (2, ks))
        share, cap = rng.uniform(0.05, 0.95), 1.0
        out = equal_risk(fuel, risk, share, cap)
        largest = (risk[0] + grid[:, None] * (risk[1] - risk[0])).max(1)
        crossings = grid[:-1][(largest[:-1] - cap) * (largest[1:] - cap) <= 0.0]
        assert out.fuel == pytest.approx(fuel[0] + out.share * (fuel[1] - fuel[0]))
        if not out.missed:
            seen["at cap"] += 1
            seen["two points"] += len(crossings) == 2
            assert np.max(risk[0] + out.share * (risk[1] - risk[0])) == pytest.approx(cap)
            if len(crossings):  # the solution may lie outside the grid
                assert abs(out.share - share) <= np.abs(crossings - share).min() + 1e-4
        else:
            seen["never"] += 1
            assert not len(crossings)
            at = np.max(risk[0] + out.share * (risk[1] - risk[0]))
            assert at <= largest.min() + 1e-9
    assert seen["at cap"] > 100
    if ks == 3:
        assert min(seen.values()) > 5


def test_a_single_candidate_is_not_moved() -> None:
    """``mix`` returns most single winners as the second of two, with an unrelated first."""
    fuel, risk = np.array([3.0, 2.0, 1.0]), np.array([[0.2], [2.0], [0.9]])
    found = mix(fuel, risk, 1.0)
    assert (found.second, found.share, found.met) == (2, 1.0, True)
    assert found.first != 2
    pair = [found.first, found.second]
    out = equal_risk(fuel[pair], risk[pair], found.share, 1.0)
    assert (out.share, out.fuel, out.missed) == (1.0, 1.0, False)
    assert equal_risk(fuel[pair], risk[pair], 0.0, 1.0).fuel == fuel[found.first]
    same = equal_risk(np.array([2.0, 2.0]), np.array([[0.9], [0.9]]), 0.3, 1.0)
    assert (same.share, same.fuel) == (0.3, 2.0)


# ---------------------------------------------------------------- intervals


def test_intervals_against_scipy() -> None:
    x = np.random.default_rng(1).normal(2.0, 0.3, 10)
    test = sps.ttest_1samp(x, 0.0)
    for level in (0.95, 1.0 - 0.05 / 12):
        want = test.confidence_interval(level)
        out = t_interval(x, level)
        assert out == pytest.approx((x.mean(), want.low, want.high))
    one_sided = sps.ttest_1samp(x, 0.0, alternative="less").confidence_interval(0.95)
    assert upper_bound(x) == pytest.approx(one_sided.high)


def test_ratio_interval() -> None:
    rule, mdp = np.array([1.1, 1.0, 1.2, 1.05]), np.array([1.0, 1.0, 1.1, 1.0])
    want = np.exp(t_interval(np.log(rule / mdp)))
    assert ratio_interval(rule, mdp) == pytest.approx(tuple(want))
    assert ratio_interval(mdp, rule).mean == pytest.approx(1 / ratio_interval(rule, mdp).mean)
    for bad in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="positive"):
            ratio_interval(np.array([1.0, bad]), np.array([1.0, 1.0]))


# ---------------------------------------------------------------- the test of H1


def test_valid() -> None:
    met, noise = np.ones(10, bool), np.linspace(-0.01, 0.01, 10)
    risk = np.stack([0.5 + noise, 1.0 + noise, 1.05 + noise], axis=1)
    assert valid(risk, met, 1.0)
    # A mean below 1.10 is not enough, its upper bound counts.
    close = 1.097 + noise
    assert close.mean() < 1.10 < upper_bound(close)
    assert not valid(np.stack([risk[:, 0], close], axis=1), met, 1.0)
    assert valid(np.stack([risk[:, 0], close], axis=1), met, 1.1)
    assert not valid(risk, np.arange(10) > 0, 1.0)


@pytest.mark.parametrize(
    ("bounds", "ok", "want"),
    [
        ([(0.98, 1.05), (1.00, 1.04)], True, "supported"),
        ([(0.98, 1.05), (1.00, 1.051)], True, "inconclusive"),
        ([(1.05, 1.09), (1.02, 1.08)], True, "inconclusive"),
        ([(1.051, 1.09), (1.02, 1.08)], True, "refuted"),
        ([(0.98, 1.02), (1.06, 1.10)], True, "refuted"),
        ([(0.98, 1.02), (0.98, 1.02)], False, "not tested"),
        ([(1.06, 1.10), (1.06, 1.10)], False, "not tested"),
    ],
)
def test_verdict(bounds: list[tuple[float, float]], ok: bool, want: str) -> None:
    assert verdict([Interval(0.0, *b) for b in bounds], ok) == want


# ---------------------------------------------------------------- the split


def test_split_by_hand() -> None:
    rr, rt, tr, tt = (np.array(x) for x in ([10.0, 10.0], [4.0, 5.0], [7.0, 4.0], [1.0, 1.0]))
    s = split(rr, rt, tr, tt)
    assert s.decision_first.tolist() == [3.0, 4.0]
    assert s.sizing_second.tolist() == [6.0, 5.0]
    assert s.sizing_first.tolist() == [6.0, 3.0]
    assert s.decision_second.tolist() == [3.0, 6.0]
    assert s.interaction.tolist() == [0.0, 2.0]
    assert s.decision.tolist() == [3.0, 5.0]
    assert s.sizing.tolist() == [6.0, 4.0]
    np.testing.assert_array_equal(s.decision + s.sizing, rr - tt)
    # Mean parts over the mean added risk, not the mean of the ratios.
    assert s.sizing_share == pytest.approx(5.0 / 9.0)


def test_claims_need_both_orders() -> None:
    noise = np.linspace(-0.1, 0.1, 10)
    tt, rr = np.zeros(10), np.full(10, 10.0)
    assert claim(split(rr, 2.0 + noise, 8.0 + noise, tt)) == "burn size"
    assert claim(split(rr, 8.0 + noise, 2.0 + noise, tt)) == "decision"
    # Decision first says burn size (2 against 8), sizing first says decision (3 against 7).
    assert claim(split(rr, 2.0 + noise, 3.0 + noise, tt)) == "no clear difference"
    assert claim(split(rr, 5.0 + noise, 5.0 + noise, tt)) == "no clear difference"
    # Clear at 95% but not when twelve cells are judged together.
    weak = np.random.default_rng(4).normal(0.0, 1.0, 10)
    weak = (weak - weak.mean()) / weak.std(ddof=1)
    gap = 2.0 * (weak + 3.0 / np.sqrt(10) * 1.0)  # sizing - decision, t = 3
    half = split(rr, 5.0 - gap / 2, 5.0 + gap / 2, tt)
    assert t_interval(half.sizing_second - half.decision_first).low > 0.0
    assert claim(half) == "no clear difference"


def test_an_error_that_lowers_the_risk_is_never_blamed() -> None:
    noise = np.linspace(-0.01, 0.01, 10)
    tt = np.full(10, 10.0)
    # Both errors lower the risk, one of them less than the other.
    assert claim(split(5.0 + noise, 9.0 + noise, 6.0 + noise, tt)) == "no clear difference"
    assert claim(split(5.0 + noise, 6.0 + noise, 9.0 + noise, tt)) == "no clear difference"
    # One error lowers the risk and the other raises it: the second one is still named.
    assert claim(split(15.0 + noise, 9.0 + noise, 16.0 + noise, tt)) == "burn size"
    assert claim(split(15.0 + noise, 16.0 + noise, 9.0 + noise, tt)) == "decision"
    # The larger part is not clearly above zero.
    unsure = np.linspace(-1.0, 1.0, 10)
    assert claim(split(8.0 + unsure, 8.0 + noise, 10.0 + unsure, tt)) == "no clear difference"


# ---------------------------------------------------------------- events for the main run


def test_events_needed() -> None:
    assert events_needed(np.array([0.01, 0.02]), 1) == 2
    assert events_needed(np.array([0.0141]), 1) == 2
    assert events_needed(np.array([0.03]), 1) == 5
    assert events_needed(np.array([0.03]), 4) == 18
    assert events_needed(np.array([0.0001]), 5) == 6  # the pilot has fewer events
    with pytest.raises(ValueError, match="finite"):
        events_needed(np.array([0.01, np.nan]), 1)


def test_judge() -> None:
    gains = {"pc": (0.0, 0.0100001), "cost": (0.0099, 0.0099), "train": (-0.2, 0.0)}
    found = judge(gains, {"pc": 0.5, "cost": 0.11, "train": 0.10})
    assert found == (("pc",), ("cost", "train"))  # more training made the fuel rise
    assert judge({"pc": (0.02, -0.5)}, {"pc": 0.0}) == (("pc",), ())
    # Fuel that rises by 1% has not converged either.
    assert judge({"pc": (0.0, -0.01), "cost": (0.0, -0.009)}, {"pc": 0.0, "cost": 0.0}) == (
        (), ("pc",),
    )  # fmt: skip
