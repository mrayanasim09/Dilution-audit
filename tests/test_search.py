import itertools
import tracemalloc

import numpy as np
import pytest

from dilution_audit import Events, evaluate, simulate
from dilution_audit.mdp import MDP, Grid, induct, levels, state
from dilution_audit.policy import Rule
from dilution_audit.search import (
    GOALS,
    INFLATIONS,
    RULES,
    Table,
    cost_edges,
    dilution,
    draw_k,
    join,
    mix,
    rule_scores,
    score,
    search_mdps,
    splits,
    tables,
)

GRID = Grid()


@pytest.fixture(scope="module")
def events() -> Events:
    return simulate("G-B", 8_000, seed=8)


@pytest.fixture(scope="module")
def s(events: Events) -> np.ndarray:
    return dilution(events)


def test_registered_family() -> None:
    assert len(RULES) == 279
    assert {t for t, _ in RULES} == set(np.arange(72.0, 0.0, -8.0))
    assert RULES[10][1] == pytest.approx(1e-4)
    assert (INFLATIONS, GOALS) == ((1.0, 1.41, 2.0, 2.83, 4.0), (10**-5.5, 1e-5, 3e-5, 1e-4))


# ---------------------------------------------------------------- tables


@pytest.mark.parametrize("k", [0.5, 1.0])
@pytest.mark.parametrize("version", ["rule", "mdp", "mdp with dilution"])
def test_tables_agree_with_evaluate(events: Events, s: np.ndarray, version: str, k: float) -> None:
    """Every event gets the same fuel and risk from the tables and from the evaluator."""
    inflation, goal = 1.41, 1e-5
    [t] = tables(events, k, inflation, [goal], s)
    policy: Rule | MDP
    if version == "rule":
        policy = Rule(40.0, 1e-4, inflation, goal)
        stop = (t.pc >= 1e-4) & (events.hours <= 40.0)[:, None] & (t.cost > 0.0)
    else:
        with_s = version != "mdp"
        edges = cost_edges(t, GRID)
        x = state(GRID, t.pc, t.cost, t.s if with_s else None, edges)
        repeat, thin = 5 * (4 if with_s else 1), np.arange(27) >= 15
        level = levels(x, repeat, t.weight, 27, 20.0)
        burn = 3.6e6 * t.cost + 1e6 * t.risk
        learned = induct(
            x, repeat, burn.__getitem__, 1e6 * t.wait, t.weight, t.cost > 0.0, thin, level
        )
        policy = MDP(learned, level, GRID, edges, inflation, goal, with_s, events.hours)
        stop = np.take_along_axis(learned, x, 1) & (t.cost > 0.0)
        assert set(np.unique(np.take_along_axis(level, x, 1)[stop])) == {0, 1, 2}
    first, row = stop.argmax(0), np.arange(len(events.hbr))
    out = evaluate(policy, events, k)
    burned = stop.any(0)
    assert 50 < burned.sum() < 7_900
    np.testing.assert_allclose(out.fuel, np.where(burned, t.cost[first, row], 0.0), rtol=1e-12)
    np.testing.assert_allclose(out.risk, np.where(burned, t.risk[first, row], t.wait), rtol=1e-12)


def test_several_goals_give_the_same_as_one(events: Events, s: np.ndarray) -> None:
    for goal, t in zip(GOALS, tables(events, 0.5, 2.0, GOALS, s), strict=True):
        [alone] = tables(events, 0.5, 2.0, [goal], s)
        np.testing.assert_array_equal(t.cost > 0.0, t.pc > goal)
        for a, b in zip(t, alone, strict=True):
            np.testing.assert_array_equal(a, b)


def test_tables_need_a_wide_enough_region(events: Events, s: np.ndarray) -> None:
    k = np.where(np.arange(8_000) == 7, 1.41, 1.0)
    for bad, inflation in ((0.0, 1.0), (-1.0, 1.0), (np.nan, 1.0), (1.0, 0.0), (1.0, -1.0)):
        with pytest.raises(ValueError, match="positive"):
            next(iter(tables(events, bad, inflation, GOALS, s)))
    with pytest.raises(ValueError, match="reach"):
        next(tables(events, k, 4.0, [1e-5], s))


def test_one_k_per_event(events: Events, s: np.ndarray) -> None:
    k = np.where(np.arange(8_000) % 2, 0.5, 1.0)
    [mixed] = tables(events, k, 2.0, [1e-4], s)
    for part, value in ((k == 0.5, 0.5), (k == 1.0, 1.0)):
        [same] = tables(events, value, 2.0, [1e-4], s)
        for name in ("pc", "cost", "risk", "s"):
            np.testing.assert_array_equal(
                getattr(mixed, name)[:, part], getattr(same, name)[:, part]
            )


def test_rule_scores_match_the_evaluator(events: Events, s: np.ndarray) -> None:
    scores = rule_scores(next(tables(events, 0.5, 2.0, [3e-5], s)))
    assert scores.shape == (279, 2)
    for i in (0, 47, 130, 196, 278):
        out = evaluate(Rule(*RULES[i], 2.0, 3e-5), events, 0.5)
        assert scores[i] == pytest.approx([events.mean(out.fuel), events.mean(out.risk)], rel=1e-9)


def test_cost_edges(events: Events, s: np.ndarray) -> None:
    [t] = tables(events, 1.0, 1.0, [1e-5], s)
    used = [c for row in t.cost for c in row if c > 0.0]  # all updates together, no weights
    np.testing.assert_allclose(cost_edges(t, GRID), np.quantile(used, [0.25, 0.5, 0.75]))
    assert cost_edges(t._replace(cost=np.zeros_like(t.cost)), GRID).tolist() == [np.inf] * 3


# ---------------------------------------------------------------- search


def test_splits() -> None:
    assert splits(1, 1).tolist() == [[1.0]]
    for parts, rows in ((3, 10), (6, 28)):
        out = splits(parts, 3)
        assert len({tuple(r) for r in out.round(9).tolist()}) == len(out) == rows
        np.testing.assert_allclose(out.sum(1), 1.0)
        assert out.min() == 0.0
        assert out.max() == 1.0


def test_draw_k() -> None:
    which = draw_k(3, 90_000, seed=4)
    np.testing.assert_allclose(np.bincount(which) / 90_000, 1 / 3, atol=0.01)
    np.testing.assert_array_equal(which, draw_k(3, 90_000, seed=4))
    hbr = simulate("G-A", 90_000, seed=4).hbr
    assert abs(np.corrcoef(which, hbr)[0, 1]) < 0.015  # not the numbers of the simulator


def toy(n: int, ks: tuple[float, ...], seed: int) -> list[Table]:
    """Made-up tables, one per k: a high Pc means a high risk, understated at a small k."""
    rng = np.random.default_rng(seed)
    danger = np.cumsum(rng.normal(size=(9, n)), axis=0) - 1.0
    out = []
    for k in ks:
        pc = 10 ** (np.clip(danger * k, -4, 3) - 4.0)
        cost = np.where(pc > 1e-5, (1.0 + np.arange(9)[:, None]) * 1e-7, 0.0)
        wait = 10 ** (np.clip(danger[-1], -4, 3) - 4.0)
        out.append(Table(pc, cost, np.full((9, n), 1e-6 / k), danger, wait, np.ones(n)))
    return out


HOURS = np.arange(72.0, 0.0, -8.0)


def run(ks: tuple[float, ...], parts: int, cap: float, with_s: bool = False) -> list:
    tables, which = toy(20_000, ks, 1), draw_k(len(ks), 20_000, 1)
    fields = [np.stack([getattr(t, f) for t in tables]) for f in ("pc", "cost", "risk", "s")]
    row = np.arange(20_000)
    train = Table(*(f[which, :, row].T for f in fields), tables[0].wait, tables[0].weight)
    return search_mdps(
        train, which, tables, splits(parts, len(ks)), cap, GRID, 1.0, 1e-5, with_s, HOURS
    )


@pytest.mark.parametrize(("ks", "parts"), [((1.0,), 1), ((0.5, 0.71, 1.0), 3)])
def test_search_brackets_the_cap(ks: tuple[float, ...], parts: int) -> None:
    cap = 1e-4
    found = run(ks, parts, cap)
    shares = splits(parts, len(ks))
    assert len(found) == 15 * len(shares)
    assert 2 * len(INFLATIONS) * len(GOALS) * 15 * len(splits(3, 3)) == 6_000
    hits = 0
    for i, share in enumerate(shares):
        largest = [c.risk.max() for c in found[15 * i : 15 * i + 15]]
        if share.min() > 0.0 and largest[0] > cap > largest[1]:
            # A bisection in the wrong direction would end at one of the two ends.
            assert abs(largest[-1] - cap) < 0.02 * (largest[0] - largest[1])
            assert min(largest[2:]) <= cap < max(largest[2:])
            hits += 1
    assert hits >= 1
    fuel = [c.fuel.mean() for c in found[:2]]
    assert fuel[0] < fuel[1]  # a larger weight on risk costs fuel


def test_with_few_events_the_fixed_rule_decides() -> None:
    t, which = toy(100, (1.0,), 3)[0], np.zeros(100, int)
    found = search_mdps(t, which, [t], splits(1, 1), 1e-4, GRID, 1.0, 1e-5, False, HOURS)
    danger = np.arange(27 * 5) // 5 >= 15  # Pc bins from 1e-4 on
    for c in found:
        assert np.all(c.policy.level == 2)
        np.testing.assert_array_equal(c.policy.table, np.tile(danger, (9, 1)))
        assert c.fallback[0] == c.burns[0] > 0.0


def test_each_k_has_its_own_weight() -> None:
    """All weight on one k: the risk at that k becomes lowest."""
    found = run((0.5, 1.0), 1, 1e-4)
    first, second = found[1], found[16]  # largest total weight, all of it on one k
    assert splits(1, 2).tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert first.risk[1] < second.risk[1]
    assert second.risk[0] < first.risk[0]


def test_same_seed_same_policy() -> None:
    one, two = run((1.0,), 1, 1e-4, True), run((1.0,), 1, 1e-4, True)
    for a, b in zip(one, two, strict=True):
        np.testing.assert_array_equal(a.policy.table, b.policy.table)
        np.testing.assert_array_equal(a.risk, b.risk)


def test_joined_tables_give_the_same_policy() -> None:
    """Blocks are kept as float32. The policy stays the same, and so do its scores."""
    parts = [toy(4_000, (1.0,), seed)[0] for seed in (1, 2, 3)]
    whole = Table(*(np.concatenate(columns, axis=-1) for columns in zip(*parts, strict=True)))
    small = join(iter(parts), 3)
    assert {column.dtype for column in small} == {np.dtype("float32")}
    which = np.zeros(12_000, int)
    args = (splits(1, 1), 1e-4, GRID, 1.0, 1e-5, True, HOURS)
    one, two = (search_mdps(t, which, [t], *args) for t in (whole, small))
    for a, b in zip(one, two, strict=True):
        np.testing.assert_array_equal(a.policy.table, b.policy.table)
        np.testing.assert_allclose([a.fuel[0], a.risk[0]], [b.fuel[0], b.risk[0]], rtol=1e-6)


def test_the_finest_grid_of_the_convergence_checks() -> None:
    """Three rounds of doubling give 228,096 states."""
    grid = GRID
    for _ in range(3):
        grid = grid.doubled("pc").doubled("cost").doubled("dilution")
    t = toy(5_000, (1.0,), 1)[0]
    t = t._replace(pc=10 * t.pc, cost=np.where(t.cost > 0.0, t.cost * (1 + t.pc), 0.0))
    found = search_mdps(
        t, np.zeros(5_000, int), [t], splits(1, 1), 1e-4, grid, 1.0, 1e-5, True, HOURS
    )
    assert found[0].policy.table.shape == (9, 228_096)
    x = state(grid, t.pc, t.cost, t.s, found[0].policy.cost_edges)
    assert x.max() > 2**15
    np.testing.assert_allclose(
        [found[1].fuel[0], found[1].risk[0]],
        score(found[1].policy.table, found[1].policy.level, x, t)[:2],
    )


@pytest.mark.parametrize("sizes", [(3,), (3, 2), (3, 3, 3), ()])
def test_join_refuses_missing_or_uneven_blocks(sizes: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="2 blocks of equal size"):
        join((toy(n, (1.0,), 1)[0] for n in sizes), 2)


def test_training_uses_little_extra_memory() -> None:
    n = 200_000
    t = join(iter([toy(n, (1.0,), 1)[0]]), 1)
    x = state(GRID, t.pc, t.cost, t.s, cost_edges(t, GRID))
    level, fixed = levels(x, 20, t.weight, 27), np.arange(27) >= 15
    weight, possible = np.full(n, 1e3), t.cost > 0.0
    tracemalloc.start()
    induct(
        x, 20, lambda i: t.cost[i] + weight * t.risk[i], t.wait, t.weight, possible, fixed, level
    )
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 6 * 8 * n  # six columns of float64, not one per update


def test_training_on_reached_events_lowers_its_cost() -> None:
    t, which = toy(20_000, (1.0,), 1)[0], np.zeros(20_000, int)
    args = (which, [t], splits(1, 1), 1e-4, GRID, 1.0, 1e-5, False, HOURS)
    plain, better = search_mdps(t, *args), search_mdps(t, *args, only_reached=True)
    for i in (0, 1):  # the same two weights in both searches
        weight = 10 ** (1.0, 11.0)[i]
        a, b = (3.6e6 * c[i].fuel[0] + weight * c[i].risk[0] for c in (plain, better))
        assert b <= a * (1 + 1e-12)
    assert b < a


def test_score_and_fallback_share() -> None:
    t = Table(
        pc=np.zeros((2, 4)),
        cost=np.array([[1.0, 1.0, 0.0, 1.0], [2.0, 2.0, 2.0, 2.0]]),
        risk=np.array([[0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]]),
        s=np.zeros((2, 4)),
        wait=np.array([0.5, 0.6, 0.7, 0.8]),
        weight=np.array([1.0, 2.0, 3.0, 4.0]),
    )
    states = np.array([[0, 1, 1, 1], [0, 0, 1, 0]])
    learned = np.array([[False, True], [False, True]])
    level = np.array([[0, 1], [0, 0]])
    # Event 0 never burns, 1 and 3 burn first (fallback), 2 cannot burn first and burns second.
    fuel, risk, burns, thin = score(learned, level, states, t)
    assert fuel == pytest.approx((2 * 1 + 3 * 2 + 4 * 1) / 4)
    assert risk == pytest.approx((1 * 0.5 + 2 * 0.1 + 3 * 0.2 + 4 * 0.1) / 4)
    assert (burns, thin) == (pytest.approx(9 / 4), pytest.approx(6 / 4))


def test_no_possible_burn() -> None:
    t = toy(5_000, (1.0,), 2)[0]
    never = t._replace(cost=np.zeros_like(t.cost))
    which = np.zeros(5_000, int)
    found = search_mdps(never, which, [never], splits(1, 1), 1e-4, GRID, 1.0, 1e-5, False, HOURS)
    assert all(c.fuel[0] == 0.0 and c.fallback[0] == 0.0 for c in found)
    assert found[0].risk[0] == pytest.approx(t.wait.mean())


# ---------------------------------------------------------------- mixtures


@pytest.mark.parametrize("ks", [1, 3])
def test_mix_against_brute_force(ks: int) -> None:
    rng, cap, met = np.random.default_rng(ks), 1.0, 0
    grid = np.linspace(0.0, 1.0, 1_001)[:, None]
    for _ in range(200):
        fuel, risk = rng.random(8), rng.uniform(0.6, 2.0, (8, ks))
        found = mix(fuel, risk, cap)
        i, j, w = found.first, found.second, found.share
        got_fuel, got_risk = (1 - w) * fuel[i] + w * fuel[j], (1 - w) * risk[i] + w * risk[j]
        assert 0.0 <= w <= 1.0
        cheapest, lowest = np.inf, np.inf
        for a, b in itertools.product(range(8), repeat=2):
            f = (1 - grid[:, 0]) * fuel[a] + grid[:, 0] * fuel[b]
            r = ((1 - grid) * risk[a] + grid * risk[b]).max(1)
            lowest = min(lowest, r.min())
            cheapest = min(cheapest, f[r <= cap].min(initial=np.inf))
        if found.met:
            met += 1
            assert got_risk.max() <= cap + 1e-12
            assert got_fuel <= cheapest + 1e-12
        else:
            assert cheapest == np.inf
            assert got_risk.max() <= lowest + 1e-12
    assert 20 < met < 200


def test_mix_special_cases() -> None:
    assert mix(np.array([2.0]), np.array([[0.5]]), 1.0) == (0, 0, 0.0, True)
    assert mix(np.array([2.0]), np.array([[1.5]]), 1.0).met is False
    exact = mix(np.array([2.0, 1.0]), np.array([[1.0], [1.0]]), 1.0)  # both exactly at the cap
    assert exact.met
    assert (1 - exact.share) * 2.0 + exact.share * 1.0 == 1.0
