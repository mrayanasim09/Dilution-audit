from dataclasses import replace

import numpy as np
import pytest

from dilution_audit import simulate
from dilution_audit.mdp import MDP, Grid, induct, levels, reached, state

NONE = np.zeros(2, bool)  # the fixed rule of thin bins: never burn


def solve(
    states: np.ndarray,
    burn: np.ndarray,
    wait: np.ndarray,
    weight: np.ndarray,
    possible: np.ndarray | None = None,
    repeat: int = 1,
    fallback: np.ndarray = NONE,
    min_count: float = 0.0,
) -> np.ndarray:
    level = levels(states, repeat, weight, len(fallback), min_count)
    possible = np.ones(states.shape, bool) if possible is None else possible
    return induct(states, repeat, burn.__getitem__, wait, weight, possible, fallback, level)


# ---------------------------------------------------------------- gate G4

# One row per event, one column per update. Bin 0 is a low Pc (L), bin 1 a high Pc (H).
G4_BINS = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1], [0, 0, 0]]).T
G4_BURN = np.array([[4, 5, 8], [4, 6, 3], [5, 3, 3], [3, 4, 6], [3, 4, 7], [5, 2, 2]]).T
G4_NEVER = np.array([10, 1, 0, 9, 8, 0])
G4_WEIGHT = np.array([1, 1, 1, 2, 1, 1])


def test_g4_three_epoch_example() -> None:
    policy = solve(G4_BINS, G4_BURN, G4_NEVER, G4_WEIGHT)
    #                                [L, H] at the first, second and third update
    assert policy.tolist() == [[True, False], [False, True], [False, True]]
    burns = policy[np.arange(3)[:, None], G4_BINS]
    cost = np.where(burns.any(0), G4_BURN[burns.argmax(0), np.arange(6)], G4_NEVER)
    assert cost.tolist() == [5, 6, 0, 3, 3, 5]
    assert (G4_WEIGHT * cost).sum() == 25


@pytest.mark.parametrize(
    ("high", "n", "burns"), [(1, 5, False), (1, 3, False), (34, 100, True), (1, 2, True)]
)
def test_g4_two_epoch_closed_form(high: int, n: int, burns: bool) -> None:
    """Burning now costs 1. Later it costs 3, but only in ``high`` of ``n`` cases."""
    later = (np.arange(n) < high).astype(int)
    states = np.stack([np.zeros(n, int), later])
    policy = solve(states, np.stack([np.ones(n), np.full(n, 3.0)]), 100.0 * later, np.ones(n))
    assert policy[1].tolist() == [False, True]
    assert policy[0, 0] == burns  # exactly when high / n > 1 / 3


def paid(
    policy: np.ndarray,
    states: np.ndarray,
    burn: np.ndarray,
    wait: np.ndarray,
    possible: np.ndarray | bool = True,
) -> np.ndarray:
    burns = np.take_along_axis(policy, states, 1) & possible
    return np.where(burns.any(0), burn[burns.argmax(0), np.arange(len(wait))], wait)


def test_training_on_reached_events() -> None:
    """In the G4 example, two later decisions were learned from events that burn earlier."""
    policy = solve(G4_BINS, G4_BURN, G4_NEVER, G4_WEIGHT)
    before = policy.copy()
    own, possible = np.zeros((3, 2), int), np.ones((3, 6), bool)
    better = reached(policy, own, G4_BINS, G4_BURN.__getitem__, G4_NEVER, G4_WEIGHT, possible, 0.0)
    np.testing.assert_array_equal(policy, before)  # the input is not changed
    assert (G4_WEIGHT * paid(better, G4_BINS, G4_BURN, G4_NEVER)).sum() == 23


def test_reached_never_costs_more_in_training() -> None:
    lower = second = 0
    for seed in range(50):
        rng = np.random.default_rng(seed)
        states = rng.integers(0, 6, (4, 300))
        burn, wait = rng.exponential(1.0, (4, 300)), 2.0 * rng.exponential(1.0, 300) * states[3]
        weight = rng.uniform(1.0, 3.0, 300)
        fixed, possible = np.zeros(6, bool), rng.random((4, 300)) < 0.7
        policy = solve(states, burn, wait, weight, possible, fallback=fixed)
        args = (states, burn.__getitem__, wait, weight, possible, 0.0)
        one = reached(policy, np.zeros((4, 6), int), *args, passes=1)
        better = reached(policy, np.zeros((4, 6), int), *args)
        old, once, new = (
            (weight * paid(p, states, burn, wait, possible)).sum() for p in (policy, one, better)
        )
        assert new <= once + 1e-9 <= old + 2e-9
        lower += new < old - 1e-9
        second += new < once - 1e-9
    assert lower > 10
    assert second > 0  # two passes, as in the plan


def test_reached_leaves_thin_bins_alone() -> None:
    policy = solve(G4_BINS, G4_BURN, G4_NEVER, G4_WEIGHT)
    possible = np.ones((3, 6), bool)
    args = (G4_BINS, G4_BURN.__getitem__, G4_NEVER, G4_WEIGHT, possible)
    own, fallback = np.zeros((3, 2), int), np.ones((3, 2), int)
    np.testing.assert_array_equal(reached(policy, own, *args, 200.0), policy)
    np.testing.assert_array_equal(reached(policy, fallback, *args, 0.0), policy)


# ---------------------------------------------------------------- training rules


def one_update(
    gain: list[float], weight: list[float] | None = None, **kwargs: object
) -> list[bool]:
    """All events in bin 0; ``gain`` is the cost of burning, waiting costs 0."""
    n = len(gain)
    w = np.ones(n) if weight is None else np.array(weight)
    return solve(np.zeros((1, n), int), np.array([gain]), np.zeros(n), w, **kwargs)[0].tolist()  # type: ignore[arg-type]


def test_a_tie_waits_and_the_sign_decides() -> None:
    assert one_update([1.0, -1.0]) == [False, False]
    assert one_update([1.0, -1.5]) == [True, False]
    assert one_update([1.0, -1.5], [2.0, 1.0]) == [False, False]


def test_an_impossible_burn_never_counts() -> None:
    assert one_update([1.0, -5.0], possible=np.array([[True, False]])) == [False, False]
    # It also keeps its cost of waiting at the update before.
    states = np.zeros((2, 2), int)
    policy = solve(
        states,
        np.array([[4.9, 4.9], [1.0, 1.0]]),
        np.array([9.0, 9.0]),
        np.ones(2),
        np.array([[True, True], [True, False]]),
    )
    assert policy[:, 0].tolist() == [True, True]  # waiting costs 1 + 9, burning 9.8


def test_thin_bins_use_the_pc_bin_and_then_the_fixed_rule() -> None:
    # Two Pc bins with two states each. State 0 has 300 events, state 1 has 10, state 2 has 10.
    states = np.repeat([0, 1, 2], [300, 10, 10])[None]
    burn = np.repeat([-1.0, 1.0, 1.0], [300, 10, 10])[None]
    fallback = np.array([False, True])
    level = levels(states, 2, np.ones(320), 2, 200.0)
    assert level.tolist() == [[0, 1, 2, 2]]
    policy = induct(
        states,
        2,
        burn.__getitem__,
        np.zeros(320),
        np.ones(320),
        np.ones((1, 320), bool),
        fallback,
        level,
    )
    assert policy.tolist() == [[True, True, True, True]]
    assert solve(states, burn, np.zeros(320), np.ones(320), repeat=2).tolist() == [
        [True, False, False, False]
    ]


def test_effective_count() -> None:
    """With the default, because the registered plan fixes it at 200."""

    def level(weight: np.ndarray) -> int:
        return int(levels(np.zeros((1, len(weight)), int), 1, weight, 1)[0, 0])

    assert level(np.ones(200)) == 0
    assert level(np.full(200, 0.37)) == 0
    assert level(np.full(200, 2.3, np.float32)) == 0
    assert level(np.ones(199)) == 2
    assert level(np.r_[np.ones(1_000), 500.0]) == 2  # one event with a large weight dominates


# ---------------------------------------------------------------- state


def test_doubled_grid() -> None:
    grid = Grid()
    assert (9 * grid.pc_per_decade, grid.cost_bins, len(grid.dilution_edges)) == (27, 4, 3)
    assert grid.doubled("pc").pc_per_decade == 6
    assert grid.doubled("cost").cost_bins == 8
    once = grid.doubled("dilution")
    assert once.dilution_edges == pytest.approx((-0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6))
    twice = once.doubled("dilution")
    assert len(twice.dilution_edges) == 15
    assert set(once.dilution_edges) < set(twice.dilution_edges)


def test_state_edges() -> None:
    pc = np.array([0.0, 1e-9, 0.99e-4, 1.01e-4, 1.0])
    cost, s = np.array([0.0, 0.5, 1.5, 2.5, 9.0]), np.array([-np.inf, -0.1, 0.1, 0.4, np.inf])
    edges = np.array([1.0, 2.0, 3.0])
    plain = state(Grid(), pc, cost, None, edges)
    assert plain.tolist() == [0 * 5 + 0, 0 * 5 + 1, 14 * 5 + 2, 15 * 5 + 3, 26 * 5 + 4]
    assert (state(Grid(), pc, cost, s, edges) - 4 * plain).tolist() == [0, 1, 2, 3, 3]


def test_an_mdp_refuses_other_update_times() -> None:
    grid = Grid()
    shape = (9, 27 * 5)
    policy = MDP(
        np.ones(shape, bool), np.zeros(shape, int), grid, np.array([1.0, 2.0, 3.0]), 1.0, 1e-4,
        False, np.arange(72.0, 0.0, -8.0),
    )  # fmt: skip
    seen = simulate("G-A", 200, seed=1).observed()
    np.testing.assert_array_equal(policy.burn(seen), policy.size(seen) != 0.0)
    with pytest.raises(ValueError, match="trained"):
        policy.burn(replace(seen, hours=seen.hours + 1.0))


def test_no_dilution_bins_to_double() -> None:
    with pytest.raises(ValueError, match="no dilution bins"):
        Grid(dilution_edges=()).doubled("dilution")
