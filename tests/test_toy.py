"""The invented events must exercise everything that the study does."""

import numpy as np
import pytest

from dilution_audit import Rule, evaluate
from dilution_audit.mdp import Grid, levels, state
from dilution_audit.search import cost_edges, dilution, tables
from dilution_audit.toy import toy_events

RADIUS = (0.005, 0.010)
KINDS = ("toy-A", "toy-B")


@pytest.mark.parametrize("kind", KINDS)
def test_toy_events_exercise_the_training(kind: str) -> None:
    events = toy_events(kind, 20_000, 1, 4.0, RADIUS)
    s = dilution(events)
    [t] = tables(events, 1.0, 2.0, [1e-5], s)
    grid, possible = Grid(), t.cost > 0.0
    for coordinate, repeat in ((None, 5), (t.s, 20)):
        x = state(grid, t.pc, t.cost, coordinate, cost_edges(t, grid))
        level = np.take_along_axis(levels(x, repeat, t.weight, grid.pc_bins), x, 1)[possible]
        assert np.mean(level == 0) > 0.20
        assert np.mean(level > 0) > 0.05
    inner = events.weight < 2.0
    for diluted in (s[0] > 0.0, s[0] <= 0.0):
        assert events.mean(diluted & inner) > 0.10 * events.mean(inner)


@pytest.mark.parametrize("kind", KINDS)
def test_toy_events_exercise_the_cells(kind: str) -> None:
    rule = Rule(72.0, 1e-4)
    events = toy_events(kind, 20_000, 2, 4.0, RADIUS)
    one, two = (evaluate(rule, events, 0.5, burns=b) for b in (1, 2))
    assert np.sum(two.fuel > one.fuel) > 20
    wide = toy_events(kind, 20_000, 3, 8.0, RADIUS)
    outer = wide.weight > 2.0
    assert np.sum(evaluate(Rule(72.0, 1e-5, 4.0, 10**-5.5), wide, 2.0).fuel[outer] > 0.0) > 20


@pytest.mark.parametrize("kind", KINDS)
def test_toy_events_are_consistent(kind: str) -> None:
    events = toy_events(kind, 100_000, 4, 4.0, RADIUS)
    error = events.estimate[:, 0] - events.true_miss
    z = error / np.sqrt(events.true_cov[:, 0, 0, 0])[:, None]
    np.testing.assert_allclose(np.cov(z.T), np.eye(2), atol=0.02)
    # One uniform draw over the larger area would put a quarter of the misses in the inner one.
    inner = events.weight < 2.0
    assert events.mean(inner) == pytest.approx(1.0, abs=0.02)
    assert events.mean(~inner) == pytest.approx(3.0, abs=0.06)
    again = toy_events(kind, 100_000, 4, 4.0, RADIUS)
    np.testing.assert_array_equal(again.estimate, events.estimate)
