"""All steps on a tiny invented study, the wiring of the real one, and what the program refuses."""

import dataclasses
import itertools
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dilution_audit import cli, figures, report, study
from dilution_audit.policy import evaluate
from dilution_audit.stats import Moved
from dilution_audit.study import At, Cell, Config, Refined, Row, Runner, Store

pytest.importorskip("pyarrow")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).parents[1]
TINY = Config(
    name="tiny", generators=("toy-A", "toy-B"), pairs=2, block=1_000, first_seed=0,
    h1_ks=(0.5, 1.0), split_ks=(0.5,), wide_ks=((2.0, 2.0), (0.5, 1.0)), inflations=(4.0,),
    goals=(1e-5,), radius=0.0056, target=2.0, rounds=1, start_blocks=1, cap_blocks=2,
    check_blocks=1, pilot_blocks=1,
)  # fmt: skip


@dataclasses.dataclass
class Run:
    config: Config
    root: Path
    said: dict[str, list[str]]
    tables: report.Tables


@pytest.fixture(scope="session")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """Every step from a config in which nothing is decided yet."""
    root, config, said = tmp_path_factory.mktemp("tiny"), TINY, {}

    def session(step: str) -> cli.Session:
        said[step] = []
        return cli.Session(config, root, runner, say=said[step].append)

    with Runner(min(4, os.cpu_count() or 1)) as runner:
        config = dataclasses.replace(config, **cli.cap(session("cap")))
        config = dataclasses.replace(config, grid_k1=cli.check_grid(session("grid"), "grid"))
        config = dataclasses.replace(
            config, grid_h1=cli.check_grid(session("converge"), "converge")
        )
        said["blocks"] = [str(cli.pilot(session("pilot")))]
        # Two blocks, whatever the pilot asks for: the means over blocks must be used.
        config = dataclasses.replace(config, blocks=2)
        cli.main_run(session("main"))
        cli.radius(session("radius"))
        cli.explore(session("explore"))
        tables = cli.write_report(session("report"))
    return Run(config, root, said, tables)


# ---------------------------------------------------------------- a second implementation


class Plain:
    """The report again with loops and the public evaluator. Uses only the stored policies."""

    T = 12.706204736432095  #: 97.5% point of the t distribution with 1 degree of freedom
    T_ONE_SIDED = 6.313751514675043
    T_CELLS = 1 / np.tan(np.pi * 0.05 / 12 / 2)  #: two-sided level 1 - 0.05 / 12

    def __init__(self, run: Run, step: str = "main", stage: str = "main") -> None:
        self.run, self.step, self.stage = run, step, stage

    def score(
        self, g: str, pair: int, side: str, k: Any, size: Any = None, burns: int = 1,
        group: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:  # fmt: skip
        """Fuel and risk of the two mixed policies, and the chance of the second.

        ``group`` picks events: only they count, but the mean is still over all of them.
        """
        role, side = ("wide", side[5:]) if side.startswith("wide ") else ("score", side)
        config = dataclasses.replace(self.run.config)
        if side == "R0":
            policies, share = (study.R0, study.R0), 0.0
        else:
            path = self.run.root / "tiny" / self.step / f"{g}-{pair}-policies.npz"
            policies, share, *_ = study.load_sides(path)[side]
        fuel, risk = np.zeros(2), np.zeros(2)
        for block in range(2):
            events = study.events_of(config, At(self.stage, g, pair), role, block)
            w = events.weight * (1.0 if group is None else group(events))
            if side.startswith("stress"):
                w[w >= 2.0] /= 2.0
            for i, p in enumerate(policies):
                out = evaluate(p, events, k, k if size is None else size, burns)
                fuel[i] += sum(w * out.fuel) / len(w) / 2
                risk[i] += sum(w * out.risk) / len(w) / 2
        return fuel, risk, share

    def fuel_at_cap(self, g: str, pair: int, side: str, ks: tuple[float, ...], cap: float) -> Any:
        runs = [self.score(g, pair, side, k) for k in ks]
        fuel = sum(f for f, _, _ in runs) / len(ks)
        risk = np.array([r for _, r, _ in runs])
        share = runs[0][2]
        before = (1 - share) * risk[:, 0] + share * risk[:, 1]
        if share not in (0.0, 1.0):
            line = np.linspace(-20.0, 20.0, 4_000_001)
            largest = np.max([(1 - line) * a + line * b for a, b in risk], axis=0)
            ends = np.flatnonzero((largest[1:] > cap) != (largest[:-1] > cap))
            if len(ends):
                share = line[ends[np.abs(line[ends] - share).argmin()]]
            elif np.any(risk[:, 0] != risk[:, 1]):
                share = line[largest.argmin()]
        return (1 - share) * fuel[0] + share * fuel[1], before

    def both(self, g: str, side: str, k: Any, *more: Any, **most: Any) -> np.ndarray:
        """(fuel or risk, pairs) of the mixture."""
        runs = [self.score(g, pair, side, k, *more, **most) for pair in (0, 1)]
        return np.array([[(1 - s) * x[0] + s * x[1] for x in (f, r)] for f, r, s in runs]).T

    @staticmethod
    def interval(x: Any, t: float) -> tuple[float, float, float]:
        a, b = x
        middle, half = (a + b) / 2, t * abs(a - b) / 2  # sd / sqrt(2) of two numbers
        return middle, middle - half, middle + half


@pytest.mark.parametrize(
    ("name", "sides", "ks", "caps"),
    [
        ("H1", ("h1 rule", "h1 mdp"), (0.5, 1.0), "caps"),
        ("H1, half weight below the floor", ("stress rule", "stress mdp"), (0.5, 1.0),
         "stress_caps"),
        ("k = 1", ("k1 rule", "k1 mdp"), (1.0,), "caps"),
        ("k = 1, fixed radius", ("k1 rule", "k1 mdp"), (1.0,), "radius_caps"),
    ],
)  # fmt: skip
def test_fuel_ratio_and_verdict_again(
    tiny: Run, name: str, sides: tuple[str, str], ks: tuple[float, ...], caps: str
) -> None:
    plain = Plain(tiny, "radius", "radius") if "radius" in name else Plain(tiny)
    rows = [r for r in tiny.tables["rule against MDP"] if r["run"] == name]
    bounds, everything_valid = [], True
    assert [r["generator"] for r in rows] == list(getattr(tiny.config, caps))
    for row in rows:
        g, cap = row["generator"], getattr(tiny.config, caps)[row["generator"]]
        found = {s: [plain.fuel_at_cap(g, p, s, ks, cap) for p in (0, 1)] for s in sides}
        for side, short in zip(sides, ("rule", "mdp"), strict=True):
            risk = np.array([before for _, before in found[side]])
            upper = max(plain.interval(risk[:, j], plain.T_ONE_SIDED)[2] for j in range(len(ks)))
            ok = upper <= 1.1 * cap and row[f"{short}: cap not met in tuning"] == 0
            assert row[f"{short} valid"] == ok
            everything_valid &= ok
        fuels = [[f for f, _ in found[s]] for s in sides]
        if min(min(fuels)) <= 0.0:
            assert row["Q"] is None
            everything_valid = False
            continue
        logs = [np.log(a / b) for a, b in zip(*fuels, strict=True)]
        q, low, high = np.exp(plain.interval(logs, plain.T))
        assert (row["Q"], row["low"], row["high"]) == pytest.approx((q, low, high), rel=2e-3)
        bounds.append((low, high))
    if len(ks) == 1:
        assert {r["verdict"] for r in rows} == {None}
        return
    want = "inconclusive"
    if not everything_valid:
        want = "not tested"
    elif all(high <= 1.05 for _, high in bounds):
        want = "supported"
    elif any(low > 1.05 for low, _ in bounds):
        want = "refuted"
    assert {r["verdict"] for r in rows} == {want}


@pytest.mark.parametrize(
    ("side", "burns"), [("R0", 1), ("R0", 2), ("k1 rule", 1), ("k1 rule", 2), ("k1 mdp", 1)]
)
def test_split_again(tiny: Run, side: str, burns: int) -> None:
    plain, cells = Plain(tiny), (("rr", 0.5, 0.5), ("rt", 0.5, 1.0), ("tr", 1.0, 0.5), ("tt", 1, 1))
    runs = {
        (g, name): [plain.score(g, pair, side, k, size, burns) for pair in (0, 1)]
        for g, (name, k, size) in itertools.product(TINY.generators, cells)
    }
    for g, (n, of) in itertools.product(TINY.generators, enumerate(("fuel", "risk"))):
        [row] = [
            r for r in tiny.tables["split of the added risk and fuel"]
            if (r["run"], r["generator"], r["policy"], r["burns"], r["of"])
            == ("main", g, side, burns, of) and r["k long"] == 0.5 and "claim" in r
        ]  # fmt: skip
        four = {
            name: [(1 - x[2]) * x[n][0] + x[2] * x[n][1] for x in runs[g, name]]
            for name, _, _ in cells
        }
        rr, rt, tr, tt = (np.array(x) for x in four.values())
        parts = {
            **{name: np.array(x) for name, x in four.items()},
            "decision_first": rt - tt, "sizing_second": rr - rt,
            "sizing_first": tr - tt, "decision_second": rr - tr,
            "interaction": rr - rt - tr + tt,
        }  # fmt: skip
        for name, x in parts.items():
            got = (row[name], row[f"{name} low"], row[f"{name} high"])
            want = plain.interval(x, plain.T_CELLS)
            assert got == pytest.approx(want, rel=1e-6, abs=1e-9 * abs(rr).max()), name
        sizing = (rr - rt + tr - tt).mean() / 2
        assert row["sizing share"] == pytest.approx(sizing / (rr - tt).mean())


def one_row(rows: list[dict[str, Any]], **want: Any) -> dict[str, Any]:
    [row] = [r for r in rows if all(r[name] == x for name, x in want.items())]
    return row


HALF, ONE = (0.5, 0.5), (1.0, 1.0)


@pytest.mark.parametrize(
    ("run", "side", "k", "caps"),
    [
        ("main", "h1 mdp", HALF, "caps"),
        ("main", "stress rule", HALF, "stress_caps"),
        ("main", "R0", HALF, "caps"),
        ("main", "wide k1 rule", (0.5, 1.0), "caps"),
        ("fixed radius", "k1 rule", HALF, "radius_caps"),
    ],
)
def test_risk_and_fuel_tables_again(tiny: Run, run: str, side: str, k: Any, caps: str) -> None:
    plain = Plain(tiny, "radius", "radius") if run == "fixed radius" else Plain(tiny)
    for g, cap in getattr(tiny.config, caps).items():
        if side.startswith("wide") and g != "toy-A":
            continue
        fuel, risk = plain.both(g, side, k)
        where = {"run": run, "generator": g, "policy": side, "k long": k[0], "k short": k[1]}
        row = one_row(tiny.tables["risk relative to the cap"], **where)
        want = plain.interval(risk / cap, plain.T)
        assert (row["risk / cap"], row["low"], row["high"]) == pytest.approx(want)
        upper = plain.interval(risk / cap, plain.T_ONE_SIDED)[2]
        assert row["one-sided upper bound"] == pytest.approx(upper)
        row = one_row(tiny.tables["fuel and its most expensive events"], **where)
        want = plain.interval(fuel * 1e5, plain.T)  # km/s to cm/s
        assert (row["fuel, cm/s"], row["low"], row["high"]) == pytest.approx(want)


@pytest.mark.parametrize("regime", ["reported", "true"])
def test_regimes_again(tiny: Run, regime: str) -> None:
    def diluted(events: Any) -> np.ndarray:
        cov = events.true_cov[:, 0] * (0.25 if regime == "reported" else 1.0)
        return study.dilution_coordinate_many(events.estimate[:, 0], cov, events.hbr) > 0

    plain = Plain(tiny)
    for name, group in (("diluted", diluted), ("robust", lambda e: ~diluted(e))):
        fuel, risk = plain.both("toy-B", "k1 mdp", HALF, group=group)
        row = one_row(
            tiny.tables["contributions by regime"], run="main", generator="toy-B",
            policy="k1 mdp", group=f"{name}, {regime}", **{"k long": 0.5},
        )  # fmt: skip
        weight = []
        for pair in (0, 1):
            blocks = [
                study.events_of(tiny.config, At("main", "toy-B", pair), "score", b) for b in (0, 1)
            ]
            weight.append(np.mean([(e.weight * group(e)).mean() for e in blocks]))
        for q, x in (("fuel", fuel), ("risk", risk), ("weight", weight)):
            got = (row[q], row[f"{q} low"], row[f"{q} high"])
            assert got == pytest.approx(plain.interval(x, plain.T), rel=1e-6, abs=1e-15)


@pytest.mark.parametrize(
    ("run", "side", "k"),
    [("main", "wide k1 mdp", (0.5, 1.0)), ("main", "wide R0", (2.0, 2.0)),
     ("fixed radius", "k1 mdp", HALF)],
)  # fmt: skip
def test_descriptive_splits_again(tiny: Run, run: str, side: str, k: Any) -> None:
    plain = Plain(tiny, "radius", "radius") if run == "fixed radius" else Plain(tiny)
    rr, rt, tr, tt = (
        plain.both("toy-A", side, d, b) for d, b in ((k, k), (k, ONE), (ONE, k), (ONE, ONE))
    )
    for n, of in enumerate(("fuel", "risk")):
        row = one_row(
            tiny.tables["split of the added risk and fuel"], run=run, policy=side, of=of,
            **{"k long": k[0], "k short": k[1]},
        )  # fmt: skip
        for name, x in (("rr", rr), ("tt", tt), ("decision_first", rt - tt),
                        ("sizing_first", tr - tt), ("sizing_second", rr - rt)):  # fmt: skip
            got = (row[name], row[f"{name} low"], row[f"{name} high"])
            want = plain.interval(x[n], plain.T)
            assert got == pytest.approx(want, rel=1e-6, abs=1e-9 * abs(rr[n]).max()), name


def test_risk_after_a_burn_again(tiny: Run) -> None:
    goal, k = study.R0.goal, 0.5
    for g in TINY.generators:
        measured, formula = [], []
        for pair in (0, 1):
            left, form, burned = 0.0, 0.0, 0.0
            for block in (0, 1):
                e = study.events_of(tiny.config, At("main", g, pair), "score", block)
                out, waiting = evaluate(study.R0, e, k), np.ones(len(e.hbr), bool)
                left += (e.weight * out.risk)[out.fuel > 0].sum()
                burned += e.weight[out.fuel > 0].sum()
                for i in np.flatnonzero(e.hours <= 24):
                    pc = study.pc_circle_many(e.estimate[:, i], k**2 * e.true_cov[:, i], e.hbr)
                    now = waiting & (pc >= 1e-4)
                    waiting &= ~now
                    peak = e.hbr[now] ** 2 / (2 * np.linalg.det(e.true_cov[now, i]) ** 0.5)
                    form += (e.weight[now] * peak * (goal * k**2 / peak) ** k**2).sum()
            measured.append(left / burned)
            formula.append(form / burned)
        row = one_row(tiny.tables["risk after a burn of R0"], generator=g, k=k)
        want = Plain.interval(measured, Plain.T)
        assert (row["measured"], row["low"], row["high"]) == pytest.approx(want)
        assert row["closed form"] == pytest.approx(np.mean(formula))


@pytest.mark.parametrize(("name", "ks"), [("k1", (1.0,)), ("h1", (0.5, 1.0))])
def test_mdp_versions_again(tiny: Run, name: str, ks: tuple[float, ...]) -> None:
    plain, g, told = Plain(tiny), "toy-A", False  # in toy-B every ratio is 1
    for version in ("time", "dilution"):
        row = one_row(
            tiny.tables["fuel at the cap of each MDP version"], generator=g, version=version,
            **{"tuned for": "H1" if name == "h1" else "k = 1"},
        )  # fmt: skip
        a, b = (
            np.array([plain.fuel_at_cap(g, p, f"{name} {v}", ks, tiny.config.caps[g])[0]
                      for p in (0, 1)])
            for v in (version, "mdp")
        )  # fmt: skip
        if min(*a, *b) <= 0.0:
            assert row["fuel ratio"] is None
            continue
        assert row["fuel ratio"] == pytest.approx((a / b).mean(), rel=2e-3)
        told |= abs(row["fuel ratio"] - 1.0) > 4e-3
    assert told  # a ratio of 1 would also be right the wrong way round


def test_a_case_with_a_known_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Miss at zero and a small radius: every event burns at once, and Pc is a formula."""
    from dilution_audit import Events
    from dilution_audit.scenario import HOURS

    n, sigma, radius = 400, 0.2, 0.004
    events = Events(
        HOURS.copy(), np.full(n, radius), np.ones(n), np.zeros((n, 9, 2)),
        np.broadcast_to(sigma**2 * np.eye(2), (n, 9, 2, 2)).copy(), np.zeros((n, 2)), 8.0,
    )  # fmt: skip
    config = dataclasses.replace(TINY, block=n)
    monkeypatch.setattr(study, "events_of", lambda *_: events)
    monkeypatch.setattr(study, "load_sides", lambda _: {})
    cells = study.split_cells(["R0"], [(0.5, 0.5)])
    rows, _ = study.score_block(config, At("main", "toy-A", 0), "score", 0, cells, Path(), 1.0)
    found = study.Results([*rows, Row("share", "R0", 0.0)])
    peak, goal = radius**2 / (2 * sigma**2), study.R0.goal  # 2e-4, above the threshold of 1e-4
    left = peak * (goal * 0.25 / peak) ** 0.25  # after a burn sized with half the true sigma
    assert found.mixed("risk", "R0", (0.5, 0.5)) == pytest.approx(left, rel=1e-3)
    assert found.mixed("risk", "R0", (0.5, 0.5), (1.0, 1.0)) == pytest.approx(goal, rel=1e-3)
    assert found.mixed("risk", "R0", (1.0, 1.0), (0.5, 0.5)) == pytest.approx(left, rel=1e-3)
    move = sigma * np.sqrt(2 * np.log(peak / goal))
    assert found.mixed("fuel", "R0") == pytest.approx(move / (24 * 3600), rel=1e-3)
    [formula] = [r.value for r in study.closed_form(config, At("main", "toy-A", 0), 0, [0.5])[0]
                 if r.quantity == "formula"]  # fmt: skip
    assert formula == pytest.approx(left, rel=1e-6)


def test_the_formula_uses_the_first_burn() -> None:
    config, at = dataclasses.replace(TINY, block=300), At("main", "toy-A", 0)
    events = study.events_of(config, at, "score", 0)
    seen = events.observed(0.5)
    total = 0.0
    waited = 0
    for n in range(300):
        for i in np.flatnonzero(events.hours <= 24):
            if study.pc_circle_many(seen.miss[[n], i], seen.cov[[n], i], seen.hbr[[n]]) >= 1e-4:
                peak = events.hbr[n] ** 2 / (2 * np.linalg.det(events.true_cov[n, i]) ** 0.5)
                total += events.weight[n] * peak * (study.R0.goal / 4 / peak) ** 0.25 / 300
                waited += events.hours[i] > 8
                break
    assert waited > 0  # a later update would have given another number
    rows, _ = study.closed_form(config, at, 0, [0.5])
    assert next(r.value for r in rows if r.quantity == "formula") == pytest.approx(total)


# ---------------------------------------------------------------- scoring


def test_groups_add_up(tiny: Run) -> None:
    found = Store(tiny.config, "main", tiny.root).read("toy-A-1")
    for side, k, q in itertools.product(
        ("R0", "h1 mdp", "stress rule", "wide k1 mdp"), (0.5, 1.0), ("risk", "fuel", "weight")
    ):
        where = (0.5, 1.0) if side.startswith("wide") and k == 0.5 else (k, k)
        total = found.mixed(q, side, where)
        for regime in ("reported", "true"):
            parts = [
                found.mixed(q, side, where, group=f"{x}, {regime}") for x in ("diluted", "robust")
            ]
            assert sum(parts) == pytest.approx(total, rel=1e-9)
            assert min(parts) >= 0.0
    # Halving the reported sigma moves events from diluted to robust.
    reported = [found.get("weight", "R0 0", (k, k), group="diluted, reported") for k in (0.5, 1.0)]
    assert reported[0] < reported[1]
    assert reported[1] == found.get("weight", "R0 0", (0.5, 0.5), group="diluted, true")


def test_fuel_of_the_most_expensive_events() -> None:
    fuel, weight = np.array([5.0, 1.0, 9.0, 0.0]), np.array([2.0, 1.0, 1.0, 4.0])
    first = study.dearest(fuel, weight, 2.0)
    assert first.tolist() == [[9.0, 5.0], [1.0, 2.0]]
    assert study.dear_fuel([(1.0, first)], 2.0) == 9 * 1 + 5 * 1  # only half of the second event
    second = study.dearest(np.array([7.0, 6.0]), np.array([1.0, 1.0]), 2.0)
    assert study.dear_fuel([(1.0, first), (1.0, second)], 2.0) == 9 + 7
    # A mixture: half the weight of each policy.
    assert study.dear_fuel([(0.5, first), (0.5, second)], 2.0) == 0.5 * (9 + 7 + 6 + 5)


def test_a_rare_policy_can_hold_the_dearest_events(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A policy used in 1 of 10 events needs 10 times the weight. Pooled over two blocks."""
    cells = [Row("fuel", f"x {i}", 0.0) for i in (0, 1)]
    rare = np.stack([np.arange(30.0, 0.0, -1.0), np.ones(30)])
    often = np.stack([np.full(5, 0.5), np.ones(5)])
    for b in (0, 1):
        dear = {cells[0]: often, cells[1]: rare}
        monkeypatch.setattr(study, "score_block", lambda dear=dear: (cells, dear))
        study.store_score(tmp_path / f"{b}.npz")
    files = [tmp_path / f"{b}.npz" for b in (0, 1)]
    rows = list(study._pooled_rows(files, [Row("share", "x", 0.1)], 2.0))
    # Weight 2 is filled by the 20 dearest events of the rare policy: 30, 30, 29, 29, ...
    assert rows[-1].quantity == "dear fuel"
    assert rows[-1].value == pytest.approx(0.1 * 2 * sum(range(21, 31)) / 200)


def test_the_dear_share_again(tiny: Run) -> None:
    fuel, weight = [], []
    for block in (0, 1):
        events = study.events_of(tiny.config, At("main", "toy-B", 0), "score", block)
        fuel += evaluate(study.R0, events).fuel.tolist()
        weight += events.weight.tolist()
    left, total = 0.01 * len(fuel), 0.0
    for f, w in sorted(zip(fuel, weight, strict=True), reverse=True):
        total += f * min(w, left)
        left -= min(w, left)
    found = Store(tiny.config, "main", tiny.root).read("toy-B-0")
    assert found.get("dear fuel", "R0") == pytest.approx(total / len(fuel))

    # The same for every mixture, with the weight of each policy times its chance.
    mixtures = 0
    for g, pair, name in itertools.product(
        TINY.generators, (0, 1), ("h1 mdp", "k1 mdp", "k1 rule")
    ):
        path = tiny.root / "tiny" / "main" / f"{g}-{pair}-policies.npz"
        policies, share, *_ = study.load_sides(path)[name]
        mixtures += 0.0 < share < 1.0
        pool = []
        for block in (0, 1):
            events = study.events_of(tiny.config, At("main", g, pair), "score", block)
            for p, chance in zip(policies, (1.0 - share, share), strict=True):
                burned = evaluate(p, events).fuel
                pool += zip(burned.tolist(), (chance * events.weight).tolist(), strict=True)
        left, total = 0.01 * 2_000, 0.0
        for f, w in sorted(pool, reverse=True):
            total += f * min(w, left)
            left -= min(w, left)
        found = Store(tiny.config, "main", tiny.root).read(f"{g}-{pair}")
        assert found.get("dear fuel", name) == pytest.approx(total / 2_000)
    assert mixtures > 3


def test_cells_of_the_main_run() -> None:
    config = dataclasses.replace(
        TINY, split_ks=(0.5, 0.71), caps={"toy-A": 1.0, "toy-B": 2.0}, blocks=5,
        stress_caps={"toy-A": 3.0, "toy-B": 4.0}, radius_caps={"toy-A": 5.0},
        grid_k1=Refined(1, 0, 0, 2, 1), grid_h1=Refined(0, 1, 0, 8, 6),
    )  # fmt: skip
    plans = study.main_plans(config)
    a, b = plans["toy-A"], plans["toy-B"]
    assert [s[:4] for s in b.searches] == [
        ("h1", (0.5, 1.0), 2.0, Refined(0, 1, 0, 8, 6)),
        ("stress", (0.5, 1.0), 4.0, Refined(0, 1, 0, 8, 6)),
        ("k1", (1.0,), 2.0, Refined(1, 0, 0, 5, 1)),  # trains on N when that is larger
        ("reached", (1.0,), 2.0, Refined(1, 0, 0, 5, 1)),
    ]
    assert [(s.halved, s.only_reached, s.rules) for s in a.searches] == [
        (False, False, True), (True, False, True), (False, False, True), (False, True, False),
    ]  # fmt: skip
    one, half = (1.0, 1.0), (0.5, 0.5)
    for side, burns in (("R0", 1), ("R0", 2), ("k1 rule", 1), ("k1 rule", 2), ("k1 mdp", 1)):
        mine = {c[1:3] for c in a.cells if c.side == side and c.burns == burns}
        for k in (half, (0.71, 0.71)):
            assert {(k, k), (k, one), (one, k), (one, one)} <= mine
    assert not [c for c in a.cells if c.side == "k1 mdp" and c.burns == 2]
    assert not b.wide
    assert Cell("k1 mdp", (0.5, 1.0), one) in a.wide
    assert Cell("R0", one, one, full=True) in a.wide
    fixed = study.radius_plans(config)
    assert list(fixed) == ["toy-A"]
    assert fixed["toy-A"].searches[0][:3] == ("k1", (1.0,), 5.0)
    [again] = study.explore_plans(config)["toy-B"].searches
    assert (again.ks, again.cap, again.halved, again.only_reached) == ((0.5, 1.0), 2.0, False, True)


# ---------------------------------------------------------------- report


def test_the_report_has_every_registered_output(tiny: Run) -> None:
    t = tiny.tables
    row = t["rule against MDP"][0]
    assert {
        "Q", "low", "high", "half-width of log Q", "Q without the move", "rule valid", "mdp valid",
        "rule: cap not met in tuning", "mdp: cap not met in tuning", "pairs without Q", "verdict",
        "rule: no point at equal risk", "mdp: no point at equal risk",
        "largest gain left in the MDP grid",
    } <= set(row)  # fmt: skip
    assert {"share before", "share after"} <= set(t["mixtures before and after the move"][0])
    versions = t["fuel at the cap of each MDP version"]
    assert {(r["tuned for"], r["version"]) for r in versions} == set(
        itertools.product(("k = 1", "H1"), ("time", "dilution"))
    )
    assert {r["check"] for r in t["convergence of the MDP"]} == {"grid", "converge"}
    assert {r["doubled"] for r in t["convergence of the MDP"] if r["check"] == "converge"} == {
        "pc", "cost", "dilution", "train", "parts",
    }  # fmt: skip
    wide = [r for r in t["split of the added risk and fuel"] if r["policy"] == "wide k1 mdp"]
    assert {(r["k long"], r["k short"], r["interval"]) for r in wide} == {
        (2.0, 2.0, 95.0), (0.5, 1.0, 95.0),
    }  # fmt: skip
    for name in ("caps", "risk relative to the cap", "which error adds more risk",
                 "risk after a burn of R0", "MDP trained on reached events",
                 "fuel and its most expensive events", "contributions by regime",
                 "burns decided by a fallback", "training events before the first round",
                 ):  # fmt: skip
        assert t[name]
    assert {"risk low", "fuel high", "weight low"} <= set(t["contributions by regime"][0])
    seen = [r for r in t["split of the added risk and fuel"] if r["seen before"]]
    assert {r["run"] for r in seen} == {"main"}
    assert {(r["policy"], r["k"]) for r in t["which error adds more risk"] if r["seen before"]} == {
        ("R0", 0.5)
    }  # fmt: skip
    for r in t["risk relative to the cap"]:
        assert r["standard error / cap"] == pytest.approx(
            r["standard error / risk"] * r["risk / cap"]
        )
    assert t["events of the main run"] == [{"events per seed": 2_000, "note": None}]
    assert {(r["policy"], r["k long"], r["burns"]) for r in seen} == {
        ("R0", 0.5, 1),
        ("R0", 0.5, 2),
    }
    for r in t["rule against MDP"]:
        check = "grid" if r["run"].startswith("k = 1") else "converge"
        gains = [x["fuel saved"] for x in t["convergence of the MDP"] if x["check"] == check]
        assert r["largest gain left in the MDP grid"] == max(gains)  # one round
        found = Store(tiny.config, check, tiny.root).read("round-1")
        shares = [x for (q, side, *_), x in found.rows.items()
                  if q == "fallback" and side in ("base time", "base dilution")]  # fmt: skip
        assert len(shares) == 2 * len(tiny.config.generators)
        assert r["fallback share of the MDP grid"] == max(shares)
    text = (tiny.root / "tiny" / "report.md").read_text(encoding="utf-8")
    assert text.index("## Risk relative to the cap") < text.index("## Rule against MDP")
    figures = {p.name for p in (tiny.root / "tiny" / "figures").iterdir()}
    assert len(figures) == 12


def test_the_exploratory_repeat_of_h1(
    tiny: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = shutil.copytree(tiny.root, tmp_path / "copy")
    monkeypatch.setattr(report, "reached", lambda *_: [{"generator": "toy-A", "repeat H1": True}])
    with Runner(min(4, os.cpu_count() or 1)) as runner:
        cli.explore(cli.Session(tiny.config, root, runner, say=lambda _: None))
    tables = report.summarise(tiny.config, root)
    for name, new in (("rule against MDP", 2), ("burns decided by a fallback", 2)):
        found = [r for r in tables[name] if r["run"] == report.EXPLORATORY]
        assert len(found) == new
        assert len(tables[name]) == len(tiny.tables[name]) + new
    assert {r["policy"] for r in found} == {"reached h1 mdp"}


def test_the_fuel_figure_marks_a_run_that_is_not_valid() -> None:
    from matplotlib import pyplot as plt

    row = {"run": "H1", "generator": "g", "Q": 1.0, "low": 0.9, "high": 1.1}
    rows = [row | {"rule valid": a, "mdp valid": b} for a, b in ((1, 1), (0, 1), (1, 0))]
    figure = figures._fuel(plt, {"rule against MDP": rows})
    labels = [t.get_text() for t in figure.axes[0].get_yticklabels()]
    plt.close(figure)
    assert labels == ["H1, g", "H1, g (not valid)", "H1, g (not valid)"]


def test_only_the_cells_at_half_sigma_were_seen_before(
    tiny: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs = report.pairs_of(Store(tiny.config, "main", tiny.root), "toy-A")
    found = report.cell_split(pairs, "R0", study.same(0.5))
    monkeypatch.setattr(report, "cell_split", lambda *_: found)
    for k, seen in ((0.5, True), (0.71, False)):
        rows = report._split_rows("main", "toy-A", pairs, "R0", study.same(k), True)
        assert {r["seen before"] for r in rows} == {seen}


def test_claims_need_every_generator_and_a_second_burn() -> None:
    def row(policy: str, g: str, burns: int, claim: str) -> dict[str, Any]:
        return {"run": "main", "generator": g, "policy": policy, "k long": 0.5, "burns": burns,
                "claim": claim}  # fmt: skip

    size, none = "burn size", "no clear difference"
    rows = [
        *(row("R0", g, b, size) for g in "AB" for b in (1, 2)),
        *(row("k1 rule", g, 1, size) for g in "AB"),
        row("k1 rule", "A", 2, size),
        row("k1 rule", "B", 2, none),
        row("k1 mdp", "A", 1, size),
        row("k1 mdp", "B", 1, "decision"),
    ]
    assert [(r["adds more risk"], r["second burn"]) for r in report.claims(rows)] == [
        (size, "holds"), (size, "depends on the single burn"), (none, "not checked"),
    ]  # fmt: skip


def comparison(rule_fuel: float, met: float = 1.0) -> report.Comparison:
    """Two pairs with invented fuel and risk. The rule is a mixture, the MDP a single policy."""

    def results(noise: float) -> study.Results:
        rows = [Row("share", "rule", 0.5), Row("share", "mdp", 0.0), Row("met", "mdp", 1.0),
                Row("met", "rule", met)]  # fmt: skip
        for i, (fuel, risk) in enumerate(((1.0, 2.0), (rule_fuel, 0.6))):
            rows += [Row("fuel", f"rule {i}", fuel), Row("risk", f"rule {i}", risk)]
            rows += [Row("fuel", f"mdp {i}", 1.0 + noise), Row("risk", f"mdp {i}", 0.9)]
        return study.Results(rows)

    files = {"g": [results(0.0), results(0.001)]}
    return report.Comparison("x", files, files, ("rule", "mdp"), (1.0,), {"g": 1.0})


def test_a_pair_without_q_makes_h1_not_tested() -> None:
    fine = comparison(0.9)
    assert fine.without_q("g") == 0
    assert fine.q("g") is not None
    # From (1, 2) to (-0.5, 0.6): at a risk of 1 the fuel is below zero.
    bad = comparison(-0.5)
    assert bad.without_q("g") == 2
    assert bad.q("g") is None
    assert bad.verdict() == "not tested"
    assert not comparison(0.9, met=0.0).valid("rule", "g")


def test_a_side_without_fuel_leaves_q_empty() -> None:
    [row] = comparison(-1.0).rows()  # the rule is an even mixture of fuel 1 and -1
    assert (row["Q"], row["Q without the move"]) == (None, None)
    [row] = comparison(0.9).rows()
    assert row["Q without the move"] == pytest.approx(0.95 / 1.001**0.5)


def test_one_generator_without_q_is_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    fine, bad = comparison(0.9), comparison(-0.5)
    files = {"a": fine.files["rule"]["g"], "b": bad.files["rule"]["g"]}
    both = report.Comparison("x", files, files, ("rule", "mdp"), (1.0,), {"a": 1.0, "b": 1.0})
    monkeypatch.setattr(report.Comparison, "valid", lambda *_: True)
    assert both.q("a") is not None
    assert both.verdict() == "not tested"


def test_no_ratio_of_fuel_that_is_not_positive() -> None:
    good, bad = comparison(0.9).files["rule"]["g"], comparison(-0.5).files["rule"]["g"]
    fine = report.fuel_ratio(good, "rule", "mdp", (1.0,), 1.0)
    # The rule moves from risks 2 and 0.6 to 1, so fuel 0.9 + 0.1 * 0.4 / 1.4; the MDP stays.
    assert fine["fuel ratio"] == pytest.approx((0.9 + 0.04 / 1.4) * (1 + 1 / 1.001) / 2)
    assert fine["pairs without a ratio"] == 0
    for top, bottom in (("rule", "mdp"), ("mdp", "rule")):
        found = report.fuel_ratio(bad, top, bottom, (1.0,), 1.0)
        assert list(found.values()) == [None, None, None, 2, 0]


def test_fuel_that_is_not_at_the_cap_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    def off(pairs: list[study.Results], top: str, bottom: str) -> int:
        n: int = report.fuel_ratio(pairs, top, bottom, (1.0,), 1.0)["pairs off the cap"]
        return n

    fine, missed = (comparison(0.9, met).files["rule"]["g"] for met in (1.0, 0.0))
    assert off(fine, "rule", "mdp") == 0
    assert off([fine[0], missed[1]], "rule", "mdp") == off([fine[0], missed[1]], "mdp", "rule") == 1
    monkeypatch.setattr(study.Results, "at_equal_risk", lambda *_: Moved(0.5, 1.0, True))
    assert off(fine, "rule", "mdp") == 2


def test_reached_training_repeats_h1_if_it_saves_or_cannot_be_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = dataclasses.replace(TINY, caps={"g": 1.0})
    for ratio, off, repeat in ((None, 0, True), (0.99, 0, True), (0.995, 0, False), (1.2, 1, True)):
        found = {"fuel ratio": ratio, "pairs off the cap": off}
        monkeypatch.setattr(report, "fuel_ratio", lambda *_, x=found: x)
        assert report.reached(config, {"g": []})[0]["repeat H1"] is repeat


def test_more_events_also_train_the_mdp() -> None:
    caps = {"toy-A": 1.0, "toy-B": 1.0}
    grids = {"grid_h1": Refined(train=4), "grid_k1": Refined(train=16)}
    c = dataclasses.replace(
        TINY, caps=caps, stress_caps=caps, radius_caps=caps, blocks=9, **grids
    )  # fmt: skip
    found = {x.name: x.refined.train for x in study.main_plans(c)["toy-A"].searches}
    assert found == {"h1": 9, "stress": 9, "k1": 16, "reached": 16}
    assert study.explore_plans(c)["toy-A"].searches[0].refined.train == 9
    assert study.radius_plans(c)["toy-A"].searches[0].refined.train == 16


def test_a_grid_check_stops_if_no_mdp_meets_the_cap(tmp_path: Path) -> None:
    config = dataclasses.replace(TINY, caps={"toy-A": 1e-30, "toy-B": 1e-30}, block=300)
    with pytest.raises(ValueError, match="no MDP meets the cap"):
        cli.check_grid(cli.Session(config, tmp_path, Runner(1), say=lambda _: None), "grid")


# ---------------------------------------------------------------- convergence and pilot


def invented(monkeypatch: pytest.MonkeyPatch, thin: list[float], gains: list[dict]) -> list[str]:
    """Replace the searches by invented fuel and fallback shares."""
    calls = []

    def fake(store: Store, _: Any, name: str, stage: str, variants: Any, ks: Any) -> None:
        calls.append((name, stage, ks, dict(variants)))
        rows = []
        for v, g, side in itertools.product(
            variants, store.config.generators, ("mdp", "time", "dilution")
        ):
            if name.startswith("early"):
                share = thin[int(name[-1])] if (g, side) == ("toy-B", "time") else 0.0
                fuel = 1.0
            else:
                share, saved = 0.0, gains[int(name[-1]) - 1].get((v, g), 0.0)
                fuel = 1.0 - saved
            spot = Row("fuel", f"{v} {side}", fuel, group=g)
            rows += [spot, spot._replace(quantity="fallback", value=share)]
        store.save(name, rows)

    monkeypatch.setattr(cli, "run_searches", fake)
    return calls


@pytest.mark.parametrize(
    ("thin", "train"), [([0.1, 0.5, 0.5], 1), ([0.11, 0.1, 0.0], 2), ([0.9, 0.9, 0.9], 4)]
)
def test_more_training_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, thin: list[float], train: int
) -> None:
    config = dataclasses.replace(TINY, caps={"toy-A": 1.0, "toy-B": 1.0}, rounds=3)
    invented(monkeypatch, thin, [{}])
    session = cli.Session(config, tmp_path, Runner(1), say=lambda _: None)
    assert cli.check_grid(session, "converge") == Refined(train=train, parts=3)


def test_rounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = dataclasses.replace(TINY, caps={"toy-A": 1.0, "toy-B": 1.0}, rounds=3)
    gains = [
        {("pc", "toy-A"): 0.02, ("pc", "toy-B"): -0.5, ("cost", "toy-B"): 0.009},
        {("train", "toy-B"): 0.011, ("dilution", "toy-A"): 0.05},
        {("train", "toy-A"): 0.03},
    ]
    calls = invented(monkeypatch, [0.0] * 3, gains)
    session = cli.Session(config, tmp_path, Runner(1), say=lambda _: None)
    # What the last round adopts is used as well, and nothing is checked after it.
    assert cli.check_grid(session, "grid") == Refined(pc=1, dilution=1, train=4)
    assert [c[:3] for c in calls] == [
        (n, "grid", (1.0,)) for n in ("early-0", "round-1", "round-2", "round-3")
    ]
    assert calls[2][3]["base"] == Refined(pc=1, train=1)
    assert set(calls[1][3]) == {"base", "pc", "cost", "dilution", "train"}
    rows = report.convergence(Store(config, "grid", tmp_path))
    last = [r["fuel saved"] for r in rows if r["round"] == 3]
    assert max(last) == pytest.approx(0.03)


def test_rounds_again_after_a_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Old files of later rounds must not stop a repeated check, or enter its table."""
    caps = {"toy-A": 1.0, "toy-B": 1.0}
    config = dataclasses.replace(TINY, caps=caps, rounds=3)
    gains = [{("pc", "toy-A"): 0.02}, {("pc", "toy-A"): 0.02}, {}]
    invented(monkeypatch, [0.5, 0.5, 0.0], gains)
    session = cli.Session(config, tmp_path, Runner(1), say=lambda _: None)
    cli.check_grid(session, "grid")
    monkeypatch.setattr(study, "source_hash", lambda: "after the fix")
    invented(monkeypatch, [0.0] * 3, gains)
    again = dataclasses.replace(session, again=True)
    assert cli.check_grid(again, "grid") == Refined(pc=2, train=1)
    assert len(report.convergence(again.store("grid"))) == 3 * 4 * 2


def test_the_pilot_shows_only_precision(tiny: Run) -> None:
    shown = tiny.said["pilot"]
    allowed = (
        r"pilot: toy-[AB], pair \d of 2 is finished",
        r"pilot: toy-[AB], half-width of log Q: [\d.]+%",
        r"pilot: toy-[AB], (R0|h1 rule|h1 mdp), k = [\d.]+, relative standard error of risk: "
        r"[\d.]+%",
        r"pilot: with \d+ blocks, a task of the main run needs [\d.]+ GB of memory",
    )
    assert len(shown) == 4 + 2 + 12 + 1
    assert all(any(re.fullmatch(p, line) for p in allowed) for line in shown), shown
    assert int(tiny.said["blocks"][0]) >= 1
    assert {p.name for p in (tiny.root / "tiny").iterdir()} >= {"blind"}
    assert not (tiny.root / "tiny" / "pilot").exists()
    for step in ("main", "radius", "explore"):  # progress only
        assert all(re.search(r"finished$|not needed$", line) for line in tiny.said[step])


def test_the_pilot_stops_without_a_value(tiny: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report.Comparison, "without_q", lambda *_: 1)
    said: list[str] = []
    config = dataclasses.replace(tiny.config, blocks=None)
    with pytest.raises(cli.Stop, match=r"in 2 cases .* public log") as error:
        cli.pilot(cli.Session(config, tiny.root, Runner(1), say=said.append))
    assert said == []
    assert not re.search(r"\d\.\d|e-\d", str(error.value))


def test_a_logged_decision_lets_a_stopped_pilot_pass(
    tiny: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(report.Comparison, "without_q", lambda *_: 1)
    config = dataclasses.replace(tiny.config, blocks=7)
    session = cli.Session(config, tiny.root, cli.NothingToRun(), say=lambda _: None)
    with pytest.raises(cli.Stop, match="public log"):
        cli.check_decided(session)
    noted = dataclasses.replace(config, blocks_note="the pilot stopped, logged on 1 January")
    said: list[str] = []
    cli.check_decided(dataclasses.replace(session, config=noted, say=said.append))
    assert "pilot: in 2 cases" in said[-1]


# ---------------------------------------------------------------- restarts and refusals


def test_finished_pairs_are_not_computed_again(tiny: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*_: Any, **__: Any) -> None:
        raise AssertionError("this was computed already")

    monkeypatch.setattr(study, "tune", never)
    cli.main_run(cli.Session(tiny.config, tiny.root, Runner(1), say=never))
    other = dataclasses.replace(tiny.config, blocks=3)
    with pytest.raises(study.Stale):
        cli.main_run(cli.Session(other, tiny.root, Runner(1)))


def test_the_report_needs_every_pair(tiny: Run) -> None:
    path = Store(tiny.config, "main", tiny.root).path("toy-B-1")
    data = path.read_bytes()
    path.unlink()
    try:
        with pytest.raises(FileNotFoundError):
            report.summarise(tiny.config, tiny.root)
    finally:
        path.write_bytes(data)


@pytest.mark.parametrize(
    ("name", "wrong"),
    [("stress_caps", {"toy-A": 1.0, "toy-B": 1.0}), ("grid_k1", Refined(9)),
     ("grid_h1", Refined(9)), ("blocks", 99)],
)  # fmt: skip
def test_reproduce_stops_if_a_decision_differs(tiny: Run, name: str, wrong: Any) -> None:
    right = dataclasses.replace(tiny.config, blocks=int(tiny.said["blocks"][0]))
    config = dataclasses.replace(right, **{name: wrong})
    with pytest.raises(cli.Stop, match=f"{name} in the config is not what this run gives"):
        cli.reproduce(cli.Session(config, tiny.root, Runner(1), say=lambda _: None))


@pytest.mark.parametrize("step", ["main", "radius", "explore", "report"])
def test_later_steps_check_what_was_decided(tiny: Run, step: str) -> None:
    right = dataclasses.replace(tiny.config, blocks=int(tiny.said["blocks"][0]))
    caps = {g: 10 * x for g, x in (right.caps or {}).items()}
    said: list[str] = []
    session = cli.Session(
        dataclasses.replace(right, caps=caps), tiny.root, Runner(1), say=said.append
    )
    with pytest.raises(cli.Stop, match="caps in the config is not what this run gives"):
        cli.run(step, session)
    assert said == []


@pytest.mark.parametrize("step", ["main", "report"])
def test_later_steps_never_run_an_earlier_one(tiny: Run, tmp_path: Path, step: str) -> None:
    session = cli.Session(tiny.config, tmp_path, Runner(1), say=lambda _: None)
    with pytest.raises(cli.Stop, match="run the steps cap, grid, converge and pilot first"):
        cli.run(step, session)
    assert not list(tmp_path.rglob("*.parquet"))


def test_another_n_needs_a_note(tiny: Run) -> None:
    config = dataclasses.replace(tiny.config, blocks=99)
    session = cli.Session(config, tiny.root, cli.NothingToRun(), say=lambda _: None)
    with pytest.raises(cli.Stop, match="blocks in the config"):
        cli.check_decided(session)
    noted = dataclasses.replace(config, blocks_note="too large, logged on 1 January")
    cli.check_decided(dataclasses.replace(session, config=noted))
    # The note itself changes no file.
    assert Store(noted, "main", tiny.root).stamp == Store(config, "main", tiny.root).stamp


def test_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=x", "-c", "user.email=x@example.com", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )  # fmt: skip

    path = tmp_path / "study.toml"
    path.write_bytes(b"a = 1\n")
    config = dataclasses.replace(TINY, generators=("G-A", "G-B"))
    git("init", "-q")
    code = tmp_path / "src" / "cli.py"
    copy = tmp_path / ".venv" / "cli.py"  # an old installed copy inside the repo
    code.parent.mkdir()
    copy.parent.mkdir()
    code.write_bytes(b"x = 1\n")
    git("add", ".")
    git("commit", "-qm", "x")
    with pytest.raises(cli.Stop, match="installed package is not the one"):
        cli.guard(path, config, "cap")
    monkeypatch.setattr(cli, "__file__", str(code))
    for any_config in (config, TINY):  # result files name the commit of the current folder
        with pytest.raises(cli.Stop, match="start this from"):
            cli.guard(path, any_config, "cap")
    monkeypatch.chdir(code.parent)  # a subfolder would get a results folder of its own
    for any_config in (config, TINY):
        with pytest.raises(cli.Stop, match="start this from"):
            cli.guard(path, any_config, "cap")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "__file__", str(copy))
    with pytest.raises(cli.Stop, match="installed package is not the one"):
        cli.guard(path, config, "cap")
    monkeypatch.setattr(cli, "__file__", str(code))
    cli.guard(path, config, "cap")
    with pytest.raises(cli.Stop, match="in the tag"):
        cli.guard(path, config, "main")
    git("tag", "prereg-v1.1")
    cli.guard(path, config, "main")
    git("config", "core.autocrlf", "true")  # the usual setting of Git for Windows
    path.unlink()
    git("checkout", "--", path.name)
    assert path.read_bytes() == b"a = 1\r\n"
    cli.guard(path, config, "main")
    git("config", "core.autocrlf", "false")
    path.write_bytes(b"a = 2\n")
    with pytest.raises(cli.Stop, match="commit or undo"):
        cli.guard(path, config, "cap")
    git("commit", "-qam", "y")
    cli.guard(path, config, "pilot")
    for step in ("main", "radius", "explore", "report", "reproduce"):
        with pytest.raises(cli.Stop, match="not the file in the tag"):
            cli.guard(path, config, step)
    cli.guard(path, TINY, "main")  # invented events need no tag
    path.write_bytes(b"a = 1\n")
    code.write_bytes(b"x = 2\n")
    git("commit", "-qam", "z")
    cli.guard(path, config, "pilot")
    with pytest.raises(cli.Stop, match="the code in src is not the code in the tag"):
        cli.guard(path, config, "main")


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["main", str(ROOT / "study" / "nothing.toml")]) == 1
    text = (ROOT / "study" / "toy.toml").read_text(encoding="utf-8")
    path = tmp_path / "toy.toml"
    path.write_text(text.split("# Decided")[0].replace("5_000", "200"), encoding="utf-8")
    where = ["--results", str(tmp_path / "out"), "--workers", "1"]
    assert cli.main(["main", str(path), *where]) == 1
    assert "decide 'caps' first" in capsys.readouterr().err
    assert cli.main(["cap", str(path), *where]) == 0
    printed = capsys.readouterr().out
    line = next(x for x in printed.splitlines() if x.startswith("caps = "))
    path.write_text(path.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
    caps = study.load(path).caps
    assert caps is not None
    assert list(caps) == ["toy-A", "toy-B"]
    grid = Refined(1, 2, 0, 8, 6)
    path.write_text(f"{text.split('# Decided')[0]}\ngrid_h1 = {cli.toml(grid)}\n")
    assert study.load(path).grid_h1 == grid


def test_a_missing_library_stops_the_command_at_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    assert cli.main(["cap", str(ROOT / "study" / "toy.toml")]) == 1
    assert "[study]" in capsys.readouterr().err


# ---------------------------------------------------------------- the real study


def test_no_git_stops_the_command_at_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", "")
    assert cli.main(["cap", str(ROOT / "study" / "toy.toml")]) == 1
    assert "install git" in capsys.readouterr().err


def test_one_pair_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = (ROOT / "study" / "toy.toml").read_text(encoding="utf-8")
    path = tmp_path / "toy.toml"
    path.write_text(text.replace("pairs = 3", "pairs = 1"), encoding="utf-8")
    assert cli.main(["cap", str(path), "--workers", "1", "--results", str(tmp_path)]) == 1
    assert "at least 2" in capsys.readouterr().err


def test_a_killed_process_gives_advice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def killed(*_: Any) -> None:
        raise BrokenProcessPool("a long technical text")

    monkeypatch.setattr(cli, "run", killed)
    path = str(ROOT / "study" / "toy.toml")
    assert cli.main(["cap", path, "--workers", "1", "--results", str(tmp_path)]) == 1
    assert "smaller --memory" in capsys.readouterr().err


def test_study_config_has_the_registered_values() -> None:
    """Typed from prereg/HYPOTHESES.md, sections 4 to 9."""
    c = study.load(ROOT / "study" / "study.toml")
    assert (c.generators, c.pairs, c.rounds, c.target) == (("G-A", "G-B"), 10, 3, 0.02)
    assert (c.h1_ks, c.split_ks) == ((0.5, 0.71, 1.0), (0.5, 0.71))
    assert set(c.wide_ks) == {
        (1.41, 1.41), (2.0, 2.0), (0.5, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0),
    }  # fmt: skip
    assert c.inflations == (1.0, 1.41, 2.0, 2.83, 4.0)
    assert c.goals == (10**-5.5, 1e-5, 3e-5, 1e-4)
    assert (c.radius, c.block, c.first_seed) == (0.0056, 200_000, 1_000_000)
    assert (c.start_blocks, c.cap_blocks, c.check_blocks, c.pilot_blocks) == (16, 20, 20, 5)
    assert (study.R0.cutoff, study.R0.threshold, study.R0.inflation) == (24.0, 1e-4, 1.0)
    assert study.R0.goal == 10**-5.5
    assert study.H1_PARTS == 3


class Recorder:
    """Stands in for the runner: notes the events of every task and computes nothing."""

    workers = 1

    def __init__(self, seen: set[tuple[Any, ...]]) -> None:
        self.seen = seen

    def at_once(self, need: float) -> int:
        return 1

    def run(self, task: Any, calls: Any, need: float = 0.0) -> list[Any]:
        out = []
        for call in calls:
            c, at, *rest = call
            if task is study.store_score:
                _, c, at, *rest = call
            if (
                task is study.store_dilution
                or task is study.score_block
                or (task is study.store_score)
            ):
                study.events_of(c, at, rest[0], rest[1])
            elif task is study.closed_form:
                study.events_of(c, at, "score", rest[0])
            elif task is study.cap_block:
                study.events_of(c, at, "train", rest[0])
            else:
                assert task is study.search_setting
            out.append(([], {}))
        return out


def test_events_of_the_real_study(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Which events every step would simulate. Nothing is simulated."""
    seen: set[tuple[Any, ...]] = set()
    monkeypatch.setattr(
        study, "simulate", lambda g, n, seed, reach, radius: seen.add((g, n, seed, reach, radius))
    )
    for name in ("choose", "load_sides"):
        monkeypatch.setattr(study, name, lambda *_: {})
    monkeypatch.setattr(study, "save_sides", lambda *_: None)
    monkeypatch.setattr(study, "_pooled_rows", lambda *_: [])
    monkeypatch.setattr(study.shutil, "rmtree", lambda _: None)
    monkeypatch.setattr(Store, "save", lambda *_: None)
    both = {"G-A": 1e-6, "G-B": 1e-6}
    config = dataclasses.replace(
        study.load(ROOT / "study" / "study.toml"), caps=both, stress_caps=both, blocks=3,
        radius_caps={"G-A": 1e-6}, grid_k1=Refined(train=4), grid_h1=Refined(train=8, parts=3),
    )  # fmt: skip
    recorder: Any = Recorder(seen)
    normal, fixed = (0.005, 0.010), (0.0028, 0.0028)

    def want(stage: int, first: int, blocks: int, generators: str = "AB", pairs: int = 10,
             reach: float = 4.0, radius: tuple[float, float] = normal) -> set:  # fmt: skip
        return {
            (f"G-{g}", 200_000,
             1_000_000 * (1 + stage) + 100_000 * "AB".index(g) + 10_000 * pair + first + b,
             reach, radius)
            for g in generators for pair in range(pairs) for b in range(blocks)
        }  # fmt: skip

    def made(run: Any) -> set:
        seen.clear()
        run()
        return set(seen)

    def store(step: str) -> Store:
        return Store(config, step, tmp_path)

    def pairs(step: str, stage: str, plans: Any, blocks: int) -> set:
        s = store(step)
        return made(
            lambda: study.run_pairs(s, recorder, stage, plans(s.config), blocks, blocks, str)
        )

    train, tune, score, wide = 0, 4_000, 6_000, 8_000
    assert made(lambda: study.run_caps(store("cap"), recorder)) == want(0, train, 20) | want(
        5, train, 20, "A", radius=fixed
    )
    variants = {"base": Refined(train=4), "train": Refined(train=8)}
    for step, stage, number in (("grid", "grid", 1), ("converge", "pilot", 2)):
        s = store(step)
        assert made(
            lambda s=s, stage=stage: study.run_searches(s, recorder, "x", stage, variants, (1.0,))
        ) == want(number, train, 8, pairs=1) | want(number, tune, 20, pairs=1)
    assert pairs("pilot", "pilot", study.pilot_plans, 5) == (
        want(2, train, 8) | want(2, tune, 5) | want(2, score, 5)
    )
    assert pairs("main", "main", study.main_plans, 3) == (
        want(3, train, 8) | want(3, tune, 3) | want(3, score, 3) | want(3, wide, 3, "A", reach=8.0)
    )
    assert pairs("radius", "radius", study.radius_plans, 3) == (
        want(4, train, 4, "A", radius=fixed) | want(4, tune, 3, "A", radius=fixed)
        | want(4, score, 3, "A", radius=fixed)
    )  # fmt: skip
