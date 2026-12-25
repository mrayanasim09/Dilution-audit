"""The runner, on invented events. Nothing here touches the generators of the study."""

import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pytest

from dilution_audit import study
from dilution_audit.policy import Rule, evaluate
from dilution_audit.search import RULES, mix
from dilution_audit.study import At, Config, Refined, Results, Row, Runner, Search, Store

pytest.importorskip("pyarrow")

CONFIG = Config(
    name="test", generators=("toy-A", "toy-B"), pairs=2, block=3_000, first_seed=0,
    h1_ks=(0.5, 1.0), split_ks=(0.5,), wide_ks=((2.0, 2.0), (0.5, 1.0)), inflations=(2.0,),
    goals=(1e-5, 1e-4), radius=0.0056, target=0.2, rounds=1,
    start_blocks=2, cap_blocks=2, check_blocks=1, pilot_blocks=1,
    caps={"toy-A": 3e-4, "toy-B": 3e-4},
    stress_caps={"toy-A": 3e-4, "toy-B": 3e-4}, radius_caps={"toy-A": 3e-5},
    grid_k1=Refined(train=2), grid_h1=Refined(train=2), blocks=2,
)  # fmt: skip
AT = At("main", "toy-A", 0)
TOML = """
name = "x"
generators = ["toy-A"]
pairs = 2
block = 10
first_seed = 0
h1_ks = [0.5, 1.0]
split_ks = [0.5]
wide_ks = [[0.5, 1.0]]
inflations = [1.0]
goals = [1e-5]
radius = 0.0056
target = 0.2
rounds = 1
start_blocks = 1
cap_blocks = 1
check_blocks = 1
pilot_blocks = 1
"""


# ---------------------------------------------------------------- config and seeds


def test_config_files(tmp_path: Path) -> None:
    path = tmp_path / "x.toml"
    path.write_text(TOML + "grid_k1 = {pc = 1, cost = 0, dilution = 0, train = 4, parts = 1}\n")
    config = study.load(path)
    assert config.wide_ks == ((0.5, 1.0),)
    assert config.grid_k1 == Refined(1, 0, 0, 4, 1)
    for text, message in (
        (TOML + "pears = 3\n", "unknown setting 'pears'"),
        (TOML.replace("rounds = 1\n", ""), "'rounds' is missing"),
        (TOML.replace("pairs = 2", "pairs = 11"), "pairs must be 1 to 10"),
        (TOML + "grid_h1 = {pc = 1}\n", "grid_h1 needs exactly pc, cost, dilution, train, parts"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            study.load(path)


def test_a_step_sees_only_its_own_settings() -> None:
    with pytest.raises(ValueError, match="decide 'blocks' first"):
        study.view(dataclasses.replace(CONFIG, blocks=None), "main")
    seen = study.view(CONFIG, "cap")
    assert seen.cap_blocks == 2
    assert seen.caps is None
    assert seen.goals is None
    assert set(study.FIELDS) == {
        "cap", "grid", "converge", "pilot", "main", "radius", "explore",
    }  # fmt: skip


def test_seeds() -> None:
    config = dataclasses.replace(CONFIG, first_seed=1_000_000)
    seeds = [
        study.seed_of(config, At(stage, g, pair), role, b)
        for stage in study.STAGES
        for g in config.generators
        for pair in range(10)
        for role, (_, size) in study.ROLES.items()
        for b in (0, 1, size - 1)
    ]
    assert len(set(seeds)) == len(seeds)
    assert min(seeds) == 1_000_000
    assert study.seed_of(config, At("main", "toy-B", 7), "tune", 12) == 4_174_012
    for at, role, b in (
        (At("main", "toy-A", 10), "tune", 0),
        (AT, "tune", 2_000),
        (AT, "train", -1),
    ):
        with pytest.raises(ValueError, match="no seed"):
            study.seed_of(config, at, role, b)


def test_refined_grids() -> None:
    fine = Refined().doubled("pc").doubled("dilution").doubled("train").doubled("parts")
    assert fine == Refined(1, 0, 1, 8, 2)
    grid = fine.grid()
    assert (grid.pc_per_decade, grid.cost_bins, len(grid.dilution_edges)) == (6, 4, 7)


# ---------------------------------------------------------------- files


def test_files_keep_every_row_and_refuse_other_settings(tmp_path: Path) -> None:
    rows = [
        Row("risk", "R0 0", 1 / 3, (0.5, 1.0), (1.0, 1.0), 2, "robust, true"),
        Row("risk", "R0 0", 2 / 3, (0.5, 1.0), (0.5, 1.0), 2, "robust, true"),
    ]
    store = Store(CONFIG, "cap", tmp_path)
    assert not store.finished("a")
    store.save("a", rows)
    assert store.read("a").rows == Results(rows).rows
    assert store.read("a").get("risk", "R0 0", (0.5, 1.0), None, 2, "robust, true") == 2 / 3
    # What this step does not use may change, what it uses may not.
    assert Store(dataclasses.replace(CONFIG, blocks=9), "cap", tmp_path).finished("a")
    other = dataclasses.replace(CONFIG, block=9)
    with pytest.raises(study.Stale, match=r"a\.parquet was made with other settings"):
        Store(other, "cap", tmp_path).finished("a")
    newer = Store(other, "cap", tmp_path, again=True)
    assert not newer.finished("a")
    # The old values stay, because the plan asks to publish them next to the new ones.
    newer.save("a", [rows[0]])
    newer.save("a", [rows[0]])
    assert newer.finished("a")
    assert store.path("a.old-1").exists()
    assert store.path("a.old-2").exists()
    store.path("a.old-1").replace(store.path("a"))
    assert store.read("a").rows == Results(rows).rows


def test_files_refuse_other_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    Store(CONFIG, "cap", tmp_path).save("a", [Row("risk", "R0", 1.0)])
    monkeypatch.setattr(study, "source_hash", lambda: "other")
    with pytest.raises(study.Stale):
        Store(CONFIG, "cap", tmp_path).finished("a")


def test_files_refuse_other_library_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Store(CONFIG, "cap", tmp_path).save("a", [Row("risk", "R0", 1.0)])
    monkeypatch.setattr(study, "version", lambda _: "1.0")
    with pytest.raises(study.Stale, match="library versions"):
        Store(CONFIG, "cap", tmp_path).finished("a")


def test_a_score_survives_its_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spot = Row("fuel", "x 0", 0.0, (0.5, 1.0), (1.0, 1.0), 2, "all")
    made = [spot._replace(value=1 / 3)], {spot: np.array([[1 / 3], [2.3]])}
    monkeypatch.setattr(study, "score_block", lambda: made)
    study.store_score(tmp_path / "a.npz")
    monkeypatch.setattr(study, "score_block", lambda: 1 / 0)
    study.store_score(tmp_path / "a.npz")  # finished, so it is not computed again
    rows, dear = study.load_score(tmp_path / "a.npz")
    assert rows == made[0]
    assert dear[spot].tolist() == made[1][spot].tolist()


def test_a_half_written_file_does_not_count(tmp_path: Path) -> None:
    def fails(new: Path) -> None:
        new.write_text("half")
        raise OSError

    with pytest.raises(OSError):
        study._replace(tmp_path / "a.parquet", fails)
    assert not (tmp_path / "a.parquet").exists()


def test_the_pilot_writes_to_a_folder_that_says_so(tmp_path: Path) -> None:
    store = Store(CONFIG, "pilot", tmp_path)
    assert {store.path("a").parent.name, store.work("a").parts[-3]} == {"blind"}


# ---------------------------------------------------------------- tuning


SEARCHES = (
    Search("h1", (0.5, 1.0), 3e-4, Refined(train=2, parts=2)),
    Search("stress", (0.5, 1.0), 3e-4, Refined(train=2, parts=2), halved=True),
    Search("k1", (1.0,), 3e-4, Refined(train=1)),
    Search("reached", (1.0,), 3e-4, Refined(train=1), only_reached=True, rules=False),
)


@pytest.fixture(scope="module")
def tuned(tmp_path_factory: pytest.TempPathFactory) -> dict[str, study.Side]:
    store = Store(CONFIG, "main", tmp_path_factory.mktemp("tuned"))
    job = {AT: (store.work("x"), SEARCHES)}
    with Runner(1) as runner:
        return study.tune(store, runner, job, 2)[AT]


def test_what_is_tuned(tuned: dict[str, study.Side]) -> None:
    sides = ("rule", "mdp", "time", "dilution")
    assert set(tuned) == {f"{n} {s}" for n in ("h1", "stress", "k1") for s in sides} | {
        f"reached {s}" for s in sides[1:]
    }
    for name, side in tuned.items():
        assert side.met
        versions = [getattr(p, "dilution", None) for p in side.policies]
        if name.endswith("rule"):
            assert versions == [None, None]
        elif not name.endswith("mdp"):
            assert versions == [name.endswith("dilution")] * 2
    for n in ("h1", "stress", "k1"):  # more candidates cannot cost more
        assert tuned[f"{n} mdp"].fuel <= min(tuned[f"{n} {v}"].fuel for v in study.VERSIONS) + 1e-18


def by_hand(half: bool) -> tuple[np.ndarray, np.ndarray]:
    """Mean fuel and risk of every rule on the tuning events, with the public evaluator."""
    fuel, risk = [], []
    blocks = [study.events_of(CONFIG, AT, "tune", b) for b in (0, 1)]
    if half:
        blocks = [dataclasses.replace(e, weight=study.halved(e.weight)) for e in blocks]
    some = range(0, len(RULES), 18)
    for goal, i in itertools.product(CONFIG.goals, some):
        runs = [
            [(e, evaluate(Rule(*RULES[i], 2.0, goal), e, k)) for e in blocks] for k in (0.5, 1.0)
        ]
        fuel.append(np.mean([e.mean(o.fuel) for r in runs for e, o in r]))
        risk.append([np.mean([e.mean(o.risk) for e, o in r]) for r in runs])
    return np.array(fuel), np.array(risk)


@pytest.mark.parametrize("name", ["h1", "stress"])
def test_the_rule_is_as_cheap_as_by_hand(tuned: dict[str, study.Side], name: str) -> None:
    fuel, risk = by_hand(name == "stress")
    found = mix(fuel, risk, 3e-4)
    assert found.met
    some = (1 - found.share) * fuel[found.first] + found.share * fuel[found.second]
    # The hand search has every 18th rule only, so it cannot be cheaper.
    assert tuned[f"{name} rule"].fuel <= some * (1 + 1e-6)
    # And the winner has the fuel and the risk that the evaluator gives.
    side = tuned[f"{name} rule"]
    total = 0.0
    for k in (0.5, 1.0):
        left = 0.0
        for b, (p, w) in itertools.product(
            (0, 1), zip(side.policies, (1 - side.share, side.share), strict=True)
        ):
            e = study.events_of(CONFIG, AT, "tune", b)
            e = dataclasses.replace(e, weight=study.halved(e.weight)) if name == "stress" else e
            out = evaluate(p, e, k)
            total += w * e.mean(out.fuel) / 4
            left += w * e.mean(out.risk) / 2
        assert left <= 3e-4 * (1 + 1e-5)
    assert side.fuel == pytest.approx(total, rel=1e-5)


def test_each_search_gets_its_own_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = []
    real = study.search_mdps

    def spy(part, which, tables, *rest):  # type: ignore[no-untyped-def]
        seen.append((len(which), part.weight.mean(), tables[0].weight.mean(), rest[-1]))
        return real(part, which, tables, *rest)

    monkeypatch.setattr(study, "search_mdps", spy)
    monkeypatch.setattr(study, "halved", lambda w: 0.5 * w)  # so that every event shows it
    for role, b in itertools.product(("tune", "train"), (0, 1)):
        study.store_dilution(CONFIG, AT, role, b, tmp_path)
    study.search_setting(CONFIG, AT, SEARCHES, 2, tmp_path, 0, 0)
    h1, _, stress, _, k1, _, reached, _ = seen
    assert [x[0] for x in (h1, stress, k1, reached)] == [6_000, 6_000, 3_000, 3_000]
    assert [x[3] for x in (h1, stress, k1, reached)] == [False, False, False, True]
    assert stress[1] == pytest.approx(h1[1] / 2, rel=1e-6)
    assert stress[2] == pytest.approx(h1[2] / 2, rel=1e-6)

    # The best of all MDPs can come from either version. Make each one the cheap one in turn.
    one = dataclasses.replace(CONFIG, goals=CONFIG.goals[:1])
    saved = dict(np.load(tmp_path / "set-0-0.npz"))
    for cheap, dear in (("time", "dilution"), ("dilution", "time")):
        changed = {k: v.copy() for k, v in saved.items()}
        changed[f"h1/{dear}/scores"][:, 0] += 1.0
        np.savez(tmp_path / "set-0-0.npz", **changed)
        out = study.choose(one, SEARCHES[0], tmp_path)
        best, alone = out["h1 mdp"], out[f"h1 {cheap}"]
        assert best.share in (0.0, 1.0)  # one policy alone meets the cap here
        used, right = best.policies[int(best.share)], alone.policies[int(alone.share)]
        assert study._key(used) == study._key(right)
        assert best.fuel == pytest.approx(alone.fuel)


def test_halved_weights() -> None:
    assert study.halved(np.array([1.6, 1.99, 2.0, 8.0])).tolist() == [1.6, 1.99, 1.0, 4.0]


def test_policies_survive_the_file(tuned: dict[str, study.Side], tmp_path: Path) -> None:
    study.save_sides(tmp_path / "p.npz", tuned)
    back = study.load_sides(tmp_path / "p.npz")
    assert set(back) == set(tuned)
    events = study.events_of(CONFIG, AT, "score", 0)
    for name, side in tuned.items():
        assert back[name][1:] == side[1:]
        for p, q in zip(side.policies, back[name].policies, strict=True):
            assert study._key(p) == study._key(q)
            if name in ("h1 mdp", "h1 rule"):
                np.testing.assert_array_equal(
                    evaluate(p, events, 0.5).fuel, evaluate(q, events, 0.5).fuel
                )


def test_processes_and_restarts_change_nothing(
    tuned: dict[str, study.Side], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(CONFIG, "main", tmp_path)
    work = store.work("x")
    job = {AT: (work, SEARCHES)}
    # A run that stopped after the first setting:
    with Runner(1) as runner:
        for role, b in itertools.product(("tune", "train"), (0, 1)):
            study.store_dilution(store.config, AT, role, b, work)
        study.search_setting(store.config, AT, SEARCHES, 2, work, 0, 0)
    before = (work / "set-0-0.npz").stat().st_mtime_ns
    # Memory for one task at a time, so the task gets three threads.
    with Runner(3, 6e9) as runner:
        monkeypatch.setattr(runner, "at_once", lambda _: 1)
        again = study.tune(store, runner, job, 2)[AT]
    assert (work / "set-0-0.npz").stat().st_mtime_ns == before
    for name, side in tuned.items():
        assert again[name][1:] == side[1:]
        assert [study._key(p) for p in again[name].policies] == [
            study._key(p) for p in side.policies
        ]


def _fails(x: int) -> int:
    if x == 2:
        raise RuntimeError("task 2")
    return x * x


def test_a_task_that_does_not_fit_is_refused() -> None:
    for workers in (1, 2):
        with Runner(workers, 1e9) as runner, pytest.raises(ValueError, match=r"needs 2\.0 GB"):
            runner.run(_fails, [(1,)], need=2e9)


def test_runner() -> None:
    with Runner(2) as runner:
        assert runner.run(_fails, [(x,) for x in (3, 4, 5, 6)]) == [9, 16, 25, 36]
        assert runner.run(_fails, []) == []
        assert runner.run(_fails, [(1,), (3,)], need=6e9) == [1, 9]  # one at a time
        with pytest.raises(RuntimeError, match="task 2"):
            runner.run(_fails, [(1,), (2,), (3,)])
