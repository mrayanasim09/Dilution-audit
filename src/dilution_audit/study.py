"""The registered experiment, step by step: seeds, tuning, scoring and result files.

Every step stores what it computed, and never computes a finished part twice. No step prints a
result; ``report`` does that when everything exists. Needs the extra ``[study]``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import shutil
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeVar

import numpy as np

from dilution_audit import mdp, miscal, pc, policy, scenario, search, toy
from dilution_audit.mdp import MDP, Grid
from dilution_audit.pc import FloatArray, dilution_coordinate_many, pc_circle_many
from dilution_audit.policy import BoolArray, Outcome, Rule, evaluate
from dilution_audit.scenario import Events, simulate
from dilution_audit.search import RULES, Table, draw_k, join, mix, rule_scores, search_mdps, splits
from dilution_audit.stats import Moved, equal_risk

T = TypeVar("T")
K = tuple[float, float]
Axis = Literal["pc", "cost", "dilution", "train", "parts"]
AXES: tuple[Axis, ...] = ("pc", "cost", "dilution", "train", "parts")

R0 = Rule(24.0, 1e-4)  #: the reference rule of the plan
VERSIONS = ("time", "dilution")  #: the two versions of the MDP
H1_PARTS = 3  #: the risk weight of H1 is split over the k in thirds


# ---------------------------------------------------------------- config


class Refined(NamedTuple):
    """Doublings of the three grid axes, blocks of training events, parts of the risk weight."""

    pc: int = 0
    cost: int = 0
    dilution: int = 0
    train: int = 4
    parts: int = 1

    def grid(self) -> Grid:
        out = Grid()
        axes: tuple[Literal["pc", "cost", "dilution"], ...] = ("pc", "cost", "dilution")
        for axis in axes:
            for _ in range(getattr(self, axis)):
                out = out.doubled(axis)
        return out

    def doubled(self, axis: Axis) -> Refined:
        if axis in ("train", "parts"):
            return self._replace(**{axis: 2 * getattr(self, axis)})
        return self._replace(**{axis: 1 + getattr(self, axis)})


@dataclass(frozen=True)
class Config:
    name: str
    generators: tuple[str, ...]  #: the descriptive cells use only the first one
    pairs: int
    block: int  #: events per block; everything comes in whole blocks
    first_seed: int
    h1_ks: tuple[float, ...]
    split_ks: tuple[float, ...]
    wide_ks: tuple[K, ...]  #: cells with their own, wider set of events
    inflations: tuple[float, ...]
    goals: tuple[float, ...]
    radius: float  #: the fixed hard-body radius of the extra run, km
    target: float  #: largest half-width of log Q and largest relative standard error of risk
    rounds: int
    start_blocks: int
    cap_blocks: int
    check_blocks: int
    pilot_blocks: int
    # Decided by the steps and then written into the config:
    caps: dict[str, float] | None = None
    stress_caps: dict[str, float] | None = None
    radius_caps: dict[str, float] | None = None
    grid_k1: Refined | None = None
    grid_h1: Refined | None = None
    blocks: int | None = None  #: N, in blocks
    blocks_note: str | None = None  #: why N is not what the pilot gives, and where that is logged


_TUNING = ("inflations", "goals")
_CHECK = (*_TUNING, "rounds", "start_blocks", "check_blocks", "caps")
#: What each step may use besides the first five fields. Its files stay valid while these stay.
FIELDS = {
    "cap": ("cap_blocks", "radius"),
    "grid": _CHECK,
    "converge": (*_CHECK, "h1_ks"),
    "pilot": (*_TUNING, "h1_ks", "pilot_blocks", "target", "caps", "grid_h1"),
    "main": (*_TUNING, "h1_ks", "split_ks", "wide_ks", "caps", "stress_caps", "grid_k1", "grid_h1",
             "blocks"),
    "radius": (*_TUNING, "split_ks", "radius", "radius_caps", "grid_k1", "blocks"),
    "explore": (*_TUNING, "h1_ks", "caps", "grid_h1", "blocks"),
}  # fmt: skip


def load(path: Path) -> Config:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    known = {f.name: f for f in dataclasses.fields(Config)}
    if wrong := sorted(set(data) - set(known)):
        raise ValueError(f"{path}: unknown setting {wrong[0]!r}")
    needed = [n for n, f in known.items() if f.default is dataclasses.MISSING]
    if missing := [n for n in needed if n not in data]:
        raise ValueError(f"{path}: setting {missing[0]!r} is missing")
    for name in ("grid_k1", "grid_h1"):
        if name in data:
            if set(data[name]) != set(Refined._fields):
                raise ValueError(f"{path}: {name} needs exactly {', '.join(Refined._fields)}")
            data[name] = Refined(**data[name])

    def frozen(x: Any) -> Any:
        return tuple(frozen(y) for y in x) if isinstance(x, list) else x

    config = Config(**{n: frozen(x) for n, x in data.items()})
    if min(config.pairs, config.block, config.rounds) < 1 or config.pairs > 10:
        raise ValueError(f"{path}: pairs must be 1 to 10, block and rounds at least 1")
    return config


def view(config: Config, step: str) -> Config:
    """The config with only the fields of this step, so that no other can be used unnoticed."""
    names = [f.name for f in dataclasses.fields(Config)]
    hidden = {n: None for n in names[5:] if n not in FIELDS[step]}
    for name in FIELDS[step]:
        if getattr(config, name) is None:
            raise ValueError(f"decide {name!r} first and write it into the config")
    return dataclasses.replace(config, **hidden)  # type: ignore[arg-type]


# ---------------------------------------------------------------- seeds and events

STAGES = ("cap", "grid", "pilot", "main", "radius", "radius cap")
#: First number and size of the block of seeds of each role.
ROLES = {
    "train": (0, 4_000),
    "tune": (4_000, 2_000),
    "score": (6_000, 2_000),
    "wide": (8_000, 2_000),
}


class At(NamedTuple):
    stage: str
    generator: str
    pair: int


def seed_of(config: Config, at: At, role: str, block: int) -> int:
    first, size = ROLES[role]
    if not (0 <= block < size and 0 <= at.pair < 10):
        raise ValueError(f"there is no seed for block {block} of {role!r} in pair {at.pair}")
    generator = config.generators.index(at.generator)
    return (
        config.first_seed
        + 1_000_000 * STAGES.index(at.stage)
        + 100_000 * generator
        + 10_000 * at.pair
        + first
        + block
    )


def events_of(config: Config, at: At, role: str, block: int) -> Events:
    radius = (0.005, 0.010)
    if at.stage.startswith("radius"):
        radius = (config.radius / 2.0, config.radius / 2.0)
    reach = 8.0 if role == "wide" else 4.0
    seed = seed_of(config, at, role, block)
    if at.generator in toy.SHRINK:
        return toy.toy_events(at.generator, config.block, seed, reach, radius)
    return simulate(at.generator, config.block, seed, reach, radius)  # type: ignore[arg-type]


def halved(weight: FloatArray) -> FloatArray:
    """Weights of the stress run. Passes below the floor have a weight of 2 or more, others less."""
    return np.where(weight >= 2.0, 0.5 * weight, weight)


# ---------------------------------------------------------------- files


def source_hash() -> str:
    """Changes with every module that produces numbers."""
    digest = hashlib.sha256()
    files = [m.__file__ for m in (pc, miscal, scenario, policy, mdp, search, toy)] + [__file__]
    for file in files:
        digest.update(Path(str(file)).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


class Row(NamedTuple):
    """One number. ``k`` is what the decision sees and ``size`` what the burn size sees."""

    quantity: str
    policy: str
    value: float
    k: K = (1.0, 1.0)
    size: K = (1.0, 1.0)
    burns: int = 1
    group: str = "all"


class Stale(ValueError):
    """A stored file was made with other settings or other code."""


class Store:
    """Files of one step."""

    def __init__(self, config: Config, step: str, root: Path, again: bool = False) -> None:
        self.config, self.step, self.again = view(config, step), step, again
        # The pilot could show the answer to H1, so its files get a folder that says so.
        self.folder = root / config.name / ("blind" if step == "pilot" else step)
        used = {f.name: getattr(self.config, f.name) for f in dataclasses.fields(Config)}
        text = json.dumps(used, sort_keys=True)
        self.stamp = {
            "settings": hashlib.sha256(text.encode()).hexdigest()[:16],
            "source": source_hash(),
            # The same seed gives the same events only with the same numpy.
            **{m: version(m) for m in ("numpy", "scipy")},
        }

    def path(self, name: str) -> Path:
        return self.folder / f"{name}.parquet"

    def work(self, name: str) -> Path:
        return self.folder / "work" / "-".join([name, *self.stamp.values()])

    def finished(self, name: str) -> bool:
        if not self.path(name).exists():
            return False
        try:
            self.read(name)
        except Stale:
            if self.again:
                return False
            raise
        return True

    def save(self, name: str, rows: Iterable[Row]) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        columns: dict[str, list[Any]] = {
            "quantity": [], "policy": [], "group": [], "k_long": [], "k_short": [],
            "size_long": [], "size_short": [], "burns": [], "value": [],
        }  # fmt: skip
        for r in rows:
            cells = (r.quantity, r.policy, r.group, *r.k, *r.size, r.burns, float(r.value))
            for column, x in zip(columns.values(), cells, strict=True):
                column.append(x)
        table = pa.table(columns).replace_schema_metadata(
            {**self.stamp, "pyarrow": version("pyarrow"), "commit": _git("rev-parse", "HEAD")}
        )
        if (path := self.path(name)).exists():  # old values are published next to new ones
            n = next(n for n in itertools.count(1) if not self.path(f"{name}.old-{n}").exists())
            path.rename(self.path(f"{name}.old-{n}"))
        _replace(self.path(name), lambda new: pq.write_table(table, new))

    def read(self, name: str) -> Results:
        import pyarrow.parquet as pq

        path = self.path(name)
        table = pq.read_table(path)
        found = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}
        if any(found.get(k) != v for k, v in self.stamp.items()):
            raise Stale(
                f"{path} was made with other settings, other code or other library versions. "
                "Move it away, or compute it again with --again."
            )
        d = table.to_pydict()
        rows = zip(*(d[c] for c in table.column_names), strict=True)
        return Results(
            Row(quantity, who, value, (a, b), (e, f), burns, group)
            for quantity, who, group, a, b, e, f, burns, value in rows
        )


def _replace(path: Path, write: Callable[[Path], object]) -> None:
    """Write under another name first, so that a half-written file never counts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f"{path.stem}.{os.getpid()}.new{path.suffix}")
    write(new)
    new.replace(path)


def _git(*args: str) -> str:
    import subprocess

    done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return done.stdout.strip()


class Results:
    """The rows of one file, looked up by everything but the value."""

    def __init__(self, rows: Iterable[Row]) -> None:
        self.rows = {r._replace(value=0.0): r.value for r in rows}

    def get(
        self,
        quantity: str,
        policy: str,
        k: K = (1.0, 1.0),
        size: K | None = None,
        burns: int = 1,
        group: str = "all",
    ) -> float:
        """``size=None``: the burn size sees the same covariance as the decision."""
        return self.rows[Row(quantity, policy, 0.0, k, k if size is None else size, burns, group)]

    def mixed(self, quantity: str, side: str, *args: Any, **more: Any) -> float:
        """Of the side as tuned: a mixture of its two policies."""
        first, second = (self.get(quantity, f"{side} {i}", *args, **more) for i in (0, 1))
        share = self.get("share", side.removeprefix("wide "))
        return (1.0 - share) * first + share * second

    def at_equal_risk(self, side: str, ks: Sequence[float], cap: float) -> Moved:
        """Fuel, averaged over ``ks``, after the move to a largest risk equal to the cap."""

        def of(quantity: str) -> FloatArray:
            return np.array(
                [[self.get(quantity, f"{side} {i}", (k, k)) for k in ks] for i in (0, 1)]
            )

        return equal_risk(of("fuel").mean(axis=1), of("risk"), self.get("share", side), cap)


# ---------------------------------------------------------------- tuning


class Search(NamedTuple):
    """One search for the cheapest policy under a cap that must hold at every k in ``ks``."""

    name: str
    ks: tuple[float, ...]
    cap: float
    refined: Refined
    halved: bool = False
    only_reached: bool = False
    rules: bool = True


class Side(NamedTuple):
    """The chosen mixture of two policies of one family."""

    policies: tuple[Rule | MDP, Rule | MDP]
    share: float
    met: bool
    fuel: float  #: on the tuning events, averaged over all k
    fallback: float  #: share of burns decided by a fallback, at the worst k


def store_dilution(config: Config, at: At, role: str, block: int, work: Path) -> None:
    path = work / f"{role}-{block}.npy"
    if not path.exists():
        s = search.dilution(events_of(config, at, role, block)).astype(np.float32)
        _replace(path, lambda new: np.save(new, s))


def search_setting(
    config: Config,
    at: At,
    searches: Sequence[Search],
    tune_blocks: int,
    work: Path,
    i: int,
    j: int,
    threads: int = 1,
) -> None:
    """Score all rules and train all MDPs at inflation number i and burn goal number j."""
    path, inflation, goal = work / f"set-{i}-{j}.npz", config.inflations[i], config.goals[j]
    if path.exists():
        return

    def table(role: str, block: int, k: float | FloatArray) -> Table:
        s = np.load(work / f"{role}-{block}.npy")
        [t] = search.tables(events_of(config, at, role, block), k, inflation, [goal], s)
        return t

    def joined(role: str, ks: Sequence[float | FloatArray]) -> Table:
        # Tables take most of the time. numpy frees the threads, and the order stays the same.
        with ThreadPoolExecutor(threads) as pool:
            blocks = range(len(ks))
            return join(pool.map(table, [role] * len(ks), blocks, ks), len(ks))

    def drawn(ks: tuple[float, ...], block: int) -> mdp.IntArray:
        return draw_k(len(ks), config.block, seed_of(config, at, "train", block))

    tune = {
        k: joined("tune", [k] * tune_blocks)
        for k in sorted({k for one in searches for k in one.ks})
    }
    out: dict[str, Any] = {}
    # One training table at a time: each set of k has its own.
    for ks in dict.fromkeys(one.ks for one in searches):
        group = [one for one in searches if one.ks == ks]
        blocks = max(one.refined.train for one in group)
        which = np.concatenate([drawn(ks, b) for b in range(blocks)])
        train = joined("train", [np.array(ks)[drawn(ks, b)] for b in range(blocks)])
        for one in group:
            n = one.refined.train * config.block

            def weighed(t: Table, half: bool = one.halved) -> Table:
                return t._replace(weight=halved(t.weight)) if half else t

            tables = [weighed(tune[k]) for k in ks]
            if one.rules:
                out[f"{one.name}/rules"] = np.stack([rule_scores(t) for t in tables], axis=1)
            for name, with_s in zip(VERSIONS, (False, True), strict=True):
                part = weighed(Table(*(x[..., :n] for x in train)))
                found = search_mdps(
                    part, which[:n], tables, splits(one.refined.parts, len(ks)), one.cap,
                    one.refined.grid(), inflation, goal, with_s, scenario.HOURS, one.only_reached,
                )  # fmt: skip
                key = f"{one.name}/{name}"
                out[f"{key}/scores"] = np.array(
                    [[c.fuel, c.risk, c.burns, c.fallback] for c in found]
                )
                out[f"{key}/burn"] = np.array([np.packbits(c.policy.table) for c in found])
                out[f"{key}/level"] = found[0].policy.level.astype(np.int8)
                out[f"{key}/edges"] = found[0].policy.cost_edges
        del train
    _replace(path, lambda new: np.savez(new, **out))


def choose(config: Config, one: Search, work: Path) -> dict[str, Side]:
    """The cheapest mixtures of rules, of all MDPs, and of the MDPs of each version alone."""
    settings = list(itertools.product(range(len(config.inflations)), range(len(config.goals))))
    files = [np.load(work / f"set-{i}-{j}.npz") for i, j in settings]

    def rule(n: int) -> Rule:
        (i, j), (cutoff, threshold) = settings[n // len(RULES)], RULES[n % len(RULES)]
        return Rule(cutoff, threshold, config.inflations[i], config.goals[j])

    def trained(name: str, n: int) -> MDP:
        per = len(files[0][f"{one.name}/{name}/scores"])
        (i, j), file, key = settings[n // per], files[n // per], f"{one.name}/{name}"
        level = file[f"{key}/level"].astype(np.intp)
        table = np.unpackbits(file[f"{key}/burn"][n % per], count=level.size).astype(bool)
        return MDP(
            table.reshape(level.shape), level, one.refined.grid(), file[f"{key}/edges"],
            config.inflations[i], config.goals[j], name == "dilution", scenario.HOURS.copy(),
        )  # fmt: skip

    def best(scores: FloatArray, policy_of: Callable[[int], Rule | MDP]) -> Side:
        """``scores``: (candidates, fuel / risk / burns / burns by a fallback, k)."""
        fuel = scores[:, 0].mean(axis=1)
        found = mix(fuel, scores[:, 1], one.cap)
        a, b, w = found.first, found.second, found.share
        burns, thin = (1.0 - w) * scores[a, 2:] + w * scores[b, 2:]
        return Side(
            (policy_of(a), policy_of(b)), w, found.met,
            float((1.0 - w) * fuel[a] + w * fuel[b]),
            float(np.max(thin / np.maximum(burns, 1e-300))),
        )  # fmt: skip

    out = {}
    if one.rules:
        rules = np.concatenate([f[f"{one.name}/rules"] for f in files]).transpose(0, 2, 1)
        out[f"{one.name} rule"] = best(np.pad(rules, ((0, 0), (0, 2), (0, 0))), rule)
    parts = {v: np.concatenate([f[f"{one.name}/{v}/scores"] for f in files]) for v in VERSIONS}
    for v in VERSIONS:
        out[f"{one.name} {v}"] = best(parts[v], lambda n, v=v: trained(v, n))  # type: ignore[misc]
    first = len(parts["time"])
    out[f"{one.name} mdp"] = best(
        np.concatenate([parts["time"], parts["dilution"]]),
        lambda n: trained("time", n) if n < first else trained("dilution", n - first),
    )
    for file in files:
        file.close()
    return out


def save_sides(path: Path, sides: dict[str, Side]) -> None:
    about: dict[str, Any] = {}
    arrays: dict[str, Any] = {}
    for name, side in sides.items():
        about[name] = {"share": side.share, "met": side.met, "fuel": side.fuel,
                       "fallback": side.fallback, "policies": []}  # fmt: skip
        for i, p in enumerate(side.policies):
            plain = {f.name: getattr(p, f.name) for f in dataclasses.fields(p)}
            for field in [n for n, x in plain.items() if isinstance(x, np.ndarray)]:
                arrays[f"{name}/{i}/{field}"] = plain.pop(field)
            if isinstance(p, MDP):
                plain["grid"] = dataclasses.asdict(p.grid)
            about[name]["policies"].append(plain)
    _replace(path, lambda new: np.savez_compressed(new, about=json.dumps(about), **arrays))


def load_sides(path: Path) -> dict[str, Side]:
    with np.load(path) as file:
        about = json.loads(str(file["about"]))
        out = {}
        for name, side in about.items():
            policies: list[Rule | MDP] = []
            for i, plain in enumerate(side.pop("policies")):
                if "grid" not in plain:
                    policies.append(Rule(**plain))
                    continue
                grid = plain.pop("grid")
                grid["dilution_edges"] = tuple(grid["dilution_edges"])
                start = f"{name}/{i}/"
                arrays = {f[len(start) :]: file[f] for f in file.files if f.startswith(start)}
                policies.append(MDP(grid=Grid(**grid), **plain, **arrays))
            out[name] = Side((policies[0], policies[1]), **side)
    return out


# ---------------------------------------------------------------- scoring


class Cell(NamedTuple):
    """One policy run at one covariance error."""

    side: str
    k: K = (1.0, 1.0)
    size: K = (1.0, 1.0)
    burns: int = 1
    full: bool = False  #: also by regime, and with its most expensive events


def same(k: float) -> K:
    return (k, k)


def h1_cells(names: Iterable[str], ks: Iterable[float]) -> list[Cell]:
    return [Cell(n, same(k), same(k), full=True) for n in names for k in ks]


def split_cells(names: Iterable[str], ks: Iterable[K], burns: int = 1) -> list[Cell]:
    """The four risks of the split. R(t, t) is the cell without an error."""
    true, out = same(1.0), []
    for name in names:
        out.append(Cell(name, true, true, burns, burns == 1))
        for k in ks:
            out += [Cell(name, k, k, burns, burns == 1)]
            out += [Cell(name, k, true, burns), Cell(name, true, k, burns)]
    return out


def score_block(
    config: Config, at: At, role: str, block: int, cells: Sequence[Cell], sides_path: Path,
    dear_weight: float,
) -> tuple[list[Row], dict[Row, FloatArray]]:  # fmt: skip
    """All cells on one block of events: contributions per drawn event, and the dearest burns.

    ``dear_weight``: weight of the most expensive events whose fuel is needed over all blocks.
    """
    sides = load_sides(sides_path)
    sides["R0"] = Side((R0, R0), 0.0, True, 0.0, 0.0)
    events = events_of(config, at, role, block)

    def diluted(k: K) -> BoolArray:
        cov = miscal.scale(events.true_cov[:, 0], k)
        out: BoolArray = dilution_coordinate_many(events.estimate[:, 0], cov, events.hbr) > 0.0
        return out

    regimes = {k: diluted(k) for k in dict.fromkeys([same(1.0), *(c.k for c in cells if c.full)])}
    outcomes: dict[Any, Outcome] = {}
    rows, dear = [], {}
    for cell in dict.fromkeys(cells):
        weigh = halved if cell.side.startswith("stress") else np.asarray
        weighed = dataclasses.replace(events, weight=weigh(events.weight))
        side = sides[cell.side]
        for i, (p, chance) in enumerate(
            zip(side.policies, (1.0 - side.share, side.share), strict=True)
        ):
            key = (_key(p), cell.k, cell.size, cell.burns)
            if key not in outcomes:
                outcomes[key] = evaluate(p, events, cell.k, cell.size, cell.burns)
            fuel, risk = outcomes[key]
            where = Row("fuel", f"{cell.side} {i}", 0.0, cell.k, cell.size, cell.burns)
            groups: dict[str, Any] = {"all": np.ones(config.block)}
            if cell.full:
                for name, d in (("reported", regimes[cell.k]), ("true", regimes[same(1.0)])):
                    groups[f"diluted, {name}"], groups[f"robust, {name}"] = 1.0 * d, 1.0 * ~d
                # A policy used with a small chance needs more events to fill the same weight.
                enough = dear_weight / chance if chance else 0.0
                dear[where] = dearest(fuel, weighed.weight, enough)
            for group, member in groups.items():
                spot = where._replace(group=group)
                rows += [
                    spot._replace(value=weighed.mean(fuel * member)),
                    spot._replace(quantity="risk", value=weighed.mean(risk * member)),
                    spot._replace(quantity="weight", value=weighed.mean(member)),
                ]
    return rows, dear


def store_score(path: Path, *call: Any) -> None:
    """``score_block`` into a file, so that a crash costs one block and not a whole pair."""
    if not path.exists():
        rows, dear = score_block(*call)
        arrays: dict[str, Any] = {f"dear {n}": x for n, x in enumerate(dear.values())}
        text = json.dumps([rows, list(dear)])
        _replace(path, lambda new: np.savez(new, rows=text, **arrays))


def load_score(path: Path) -> tuple[list[Row], dict[Row, FloatArray]]:
    def row(x: list[Any]) -> Row:
        quantity, policy, value, k, size, burns, group = x
        return Row(quantity, policy, value, (k[0], k[1]), (size[0], size[1]), burns, group)

    with np.load(path) as file:
        rows, spots = json.loads(str(file["rows"]))
        return [row(x) for x in rows], {row(x): file[f"dear {n}"] for n, x in enumerate(spots)}


def _key(p: Rule | MDP) -> Any:
    if isinstance(p, Rule):
        return p
    arrays = (p.table, p.cost_edges)
    return (*(a.tobytes() for a in arrays), p.grid, p.inflation, p.goal, p.dilution)


def dearest(fuel: FloatArray, weight: FloatArray, enough: float) -> FloatArray:
    """(2, n): fuel and weight of the most expensive burns, until their weight is ``enough``."""
    burned = np.flatnonzero(fuel > 0.0)
    order = burned[np.argsort(-fuel[burned], kind="stable")]
    order = order[: 1 + int(np.searchsorted(np.cumsum(weight[order]), enough))]
    return np.stack([fuel[order], weight[order]])


def dear_fuel(parts: Sequence[tuple[float, FloatArray]], enough: float) -> float:
    """Summed fuel of the most expensive events of a mixture whose weights add up to ``enough``.

    ``parts`` holds the chance of a policy and its output of ``dearest``. The last event counts
    only as far as its weight is still needed.
    """
    fuel = np.concatenate([x[0] for _, x in parts])
    weight = np.concatenate([chance * x[1] for chance, x in parts])
    order = np.argsort(-fuel, kind="stable")
    before = np.cumsum(weight[order]) - weight[order]
    return float((fuel[order] * np.clip(enough - before, 0.0, weight[order])).sum())


def closed_form(
    config: Config, at: At, block: int, ks: Sequence[float]
) -> tuple[list[Row], dict[Row, FloatArray]]:
    """Risk left after the burns of R0: measured, and from P (G k^2 / P)^(k^2)."""
    events = events_of(config, at, "score", block)
    rows = []
    for k in ks:
        fuel, risk = evaluate(R0, events, k)
        seen = events.observed(k)
        first = np.full(config.block, -1)
        for i in np.flatnonzero(events.hours <= R0.cutoff)[::-1]:
            burn = pc_circle_many(seen.miss[:, i], seen.cov[:, i], seen.hbr) >= R0.threshold
            first[burn] = i
        j = np.flatnonzero(fuel)
        cov = events.true_cov[j, first[j]]
        peak = events.hbr[j] ** 2 / (2.0 * np.sqrt(np.linalg.det(cov)))
        formula = np.zeros(config.block)
        formula[j] = peak * (R0.goal * k**2 / peak) ** (k**2)
        burned = 1.0 * (fuel > 0.0)
        for name, x in (("formula", formula), ("measured", risk * burned), ("burned", burned)):
            rows.append(Row(name, "R0", events.mean(x), same(k), same(k)))
    return rows, {}


# ---------------------------------------------------------------- running tasks


class Runner:
    """Runs tasks in several processes, and never more at once than memory allows."""

    def __init__(self, workers: int, memory: float = 11e9) -> None:
        self.workers, self.memory = workers, memory
        # Started lazily by the pool; "spawn" is the only method that works everywhere.
        self.pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> Runner:
        if self.workers > 1:
            import multiprocessing

            self.pool = ProcessPoolExecutor(self.workers, multiprocessing.get_context("spawn"))
        return self

    def __exit__(self, *_: object) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)

    def at_once(self, need: float) -> int:
        """How many tasks of ``need`` bytes run at the same time. Refuses one that never fits."""
        if need > self.memory:
            raise ValueError(
                f"one task needs {need / 1e9:.1f} GB of memory, and --memory allows "
                f"{self.memory / 1e9:.1f} GB"
            )
        return max(1, min(self.workers, int(self.memory / need)))

    def run(
        self, task: Callable[..., T], calls: Iterable[tuple[Any, ...]], need: float = 1.2e9
    ) -> list[T]:
        """Results in the order of ``calls``. ``need``: bytes of memory of one task."""
        limit = self.at_once(need)
        if self.pool is None:
            return [task(*call) for call in calls]
        todo, out = list(calls), {}
        running: dict[Future[T], int] = {}
        for n, call in enumerate(todo):
            running[self.pool.submit(task, *call)] = n
            while len(running) >= limit or (n == len(todo) - 1 and running):
                for done in wait(running, return_when=FIRST_COMPLETED).done:
                    out[running.pop(done)] = done.result()
        return [out[n] for n in range(len(todo))]


def tuning_need(config: Config, train: int, tables: int) -> float:
    """Bytes for one task of ``search_setting``. Measured on made-up tables, rounded up."""
    return 4e8 + 330.0 * config.block * (train + tables)


def tune(
    store: Store,
    runner: Runner,
    jobs: Mapping[At, tuple[Path, Sequence[Search]]],
    tune_blocks: int,
) -> dict[At, dict[str, Side]]:
    """Run the searches of several places at once. Each place has its own work folder."""
    c = store.config
    blocks = {at: max(one.refined.train for one in s) for at, (_, s) in jobs.items()}
    ks = max(len({k for one in s for k in one.ks}) for _, s in jobs.values())
    need = tuning_need(c, max(blocks.values()), ks * tune_blocks)
    # Where memory allows only a few tasks at once, each one uses the idle cores.
    threads = max(1, runner.workers // runner.at_once(need))
    runner.run(
        store_dilution,
        [
            (c, at, role, b, work)
            for at, (work, _) in jobs.items()
            for role, count in (("tune", tune_blocks), ("train", blocks[at]))
            for b in range(count)
        ],
    )
    runner.run(
        search_setting,
        [
            (c, at, s, tune_blocks, work, i, j, threads)
            for at, (work, s) in jobs.items()
            for i in range(len(c.inflations))
            for j in range(len(c.goals))
        ],
        need,
    )
    out: dict[At, dict[str, Side]] = {}
    for at, (work, searches) in jobs.items():
        out[at] = {}
        for one in searches:
            out[at].update(choose(c, one, work))
    return out


def average(parts: Sequence[tuple[list[Row], dict[Row, FloatArray]]]) -> Iterator[Row]:
    """Means over blocks of equal size."""
    for rows in zip(*(rows for rows, _ in parts), strict=True):
        if len({r._replace(value=0.0) for r in rows}) != 1:
            raise AssertionError("the blocks do not hold the same cells")
        yield rows[0]._replace(value=float(np.mean([r.value for r in rows])))


class Plan(NamedTuple):
    """What a step does in every pair of one generator."""

    searches: Sequence[Search]
    cells: Sequence[Cell]
    wide: Sequence[Cell] = ()
    formula: Sequence[float] = ()


def run_pairs(
    store: Store,
    runner: Runner,
    stage: str,
    plans: dict[str, Plan],
    tune_blocks: int,
    score_blocks: int,
    say: Callable[[str], None],
) -> None:
    """Tune and score every pair. One file per generator and pair."""
    c = store.config
    for pair in range(c.pairs):
        places = [At(stage, g, pair) for g in plans if not store.finished(f"{g}-{pair}")]
        if not places:
            continue
        work = {at: store.work(f"{at.generator}-{pair}") for at in places}
        sides = {at: store.folder / f"{at.generator}-{pair}-policies.npz" for at in places}
        jobs = {at: (work[at], plans[at.generator].searches) for at in places}
        for at, found in tune(store, runner, jobs, tune_blocks).items():
            save_sides(sides[at], found)
        enough = 0.01 * c.block * score_blocks
        roles = [
            (at, role, cells)
            for at in places
            for role, cells in (
                ("score", plans[at.generator].cells),
                ("wide", plans[at.generator].wide),
            )
            if cells
        ]
        runner.run(
            store_score,
            [
                (work[at] / f"{role}-{b}.npz", c, at, role, b, cells, sides[at], enough)
                for at, role, cells in roles
                for b in range(score_blocks)
            ],
        )
        for at in places:
            rows = list(_tuning_rows(load_sides(sides[at])))
            for role in [r for where, r, _ in roles if where == at]:
                files = [work[at] / f"{role}-{b}.npz" for b in range(score_blocks)]
                group = "" if role == "score" else "wide "
                rows += [
                    r._replace(policy=group + r.policy) for r in _pooled_rows(files, rows, enough)
                ]
            if ks := plans[at.generator].formula:
                form = [(c, at, b, ks) for b in range(score_blocks)]
                rows += average(runner.run(closed_form, form))
            store.save(f"{at.generator}-{pair}", rows)
            shutil.rmtree(work[at])
            say(f"{store.step}: {at.generator}, pair {pair + 1} of {c.pairs} is finished")


def _tuning_rows(sides: dict[str, Side]) -> Iterator[Row]:
    yield Row("share", "R0", 0.0)
    for name, side in sides.items():
        yield Row("share", name, side.share)
        yield Row("met", name, float(side.met))
        yield Row("fallback", name, side.fallback)


def _pooled_rows(files: Sequence[Path], tuned: Sequence[Row], enough: float) -> Iterator[Row]:
    """Means over all blocks, and the fuel of the most expensive events of every mixture."""
    share = {r.policy: r.value for r in tuned if r.quantity == "share"}

    def chance(spot: Row) -> float:
        side, i = spot.policy.rsplit(" ", 1)
        return share[side] if i == "1" else 1.0 - share[side]

    parts: list[tuple[list[Row], dict[Row, FloatArray]]] = []
    pool: dict[Row, FloatArray] = {}
    for path in files:  # one block at a time, because a long run has many
        rows, dear = load_score(path)
        parts.append((rows, {}))
        for spot, x in dear.items():
            both = np.concatenate([pool[spot], x], axis=1) if spot in pool else x
            pool[spot] = dearest(both[0], both[1], enough / chance(spot) if chance(spot) else 0.0)
    yield from average(parts)
    for spot in pool:
        side, i = spot.policy.rsplit(" ", 1)
        if i == "0":
            spots = (spot, spot._replace(policy=f"{side} 1"))
            total = dear_fuel([(chance(x), pool[x]) for x in spots], enough)
            # ``enough`` is 1% of the number of events.
            yield spot._replace(quantity="dear fuel", policy=side, value=total / (100.0 * enough))


# ---------------------------------------------------------------- the steps of the plan

ALONE = tuple(VERSIONS)
SIDES = ("rule", "mdp")


def _named(search_name: str, sides: Iterable[str]) -> list[str]:
    return [f"{search_name} {side}" for side in sides]


def pilot_plans(c: Config) -> dict[str, Plan]:
    assert c.caps and c.grid_h1
    cells = h1_cells(["R0", *_named("h1", SIDES)], c.h1_ks)
    return {g: Plan([Search("h1", c.h1_ks, c.caps[g], c.grid_h1)], cells) for g in c.generators}


def _frozen(c: Config, extra: Iterable[str]) -> list[Cell]:
    """The three policies of the main measurement, with one burn and with two."""
    ks = [same(k) for k in c.split_ks]
    return [
        *split_cells(["R0", *_named("k1", SIDES)], ks),
        *split_cells(["R0", "k1 rule"], ks, burns=2),
        *(Cell(name) for name in extra),
    ]


def main_plans(c: Config) -> dict[str, Plan]:
    assert c.caps and c.stress_caps and c.grid_h1 and c.grid_k1 and c.blocks
    h1 = c.grid_h1._replace(train=max(c.grid_h1.train, c.blocks))
    k1 = c.grid_k1._replace(train=max(c.grid_k1.train, c.blocks))
    out = {}
    for g in c.generators:
        searches = [
            Search("h1", c.h1_ks, c.caps[g], h1),
            Search("stress", c.h1_ks, c.stress_caps[g], h1, halved=True),
            Search("k1", (1.0,), c.caps[g], k1),
            Search("reached", (1.0,), c.caps[g], k1, only_reached=True, rules=False),
        ]
        cells = [
            *h1_cells(["R0", *_named("h1", (*SIDES, *ALONE)), *_named("stress", SIDES)], c.h1_ks),
            *_frozen(c, [*_named("k1", ALONE), "reached mdp"]),
        ]
        first = g == c.generators[0]
        wide = split_cells(["R0", *_named("k1", SIDES)], c.wide_ks) if first else []
        out[g] = Plan(searches, cells, wide, c.split_ks)
    return out


def radius_plans(c: Config) -> dict[str, Plan]:
    assert c.radius_caps and c.grid_k1 and c.blocks
    g = c.generators[0]
    k1 = c.grid_k1._replace(train=max(c.grid_k1.train, c.blocks))
    return {g: Plan([Search("k1", (1.0,), c.radius_caps[g], k1)], _frozen(c, []))}


def explore_plans(c: Config) -> dict[str, Plan]:
    """H1 again, with the MDP trained only on events that get to each update."""
    assert c.caps and c.grid_h1 and c.blocks
    h1 = c.grid_h1._replace(train=max(c.grid_h1.train, c.blocks))
    cells = h1_cells(["reached h1 mdp"], c.h1_ks)
    return {
        g: Plan([Search("reached h1", c.h1_ks, c.caps[g], h1, False, True, False)], cells)
        for g in c.generators
    }


def cap_block(config: Config, at: At, block: int) -> tuple[list[Row], dict[Row, FloatArray]]:
    """Risk of the reference rule without an error in the covariance."""
    events = events_of(config, at, "train", block)
    risk = evaluate(R0, events).risk
    stress = dataclasses.replace(events, weight=halved(events.weight))
    return [Row("risk", "R0", events.mean(risk)), Row("risk", "stress R0", stress.mean(risk))], {}


def run_caps(store: Store, runner: Runner) -> None:
    c = store.config
    names = [("cap", g) for g in c.generators] + [("radius cap", c.generators[0])]
    places = [At(stage, g, pair) for stage, g in names for pair in range(c.pairs)]
    places = [at for at in places if not store.finished(_cap_name(at))]
    calls = [(c, at, b) for at in places for b in range(c.cap_blocks)]
    parts = runner.run(cap_block, calls)
    for n, at in enumerate(places):
        store.save(_cap_name(at), average(parts[n * c.cap_blocks : (n + 1) * c.cap_blocks]))


def _cap_name(at: At) -> str:
    return f"{at.stage.replace(' ', '-')}-{at.generator}-{at.pair}"


def cap_values(store: Store, stage: str, generator: str, policy: str = "R0") -> FloatArray:
    names = [_cap_name(At(stage, generator, pair)) for pair in range(store.config.pairs)]
    return np.array([store.read(n).get("risk", policy) for n in names])


def run_searches(
    store: Store, runner: Runner, name: str, stage: str, variants: dict[str, Refined],
    ks: tuple[float, ...],
) -> None:  # fmt: skip
    """Fuel at the cap and fallback share of the MDP on several grids, same events for all."""
    c = store.config
    assert c.caps
    if store.finished(name):
        return
    work = {At(stage, g, 0): store.work(f"{name}-{g}") for g in c.generators}
    jobs = {
        at: (w, [Search(v, ks, c.caps[at.generator], r, rules=False) for v, r in variants.items()])
        for at, w in work.items()
    }
    rows = []
    for at, sides in tune(store, runner, jobs, c.check_blocks).items():
        for side, found in sides.items():
            if not found.met and side.endswith(" mdp"):
                raise ValueError(f"{store.step}: no MDP meets the cap ({side}, {at.generator})")
            spot = Row("fuel", side, found.fuel, group=at.generator)
            rows += [spot, spot._replace(quantity="fallback", value=found.fallback)]
    store.save(name, rows)
    for w in work.values():
        shutil.rmtree(w)
