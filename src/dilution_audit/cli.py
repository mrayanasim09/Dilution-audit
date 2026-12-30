"""The command line of the study: ``dilution-audit <step> <config.toml>``."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np

from dilution_audit import report, toy
from dilution_audit.stats import THIN, events_needed
from dilution_audit.study import (
    AXES,
    H1_PARTS,
    SIDES,
    Config,
    Refined,
    Runner,
    Store,
    cap_values,
    explore_plans,
    load,
    main_plans,
    pilot_plans,
    radius_plans,
    run_caps,
    run_pairs,
    run_searches,
    same,
    tuning_need,
)

TAG = "prereg-v1.1"  #: from the main run on, the config must be the one in this tag
AFTER_TAG = ("main", "radius", "explore", "report", "reproduce")


class Stop(Exception):
    """The program cannot go on. The message never holds a result."""


@dataclasses.dataclass(frozen=True)
class Session:
    config: Config
    root: Path
    runner: Runner
    again: bool = False
    say: Callable[[str], None] = print

    def store(self, step: str) -> Store:
        return Store(self.config, step, self.root, self.again)


# ---------------------------------------------------------------- the steps


def cap(s: Session) -> dict[str, Any]:
    """Risk of the reference rule: the cap of every run. Rounded, so every computer agrees."""
    store = s.store("cap")
    run_caps(store, s.runner)
    out: dict[str, Any] = {}
    generators = s.config.generators
    for name, stage, policy, where in (
        ("caps", "cap", "R0", generators),
        ("stress_caps", "cap", "stress R0", generators),
        ("radius_caps", "radius cap", "R0", generators[:1]),
    ):
        out[name] = {}
        for g in where:
            x = cap_values(store, stage, g, policy)
            error = x.std(ddof=1) / len(x) ** 0.5 / x.mean()
            out[name][g] = float(f"{x.mean():.4g}")
            s.say(f"{name}, {g}: {out[name][g]:.4g}, standard error {error:.2%}")
    return out


def check_grid(s: Session, step: str) -> Refined:
    """Refine the MDP until a doubling of anything saves less than 1% of its fuel."""
    store, config = s.store(step), s.config
    h1 = step == "converge"
    stage, ks = ("pilot", config.h1_ks) if h1 else ("grid", (1.0,))
    start = Refined(train=config.start_blocks, parts=H1_PARTS if h1 else 1)
    # First enough training events: at most two doublings while the fallback decides a lot.
    for n in range(3):
        refined = start._replace(train=2**n * config.start_blocks)
        run_searches(store, s.runner, f"early-{n}", stage, {"early": refined}, ks)
        thin = report.worst_fallback(store.read(f"early-{n}"), "early", config.generators)
        s.say(f"{step}: {refined.train} training blocks, fallback decides {thin:.1%} of burns")
        if thin <= THIN:
            break
    for number in range(1, config.rounds + 1):
        axes = [a for a in AXES if h1 or a != "parts"]
        variants: dict[str, Refined] = {"base": refined}
        variants.update((a, refined.doubled(a)) for a in axes)
        run_searches(store, s.runner, f"round-{number}", stage, variants, ks)
        rows = [r for r in report.convergence(store, number) if r["round"] == number]
        for r in rows:
            note = "adopted" if r["adopted"] else "not resolved" if r["not resolved"] else ""
            s.say(
                f"{step}, round {number}, {r['generator']}, {r['doubled']} doubled: MDP fuel "
                f"{-r['fuel saved']:+.2%}, fallback {r['fallback share']:.1%} {note}".rstrip()
            )
        adopt = [a for a in axes if any(r["adopted"] for r in rows if r["doubled"] == a)]
        if not adopt:
            break
        for axis in adopt:
            refined = refined.doubled(axis)
    return refined


def pilot(s: Session) -> int:
    """How many blocks of events the main run needs. Shows precision, never a result."""
    store, c = s.store("pilot"), s.store("pilot").config
    assert c.caps
    run_pairs(store, s.runner, "pilot", pilot_plans(c), c.pilot_blocks, c.pilot_blocks, s.say)
    files = {g: report.pairs_of(store, g) for g in c.generators}
    h1 = report.Comparison("pilot", files, files, ("h1 rule", "h1 mdp"), c.h1_ks, c.caps)
    bad = sum(int(np.sum(~(h1.met("rule", g) & h1.met("mdp", g)))) + h1.without_q(g) for g in files)
    if bad:
        stop = f"pilot: in {bad} cases a side missed the cap in tuning or a pair has no Q. "
        if s.config.blocks and s.config.blocks_note:  # the decision that the message asks for
            s.say(f"{stop}Going on as decided: {s.config.blocks_note}")
            return s.config.blocks
        raise Stop(
            f"{stop}The main run would end as not tested. This needs a decision in the public "
            "log, and then blocks and blocks_note in the config."
        )
    widths = {}
    for g, pairs in files.items():
        q = h1.q(g)
        assert q is not None
        widths[f"{g}, half-width of log Q"] = float(np.log(q.high / q.low)) / 2.0
        for side in ("R0", *(f"h1 {x}" for x in SIDES)):
            for k in c.h1_ks:
                risk = np.array([p.mixed("risk", side, same(k)) for p in pairs])
                error = float(risk.std(ddof=1)) / len(risk) ** 0.5 / float(risk.mean())
                widths[f"{g}, {side}, k = {k}, relative standard error of risk"] = error
    for name, width in widths.items():
        s.say(f"pilot: {name}: {width:.2%}")
    blocks = events_needed(np.array(list(widths.values())), c.pilot_blocks, c.target)
    assert c.grid_h1
    train = max(blocks, *(x.train for x in (c.grid_h1, s.config.grid_k1) if x))
    need = tuning_need(c, train, len(c.h1_ks) * blocks) / 1e9
    s.say(f"pilot: with {blocks} blocks, a task of the main run needs {need:.1f} GB of memory")
    return blocks


def main_run(s: Session) -> None:
    store = s.store("main")
    c = store.config
    assert c.blocks
    run_pairs(store, s.runner, "main", main_plans(c), c.blocks, c.blocks, s.say)


def radius(s: Session) -> None:
    store = s.store("radius")
    c = store.config
    assert c.blocks
    run_pairs(store, s.runner, "radius", radius_plans(c), c.blocks, c.blocks, s.say)


def _needs_exploring(s: Session) -> bool:
    main = s.store("main")
    files = {g: report.pairs_of(main, g) for g in s.config.generators}
    return any(r["repeat H1"] for r in report.reached(s.config, files))


def explore(s: Session) -> None:
    """H1 with an MDP trained on reached events. Only if that training saves at least 1%."""
    if not _needs_exploring(s):
        s.say("explore: not needed")
        return
    store = s.store("explore")
    c = store.config
    assert c.blocks
    run_pairs(store, s.runner, "main", explore_plans(c), c.blocks, c.blocks, s.say)


def write_report(s: Session) -> report.Tables:
    from dilution_audit.figures import draw

    tables = report.summarise(s.config, s.root)
    folder = s.root / s.config.name
    (folder / "report.md").write_text(report.render(tables), encoding="utf-8")
    draw(tables, folder / "figures")
    s.say(f"report: written to {folder / 'report.md'} and {folder / 'figures'}")
    return tables


class NothingToRun(Runner):
    """For steps that only look at what earlier steps have finished."""

    def __init__(self) -> None:
        super().__init__(1)

    def at_once(self, need: float) -> int:
        return 1

    def run(self, task: Any, calls: Any, need: float = 0.0) -> list[Any]:
        if list(calls):
            raise Stop("no finished results: run the steps cap, grid, converge and pilot first")
        return []


def check_decided(s: Session) -> None:
    """Stop if a decision in the config is not what its step gives. Finished files are used."""

    def compare(name: str, found: Any) -> None:
        if getattr(s.config, name) != found:
            raise Stop(f"{name} in the config is not what this run gives: {toml(found)}")

    for name, value in cap(s).items():
        compare(name, value)
    compare("grid_k1", check_grid(s, "grid"))
    compare("grid_h1", check_grid(s, "converge"))
    needed = pilot(s)
    if not s.config.blocks_note:
        compare("blocks", needed)


def reproduce(s: Session) -> report.Tables:
    """Every step from the seeds, then the report. Stops if a decision differs from the config."""
    check_decided(s)
    main_run(s)
    radius(s)
    explore(s)
    return write_report(s)


# ---------------------------------------------------------------- command line


def toml(x: Any) -> str:
    if isinstance(x, Refined):
        x = x._asdict()
    if isinstance(x, dict):
        inside = ", ".join(f'"{k}" = {v!r}' if "-" in k else f"{k} = {v!r}" for k, v in x.items())
        return "{ " + inside + " }"
    return repr(x)


def guard(path: Path, config: Config, step: str) -> None:
    """The study runs only from committed code, and after the tag only with what was tagged.

    After a bug fix, ``TAG`` has to name a new tag, and the deviations log says why.
    """

    def git(*args: str, folder: Path = path.parent) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(["git", *args], cwd=folder, capture_output=True, check=False)

    # Result files name the commit of the current folder. No repository gives an empty text.
    here, home = (
        git("rev-parse", "--show-toplevel", folder=f).stdout.decode().strip()
        for f in (Path.cwd(), Path(__file__).parent)
    )
    # The results folder is also relative to it, so a subfolder would start from zero.
    if here != home or (home and not Path.cwd().samefile(home)):
        raise Stop(f"start this from {home or 'a folder that is in no git repository'}")
    if all(g in toy.SHRINK for g in config.generators):
        return

    changed = git("status", "--porcelain", "--untracked-files=no")
    if changed.returncode or changed.stdout.strip():
        raise Stop("commit or undo the changes in tracked files first")
    top = Path(git("rev-parse", "--show-toplevel").stdout.decode().strip()).resolve()
    if not Path(__file__).resolve().is_relative_to(top / "src"):  # .venv lies in the repo too
        raise Stop(f"the installed package is not the one in {top}")
    if step in AFTER_TAG:
        if git("diff", "--quiet", TAG, "--", ":/src").returncode:
            raise Stop(f"the code in src is not the code in the tag {TAG}")
        tagged = git("show", f"{TAG}:./{path.name}")
        now, then = (x.replace(b"\r\n", b"\n") for x in (path.read_bytes(), tagged.stdout))
        if tagged.returncode or now != then:
            raise Stop(f"{path.name} is not the file in the tag {TAG}")


def run(step: str, s: Session) -> None:
    """One step. A step that decides something prints the line for the config."""
    decided: dict[str, Any] = {}
    if step == "cap":
        decided = cap(s)
    elif step == "grid":
        decided = {"grid_k1": check_grid(s, step)}
    elif step == "converge":
        decided = {"grid_h1": check_grid(s, step)}
    elif step == "pilot":
        decided = {"blocks": pilot(s)}
    else:
        s.store("main")  # stops here if something is not decided yet
        if step != "reproduce":  # it runs the earlier steps itself
            earlier: Any = NothingToRun()
            check_decided(dataclasses.replace(s, runner=earlier, say=lambda _: None))
        {"main": main_run, "radius": radius, "explore": explore, "report": write_report,
         "reproduce": reproduce}[step](s)  # fmt: skip
    if decided:
        s.say("\nWrite this into the config:")
        for name, value in decided.items():
            s.say(f"{name} = {toml(value)}")


STEPS = ("cap", "grid", "converge", "pilot", "main", "radius", "explore", "report", "reproduce")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dilution-audit", description=__doc__)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("config", type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 3) - 2))
    parser.add_argument("--memory", type=float, default=11.0, help="GB that all tasks may use")
    parser.add_argument("--again", action="store_true", help="compute outdated files again")
    args = parser.parse_args(argv)
    start = time.monotonic()
    try:
        for name in ("pyarrow", "matplotlib"):  # before hours of work, not after them
            importlib.import_module(name)
        if not shutil.which("git"):
            raise Stop("install git first: every result file names the commit of the code")
        config = load(args.config)
        if config.pairs < 2:
            raise Stop("pairs must be at least 2, because one pair gives no error bars")
        guard(args.config.resolve(), config, args.step)
        with Runner(args.workers, 1e9 * args.memory) as runner:
            run(args.step, Session(config, args.results, runner, args.again))
    except ImportError as error:
        print(f"dilution-audit: {error}. Install the package with [study].", file=sys.stderr)
        return 1
    except BrokenProcessPool:
        print(
            "dilution-audit: a process was killed, probably because memory ran out. Finished "
            "parts are saved. Start the same step again with a smaller --memory.",
            file=sys.stderr,
        )
        return 1
    except (Stop, ValueError, OSError) as error:
        print(f"dilution-audit: {error}", file=sys.stderr)
        return 1
    print(f"{args.step}: done in {(time.monotonic() - start) / 60.0:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
