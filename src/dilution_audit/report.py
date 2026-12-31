"""Turn the result files of a finished study into tables. Computes no new events."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dilution_audit.pc import FloatArray
from dilution_audit.stats import (
    CELLS,
    THIN,
    Interval,
    claim,
    judge,
    ratio_interval,
    split,
    t_interval,
    upper_bound,
    valid,
    verdict,
)
from dilution_audit.study import AXES, SIDES, VERSIONS, Config, K, Results, Store, cap_values, same

Tables = dict[str, list[dict[str, Any]]]
CM = 1e5  #: km/s to cm/s
ENOUGH = 0.99  #: H1 is repeated if training on reached events lowers fuel to this ratio
EXPLORATORY = "H1, MDP trained on reached events (exploratory)"  #: name of that repeat


def pairs_of(store: Store, generator: str) -> list[Results]:
    return [store.read(f"{generator}-{pair}") for pair in range(store.config.pairs)]


def convergence(store: Store, rounds: int | None = None) -> list[dict[str, Any]]:
    """One row per round, doubling and generator, for the step "grid" or "converge"."""
    out = []
    for number in range(1, (rounds or store.config.rounds) + 1):
        if not store.path(f"round-{number}").exists():
            break
        found = store.read(f"round-{number}")
        generators = store.config.generators

        def fuel(variant: str, g: str, found: Results = found) -> float:
            return found.get("fuel", f"{variant} mdp", group=g)

        axes: list[str] = [
            a for a in AXES if ("fuel", f"{a} mdp") in {(r[0], r[1]) for r in found.rows}
        ]
        gains = {a: [1.0 - fuel(a, g) / fuel("base", g) for g in generators] for a in axes}
        thin = {a: worst_fallback(found, a, generators) for a in axes}
        judged = judge(gains, thin)
        before = worst_fallback(found, "base", generators)
        out += [
            {
                "check": store.step, "round": number, "doubled": a, "generator": g,
                "fuel saved": gains[a][i], "fallback share": thin[a],
                "fallback share before": before,
                "adopted": a in judged.adopt, "not resolved": a in judged.unresolved,
            }
            for a in axes
            for i, g in enumerate(generators)
        ]  # fmt: skip
        if not judged.adopt:
            break
    return out


def worst_fallback(found: Results, variant: str, generators: Sequence[str]) -> float:
    return max(
        found.get("fallback", f"{variant} {v}", group=g) for v in VERSIONS for g in generators
    )


class Comparison:
    """Rule against MDP in one run, for all generators."""

    def __init__(
        self, name: str, rule: dict[str, list[Results]], mdp: dict[str, list[Results]],
        sides: tuple[str, str], ks: Sequence[float], caps: dict[str, float],
    ) -> None:  # fmt: skip
        self.name, self.ks, self.caps = name, list(ks), caps
        self.sides = dict(zip(SIDES, sides, strict=True))
        self.files = {"rule": rule, "mdp": mdp}
        self.moved = {
            (s, g): [p.at_equal_risk(self.sides[s], ks, caps[g]) for p in pairs]
            for s, by in self.files.items()
            for g, pairs in by.items()
        }

    def risk(self, side: str, g: str) -> FloatArray:
        """(pairs, ks), before the move."""
        name = self.sides[side]
        return np.array(
            [[p.mixed("risk", name, same(k)) for k in self.ks] for p in self.files[side][g]]
        )

    def met(self, side: str, g: str) -> Any:
        return np.array([p.get("met", self.sides[side]) == 1.0 for p in self.files[side][g]])

    def without_q(self, g: str) -> int:
        """Pairs in which the fuel at equal risk is not positive on one side."""
        rule, mdp = (self.moved[s, g] for s in SIDES)
        return sum(min(a.fuel, b.fuel) <= 0.0 for a, b in zip(rule, mdp, strict=True))

    def q(self, g: str) -> Interval | None:
        if self.without_q(g):
            return None
        rule, mdp = (np.array([m.fuel for m in self.moved[s, g]]) for s in SIDES)
        return ratio_interval(rule, mdp)

    def q_unmoved(self, g: str) -> Interval | None:
        rule, mdp = (
            np.array([
                np.mean([p.mixed("fuel", self.sides[s], same(k)) for k in self.ks])
                for p in self.files[s][g]
            ])
            for s in SIDES
        )  # fmt: skip
        return ratio_interval(rule, mdp) if min(*rule, *mdp) > 0.0 else None

    def valid(self, side: str, g: str) -> bool:
        return valid(self.risk(side, g), self.met(side, g), self.caps[g])

    def verdict(self) -> str:
        found = [self.q(g) for g in self.caps]
        ok = all(self.valid(s, g) for s in SIDES for g in self.caps)
        intervals = [q for q in found if q is not None]
        return verdict(intervals, ok and len(intervals) == len(found))

    def rows(self) -> list[dict[str, Any]]:
        out = []
        for g in self.caps:
            q = self.q(g)
            row: dict[str, Any] = {"run": self.name, "generator": g}
            row |= (
                {"Q": q.mean, "low": q.low, "high": q.high}
                if q
                else dict.fromkeys(("Q", "low", "high"), None)
            )
            row["half-width of log Q"] = None if q is None else float(np.log(q.high / q.low)) / 2
            unmoved = self.q_unmoved(g)
            row["Q without the move"] = unmoved and unmoved.mean
            for s in SIDES:
                row[f"{s} valid"] = self.valid(s, g)
                row[f"{s}: cap not met in tuning"] = int(np.sum(~self.met(s, g)))
                row[f"{s}: no point at equal risk"] = sum(m.missed for m in self.moved[s, g])
            row["pairs without Q"] = self.without_q(g)
            # Only H1 has a verdict. The runs at k = 1 are descriptive.
            row["verdict"] = self.verdict() if len(self.ks) > 1 else None
            out.append(row)
        return out

    def shares(self) -> list[dict[str, Any]]:
        return [
            {"run": self.name, "generator": g, "pair": n + 1, "side": s,
             "share before": p.get("share", self.sides[s]), "share after": m.share}
            for (s, g), moves in self.moved.items()
            for n, (p, m) in enumerate(zip(self.files[s][g], moves, strict=True))
        ]  # fmt: skip


def comparisons(config: Config, root: Path) -> dict[str, Comparison]:
    main = Store(config, "main", root)
    files = {g: pairs_of(main, g) for g in config.generators}
    first = config.generators[0]
    fixed = {first: pairs_of(Store(config, "radius", root), first)}
    assert config.caps and config.stress_caps and config.radius_caps
    k1 = ("k1 rule", "k1 mdp")
    out = {
        name: Comparison(name, by, by, sides, ks, caps)
        for name, by, sides, ks, caps in (
            ("H1", files, ("h1 rule", "h1 mdp"), config.h1_ks, config.caps),
            ("H1, half weight below the floor", files, ("stress rule", "stress mdp"),
             config.h1_ks, config.stress_caps),
            ("k = 1", files, k1, (1.0,), config.caps),
            ("k = 1, fixed radius", fixed, k1, (1.0,), config.radius_caps),
        )
    }  # fmt: skip
    if any(r["repeat H1"] for r in reached(config, files)):
        store = Store(config, "explore", root)
        more = {g: pairs_of(store, g) for g in config.generators}
        out[EXPLORATORY] = Comparison(
            EXPLORATORY, files, more, ("h1 rule", "reached h1 mdp"), config.h1_ks, config.caps
        )
    return out


def fuel_ratio(pairs: list[Results], top: str, bottom: str, ks: Sequence[float],
               cap: float) -> dict[str, Any]:  # fmt: skip
    """Mean ratio of fuel at equal risk. None if one of the fuels is not positive in some pair."""
    moved = [[p.at_equal_risk(x, ks, cap) for p in pairs] for x in (top, bottom)]
    a, b = (np.array([m.fuel for m in side]) for side in moved)
    bad = int(np.sum(np.minimum(a, b) <= 0.0))
    # A single policy is never moved, so only its tuning tells that it is above the cap.
    off = sum(
        one.missed or two.missed or min(p.get("met", top), p.get("met", bottom)) != 1.0
        for p, one, two in zip(pairs, *moved, strict=True)
    )
    i = None if bad else t_interval(a / b)
    return {"fuel ratio": i and i.mean, "low": i and i.low, "high": i and i.high,
            "pairs without a ratio": bad, "pairs off the cap": off}  # fmt: skip


def reached(config: Config, files: dict[str, list[Results]]) -> list[dict[str, Any]]:
    """Fuel at the cap of the MDP trained on reached events, relative to the registered one."""
    assert config.caps
    out = []
    for g, pairs in files.items():
        row = fuel_ratio(pairs, "reached mdp", "k1 mdp", (1.0,), config.caps[g])
        # Without a ratio at the cap nobody knows whether the training matters, so H1 is repeated.
        ratio = row["fuel ratio"]
        repeat = ratio is None or ratio <= ENOUGH or row["pairs off the cap"] > 0
        out.append({"generator": g, **row, "repeat H1": repeat})
    return out


def cell_split(
    pairs: list[Results], side: str, k: K, quantity: str = "risk", burns: int = 1
) -> tuple[FloatArray, Any]:
    """(4, pairs): rr, rt, tr, tt, and their split."""
    true = same(1.0)
    four = np.array([
        [p.mixed(quantity, side, d, b, burns=burns) for p in pairs]
        for d, b in ((k, k), (k, true), (true, k), (true, true))
    ])  # fmt: skip
    return four, split(*four)


def _split_rows(run: str, g: str, pairs: list[Results], side: str, k: K, headline: bool,
                burns: int = 1) -> list[dict[str, Any]]:  # fmt: skip
    out = []
    level = 1.0 - 0.05 / CELLS if headline else 0.95
    for quantity in ("risk", "fuel"):
        four, s = cell_split(pairs, side, k, quantity, burns)
        row: dict[str, Any] = {
            "run": run, "generator": g, "policy": side, "k long": k[0], "k short": k[1],
            "burns": burns, "of": quantity, "interval": round(100 * level, 2),
            # Disclosed in the deviations log: these cells were seen before the study.
            "seen before": run == "main" and side == "R0" and k == same(0.5),
        }  # fmt: skip
        parts = dict(zip(("rr", "rt", "tr", "tt"), four, strict=True)) | s._asdict()
        parts |= {
            "sizing - decision, decision first": s.sizing_second - s.decision_first,
            "sizing - decision, sizing first": s.sizing_first - s.decision_second,
        }
        for name, x in parts.items():
            interval = t_interval(x, level)
            row |= {name: interval.mean, f"{name} low": interval.low,
                    f"{name} high": interval.high}  # fmt: skip
        if headline:
            row["sizing share"] = s.sizing_share
            row["decision share"] = 1.0 - s.sizing_share
            row["claim"] = claim(s) if quantity == "risk" else None
        out.append(row)
    return out


def claims(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One answer per policy and k: the same in every generator, and with a second burn."""
    cells: dict[tuple[str, float, int], set[str]] = {}
    for r in rows:
        if r.get("claim") and r["run"] == "main":
            cells.setdefault((r["policy"], r["k long"], r["burns"]), set()).add(r["claim"])
    none = "no clear difference"
    out = []
    for (policy, k, burns), found in cells.items():
        if burns == 2:
            continue
        answer = found.pop() if len(found) == 1 else none
        second = cells.get((policy, k, 2))
        if second is None or answer == none:
            check = "not checked" if second is None else "-"
        else:
            check = "holds" if second == {answer} else "depends on the single burn"
        seen = any(r.get("seen before") for r in rows if (r["policy"], r["k long"]) == (policy, k))
        out.append({"policy": policy, "k": k, "adds more risk": answer, "second burn": check,
                    "seen before": seen})  # fmt: skip
    return out


def summarise(config: Config, root: Path) -> Tables:
    """Every number that the plan promises. The order is the order of the report."""
    main, radius, cap = (Store(config, step, root) for step in ("main", "radius", "cap"))
    files = {g: pairs_of(main, g) for g in config.generators}
    first = config.generators[0]
    fixed = pairs_of(radius, first)
    assert config.caps and config.radius_caps and config.stress_caps
    runs = comparisons(config, root)
    out: Tables = {}

    out["caps"] = []
    for name, stage, policy, caps in (
        ("main", "cap", "R0", config.caps),
        ("half weight below the floor", "cap", "stress R0", config.stress_caps),
        ("fixed radius", "radius cap", "R0", config.radius_caps),
    ):
        for g, value in caps.items():
            x = cap_values(cap, stage, g, policy)
            spread = float(x.std(ddof=1) / len(x) ** 0.5)
            out["caps"].append(
                {"run": name, "generator": g, "cap": value, "standard error": spread}
            )

    out["risk relative to the cap"] = []
    frozen = ("R0", "k1 rule", "k1 mdp")
    spots: list[tuple[str, list[Results], str, dict[str, float], list[K]]] = []
    for g, pairs in files.items():
        h1 = [same(k) for k in config.h1_ks]
        split_k = [same(k) for k in (*config.split_ks, 1.0)]
        spots += [(g, pairs, s, config.caps, h1) for s in ("h1 rule", "h1 mdp")]
        spots += [(g, pairs, s, config.stress_caps, h1) for s in ("stress rule", "stress mdp")]
        spots += [(g, pairs, s, config.caps, split_k) for s in frozen]
        if g == first:
            wide = [same(1.0), *config.wide_ks]
            spots += [(g, pairs, f"wide {s}", config.caps, wide) for s in frozen]
    spots += [(first, fixed, s, config.radius_caps, split_k) for s in frozen]
    dear: list[dict[str, Any]] = []
    regimes: list[dict[str, Any]] = []
    for g, pairs, side, caps, ks in spots:
        run = "fixed radius" if pairs is fixed else "main"
        for k in ks:
            where = {"run": run, "generator": g, "policy": side, "k long": k[0], "k short": k[1]}
            risk = np.array([p.mixed("risk", side, k) for p in pairs]) / caps[g]
            i = t_interval(risk)
            out["risk relative to the cap"].append(where | {
                "risk / cap": i.mean, "low": i.low, "high": i.high,
                "one-sided upper bound": upper_bound(risk),
                "standard error / risk": float(risk.std(ddof=1) / len(risk) ** 0.5 / i.mean),
                "standard error / cap": float(risk.std(ddof=1) / len(risk) ** 0.5),
            })  # fmt: skip
            fuel = t_interval(CM * np.array([p.mixed("fuel", side, k) for p in pairs]))
            most = CM * np.array([p.get("dear fuel", side, k) for p in pairs])
            dear.append(where | {
                "fuel, cm/s": fuel.mean, "low": fuel.low, "high": fuel.high,
                "share of the most expensive 1%": float(most.mean() / fuel.mean) if fuel.mean
                else None,
            })  # fmt: skip
            for regime in ("reported", "true"):
                for name in ("diluted", "robust"):
                    group = f"{name}, {regime}"
                    row = where | {"group": group}
                    for q in ("risk", "fuel", "weight"):
                        part = t_interval(
                            np.array([p.mixed(q, side, k, group=group) for p in pairs])
                        )
                        row |= {q: part.mean, f"{q} low": part.low, f"{q} high": part.high}
                    regimes.append(row)

    out["rule against MDP"] = [row for run in runs.values() for row in run.rows()]
    out["mixtures before and after the move"] = [r for run in runs.values() for r in run.shares()]

    parts = []
    for g, pairs in files.items():
        for side in frozen:
            for error in config.split_ks:
                parts += _split_rows("main", g, pairs, side, same(error), True)
                if side != "k1 mdp":
                    parts += _split_rows("main", g, pairs, side, same(error), True, burns=2)
            if g == first:
                for wide_k in config.wide_ks:
                    parts += _split_rows("main", g, pairs, f"wide {side}", wide_k, False)
    for side in frozen:
        for error in config.split_ks:
            parts += _split_rows("fixed radius", first, fixed, side, same(error), False)
    out["which error adds more risk"] = claims(parts)
    out["split of the added risk and fuel"] = parts

    out["risk after a burn of R0"] = []
    for g, pairs in files.items():
        for error in config.split_ks:
            burned, measured, formula = (
                np.array([p.get(q, "R0", same(error)) for p in pairs])
                for q in ("burned", "measured", "formula")
            )

            i = t_interval(measured / burned)
            out["risk after a burn of R0"].append({
                "generator": g, "k": error, "measured": i.mean, "low": i.low, "high": i.high,
                "closed form": float(np.mean(formula / burned)),
            })  # fmt: skip

    out["fuel at the cap of each MDP version"] = []
    for g, pairs in files.items():
        for name, ks_of in (("k1", (1.0,)), ("h1", config.h1_ks)):
            for v in VERSIONS:
                out["fuel at the cap of each MDP version"].append({
                    "generator": g, "tuned for": "H1" if name == "h1" else "k = 1", "version": v,
                    **fuel_ratio(pairs, f"{name} {v}", f"{name} mdp", ks_of, config.caps[g]),
                })  # fmt: skip
    out["MDP trained on reached events"] = reached(config, files)
    out["fuel and its most expensive events"] = dear
    out["contributions by regime"] = regimes
    out["burns decided by a fallback"] = [
        {"run": run, "generator": g, "policy": side, "mean share": float(np.mean(x)),
         "largest share": max(x)}
        for run, g, pairs, sides in (
            *(("main", g, p, ("h1 mdp", "stress mdp", "k1 mdp", "reached mdp"))
              for g, p in files.items()),
            ("fixed radius", first, fixed, ("k1 mdp",)),
            *((EXPLORATORY, g, p, ("reached h1 mdp",))
              for g, p in (runs[EXPLORATORY].files["mdp"] if EXPLORATORY in runs else {}).items()),
        )
        for side in sides
        for x in [[p.get("fallback", side) for p in pairs]]
    ]  # fmt: skip
    grids = [Store(config, step, root) for step in ("grid", "converge")]
    early: list[dict[str, Any]] = []
    for grid in grids:
        for n in range(3):
            share = worst_fallback(grid.read(f"early-{n}"), "early", config.generators)
            size = 2**n * config.start_blocks * config.block
            early.append({"check": grid.step, "training events": size, "fallback share": share})
            if share <= THIN:
                break
    out["training events before the first round"] = early
    out["events of the main run"] = [
        {"events per seed": (config.blocks or 0) * config.block, "note": config.blocks_note}
    ]
    checks = [convergence(x) for x in grids]
    out["convergence of the MDP"] = [r for rows in checks for r in rows]
    left = [
        max(r["fuel saved"] for r in rows if r["round"] == rows[-1]["round"]) for rows in checks
    ]
    for row in out["rule against MDP"]:
        n = 0 if "k = 1" in str(row["run"]) else 1
        row["largest gain left in the MDP grid"] = left[n]
        row["fallback share of the MDP grid"] = checks[n][-1]["fallback share before"]
    return out


def render(tables: Tables) -> str:
    """The tables as Markdown."""

    def text(x: Any) -> str:
        if x is None:
            return ""
        if isinstance(x, bool):
            return "yes" if x else "no"
        return f"{x:.4g}" if isinstance(x, float) else str(x)

    out = ["# Results"]

    def row(cells: Sequence[Any]) -> str:
        return "| " + " | ".join(map(text, cells)) + " |"

    for title, rows in tables.items():
        columns = list(dict.fromkeys(c for r in rows for c in r))
        out += ["", f"## {title[0].upper()}{title[1:]}", "", row(columns)]
        out += [row(["---"] * len(columns)), *(row([r.get(c) for c in columns]) for r in rows)]
    return "\n".join(out) + "\n"
