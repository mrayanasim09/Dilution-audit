"""Draw the figures of the paper from the tables of ``report``. Computes nothing itself."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dilution_audit.report import Tables

# Three hues that stay apart for colour-blind readers in every pair; markers differ as well.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, QUIET, GRID = "#191919", "#666666", "#e3e3e3"
POLICIES = {"R0": (BLUE, "o"), "rule": (ORANGE, "s"), "mdp": (AQUA, "D")}
NAMES = {"R0": "reference rule", "rule": "best rule", "mdp": "MDP"}

Rows = list[dict[str, Any]]


def draw(tables: Tables, folder: Path) -> list[Path]:
    """Every figure as PDF and PNG."""
    import matplotlib

    matplotlib.use("agg")
    from matplotlib import pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    figures = {
        "fuel": _fuel, "risk": _risk, "split": _split, "closed_form": _closed_form,
        "other_errors": _other_errors, "convergence": _convergence,
    }  # fmt: skip
    style: Any = {
        "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": QUIET,
        "xtick.color": QUIET, "ytick.color": QUIET, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 9, "axes.titlelocation": "left",
        "legend.frameon": False, "figure.constrained_layout.use": True, "pdf.fonttype": 42,
    }  # fmt: skip
    out = []
    with matplotlib.rc_context(style):
        for name, make in figures.items():
            figure = make(plt, tables)
            for kind, about in (("pdf", {"CreationDate": None}), ("png", {"Software": None})):
                path = folder / f"{name}.{kind}"
                figure.savefig(path, dpi=200, metadata=about)
                out.append(path)
            plt.close(figure)
    return out


def _dot(ax: Any, x: float, y: float, low: float, high: float, color: str, marker: str = "o",
         filled: bool = True, across: bool = True, label: str | None = None) -> None:  # fmt: skip
    """A mean with its interval, lying (``across``) or standing."""
    ends = ([low, high], [y, y]) if across else ([x, x], [low, high])
    ax.plot(*ends, color=color, linewidth=2, solid_capstyle="round", zorder=2)
    ax.plot(
        [x], [y], marker, color=color, markersize=7, zorder=3, label=label,
        markerfacecolor=color if filled else "white", markeredgewidth=1.5,
        markeredgecolor="white" if filled else color,
    )  # fmt: skip


def _panels(plt: Any, rows: int, columns: int, size: tuple[float, float], **more: Any) -> Any:
    figure, axes = plt.subplots(rows, columns, figsize=size, squeeze=False, **more)
    for ax in axes.flat:
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return figure, axes


def _family(policy: str) -> str:
    return policy.rsplit(" ", 1)[-1]


def _k(row: dict[str, Any]) -> str:
    long, short = row["k long"], row["k short"]
    return f"{long:g}" if long == short else f"{long:g} long, {short:g} short"


def _distinct(rows: Rows, key: str) -> list[Any]:
    return list(dict.fromkeys(r[key] for r in rows))


def _fuel(plt: Any, tables: Tables) -> Any:
    rows = tables["rule against MDP"]
    figure, axes = _panels(plt, 1, 1, (6.5, 0.8 + 0.32 * len(rows)))
    ax = axes[0, 0]
    ax.axvline(1.05, color=QUIET, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.annotate("margin of H1", (1.05, 1.0), xycoords=("data", "axes fraction"), color=QUIET,
                xytext=(3, 2), textcoords="offset points", fontsize=8)  # fmt: skip
    for y, r in enumerate(rows):
        if r["Q"] is None:
            ax.annotate("not available", (1.05, y), color=QUIET, va="center")
            continue
        _dot(ax, r["Q"], y, r["low"], r["high"], INK)
        ax.annotate(f"{r['Q']:.3f}", (r["high"], y), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8)  # fmt: skip
    marks = ["" if r["rule valid"] and r["mdp valid"] else " (not valid)" for r in rows]
    names = [f"{r['run']}, {r['generator']}{m}" for r, m in zip(rows, marks, strict=True)]
    ax.set_yticks(range(len(rows)), names)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Fuel of best rule / fuel of MDP (95% interval)")
    return figure


def _risk(plt: Any, tables: Tables) -> Any:
    rows = [r for r in tables["risk relative to the cap"] if r["policy"].startswith("h1 ")]
    generators = _distinct(rows, "generator")
    figure, axes = _panels(plt, 1, len(generators), (6.5, 2.8), sharey=True)
    ks = [f"{k:g}" for k in _distinct(rows, "k long")]
    for ax, g in zip(axes[0], generators, strict=True):
        ax.axhline(1.0, color=QUIET, linewidth=1.2)
        ax.axhline(1.10, color=QUIET, linewidth=1.2, linestyle=(0, (4, 3)))
        for side, shift in (("rule", -0.12), ("mdp", 0.12)):
            color, marker = POLICIES[side]
            for r in rows:
                if r["generator"] == g and _family(r["policy"]) == side:
                    x = ks.index(_k(r))
                    _dot(ax, x + shift, r["risk / cap"], r["low"], r["high"], color, marker,
                         across=False, label=NAMES[side] if x == 0 else None)  # fmt: skip
        ax.set_xticks(range(len(ks)), ks)
        ax.set_xlim(-0.5, len(ks) - 0.5)
        ax.set_title(g)
        ax.set_xlabel("Error of sigma, k")
    axes[0, 0].set_ylabel("True risk / cap (95% interval)")
    axes[0, 0].legend(loc="best")
    return figure


def _split(plt: Any, tables: Tables) -> Any:
    """Parts of the added risk in both orders, in units of the cap."""
    rows = [
        r for r in tables["split of the added risk and fuel"]
        if r["of"] == "risk" and r["run"] == "main" and "claim" in r
    ]  # fmt: skip
    caps = {r["generator"]: r["cap"] for r in tables["caps"] if r["run"] == "main"}
    generators, ks = _distinct(rows, "generator"), _distinct(rows, "k long")
    lines = list(dict.fromkeys((r["policy"], r["burns"]) for r in rows))
    figure, axes = _panels(
        plt, len(generators), len(ks), (6.5, 1.2 + 0.45 * len(lines) * len(generators)),
        sharey=True, sharex="col",
    )  # fmt: skip
    for i, g in enumerate(generators):
        for j, k in enumerate(ks):
            ax = axes[i, j]
            ax.axvline(0.0, color=QUIET, linewidth=1.2)
            for r in rows:
                if (r["generator"], r["k long"]) != (g, k):
                    continue
                y = lines.index((r["policy"], r["burns"]))
                if r["seen before"]:
                    ax.annotate("seen before the study", (1.0, y - 0.42),
                                xycoords=("axes fraction", "data"), ha="right", va="center",
                                fontsize=7, color=QUIET)  # fmt: skip
                for part, shift, color, marker, filled in (
                    ("decision_first", -0.27, BLUE, "o", True),
                    ("decision_second", -0.09, BLUE, "o", False),
                    ("sizing_second", 0.09, ORANGE, "s", True),
                    ("sizing_first", 0.27, ORANGE, "s", False),
                ):
                    x, low, high = (r[part + end] / caps[g] for end in ("", " low", " high"))
                    _dot(ax, x, y + shift, low, high, color, marker, filled)
            ax.set_title(f"{g}, k = {k:g}")
            ax.grid(axis="y", visible=False)
            names = [
                f"{NAMES[_family(p)]}{', 2 burns' if burns == 2 else ''}" for p, burns in lines
            ]
            ax.set_yticks(range(len(lines)), names)
            ax.set_ylim(len(lines) - 0.5, -0.5)
    for ax in axes[-1]:
        ax.set_xlabel(f"Added risk / cap ({rows[0]['interval']:g}% interval)")
    handles = [
        plt.Line2D([], [], color=c, marker=m, markerfacecolor=c if filled else "white", label=text)
        for c, m, filled, text in (
            (BLUE, "o", True, "decision, changed first"),
            (BLUE, "o", False, "decision, changed second"),
            (ORANGE, "s", True, "burn size, changed second"),
            (ORANGE, "s", False, "burn size, changed first"),
        )
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=2)
    return figure


def _closed_form(plt: Any, tables: Tables) -> Any:
    rows = tables["risk after a burn of R0"]
    figure, axes = _panels(plt, 1, 1, (6.5, 2.6))
    ax = axes[0, 0]
    for x, r in enumerate(rows):
        _dot(ax, x - 0.08, r["measured"], r["low"], r["high"], BLUE, "o", across=False,
             label="simulated (95% interval)" if x == 0 else None)  # fmt: skip
        ax.plot([x + 0.08], [r["closed form"]], "s", color=ORANGE, markersize=7,
                label="closed form" if x == 0 else None)  # fmt: skip
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)), [f"{r['generator']}\nk = {r['k']:g}" for r in rows])
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylabel("True Pc after a burn of R0")
    ax.legend()
    return figure


def _other_errors(plt: Any, tables: Tables) -> Any:
    rows = [r for r in tables["risk relative to the cap"] if r["policy"].startswith("wide ")]
    ks = list(dict.fromkeys(_k(r) for r in rows))
    figure, axes = _panels(plt, 1, 1, (6.5, 3.0))
    ax = axes[0, 0]
    ax.axhline(1.0, color=QUIET, linewidth=1.2)
    for n, (name, (color, marker)) in enumerate(POLICIES.items()):
        for r in rows:
            if _family(r["policy"]) == name:
                x = ks.index(_k(r))
                # The lower end of an interval can be negative, which a log axis cannot show.
                low = max(r["low"], 0.2 * r["risk / cap"])
                _dot(ax, x + 0.2 * (n - 1), r["risk / cap"], low, r["high"], color, marker,
                     across=False, label=NAMES[name] if x == 0 else None)  # fmt: skip
    ax.set_yscale("log")
    ax.set_xticks(range(len(ks)), [k.replace(", ", ",\n") for k in ks])
    ax.set_xlim(-0.5, len(ks) - 0.5)
    ax.set_title(rows[0]["generator"])
    ax.set_xlabel("Error of sigma, k (one number: both axes)")
    ax.set_ylabel("True risk / cap (95% interval)")
    ax.legend()
    return figure


def _convergence(plt: Any, tables: Tables) -> Any:
    rows = tables["convergence of the MDP"]
    checks = _distinct(rows, "check")
    titles = {"grid": "MDP for k = 1", "converge": "MDP for H1"}
    names = {"pc": "Pc bins", "cost": "cost bins", "dilution": "dilution bins",
             "train": "training events", "parts": "splits of the weight"}  # fmt: skip
    lines: Sequence[Any] = _distinct(rows, "doubled")
    figure, axes = _panels(plt, 1, len(checks), (6.5, 2.8), sharey=True)
    generators = _distinct(rows, "generator")
    for ax, check in zip(axes[0], checks, strict=True):
        ax.axvline(1.0, color=QUIET, linewidth=1.2, linestyle=(0, (4, 3)))
        for r in rows:
            if r["check"] == check:
                n = generators.index(r["generator"])
                y = lines.index(r["doubled"]) + 0.18 * (2 * n - 1) + 0.06 * (r["round"] - 1)
                ax.plot([100.0 * r["fuel saved"]], [y], "os"[n], color=(BLUE, ORANGE)[n],
                        markersize=7, markeredgecolor="white")  # fmt: skip
                ax.annotate(str(r["round"]), (100.0 * r["fuel saved"], y), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=7,
                            color=QUIET)  # fmt: skip
        ax.set_yticks(range(len(lines)), [names[x] for x in lines])
        ax.set_ylim(len(lines) - 0.5, -0.5)
        ax.set_title(titles[check])
        ax.set_xlabel("Fuel saved by doubling, % (label: round)")
    handles = [
        plt.Line2D([], [], color=c, marker=m, linestyle="", label=g)
        for g, c, m in zip(generators, (BLUE, ORANGE), "os", strict=False)
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=2)
    return figure
