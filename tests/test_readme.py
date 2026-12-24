"""The examples in the README run as printed."""

import re
from pathlib import Path

import pytest


def run(call: str, capsys: pytest.CaptureFixture[str]) -> list[list[float]]:
    """Run the first Python block that contains ``call``; return the numbers it prints."""
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    example = next(b for b in blocks if call in b)
    assert "audit(" not in example  # that part does not exist yet
    exec(compile(example, "README.md", "exec"), {})
    return [[float(x) for x in line.split()] for line in capsys.readouterr().out.splitlines()]


def test_simulator_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    [[alerts], [risk]] = run("seen.until(", capsys)
    assert 0.0 < risk < alerts


def test_policy_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    (k, fuel, risk), (half, _, wrong), (own_fuel, own_risk) = run("evaluate(", capsys)
    assert (k, half) == (1.0, 0.5)
    assert risk < wrong  # a sigma reported too small costs safety
    assert min(fuel, risk, own_fuel, own_risk) > 0.0
