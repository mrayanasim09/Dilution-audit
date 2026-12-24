"""The simulator example in the README runs as printed."""

import re
from pathlib import Path

import pytest


def test_simulator_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    example = next(b for b in blocks if "simulate(" in b)
    assert "audit(" not in example  # that part does not exist yet
    exec(compile(example, "README.md", "exec"), {})
    alerts, risk = map(float, capsys.readouterr().out.split())
    assert 0.0 < risk < alerts
