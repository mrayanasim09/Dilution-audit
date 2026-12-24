# Dilution-audit

**Stress-test satellite collision-avoidance decision policies against a wrong tracking covariance.**

> Status: pre-alpha (Phase 1 complete: Pc code and gates G1–G3). No results yet. The study design in [`prereg/HYPOTHESES.md`](prereg/HYPOTHESES.md) was [registered on OSF](https://osf.io/dj3g4) on 2026-12-24, before the full experiment. The binding version is tagged `prereg-v1`. Progress against the validation gates is tracked in [`ROADMAP.md`](ROADMAP.md).

## The question

Operators decide whether to wait or to maneuver from the probability of collision (Pc), which is computed from tracking covariances. Recent work compares adaptive, MDP-based policies with fixed cutoff rules. They save propellant in some simulated settings, sometimes with a lower success rate, and not in every test:

- Kuhl et al., arXiv:2501.02667
- Ferrara et al., arXiv:2508.05876

Kim et al. (arXiv:2609.13428) plan with a fixed burn size and vary the tracking quality, but report no case with a wrong covariance.

All of these policies trust the covariance they are given. It can be used twice: to decide whether to burn, and to size the burn. When the uncertainty is large, Pc is *diluted*: it shrinks because the data are poor, not because the encounter is safe. Hejduk, Snow and Newman (2019) analyse this case.

This project asks:

> When the reported covariance is wrong, which error adds more risk: the wrong decision to burn, or the wrong size of the burn? And how much of the protection of an adaptive policy does a simple tuned rule give?

## What the package will do

`dilution-audit` is a policy-agnostic audit harness. You plug in any wait-or-maneuver policy, such as a threshold rule, an MDP or an RL agent. The harness then:

- applies controlled covariance miscalibration (a scale factor on sigma),
- keeps **observed** and **true** quantities separate (policies see only observed values, and scoring uses only true ones),
- splits the added risk into a **decision error** and a **burn-size error**,
- breaks results down by a signed dilution coordinate.

Planned interface (not final):

```python
from dilution_audit import audit, simulate

events = simulate("G-A", n=100_000, seed=1)
seen = events.observed(k=0.5)  # what a policy sees when the reported sigma is half the true one
report = audit(my_policy, events)
```

## How correctness is checked

Results are not produced until every validation gate passes. The gates are:

- reproducing NASA CARA's public 2D Pc test cases,
- agreeing with independent Pc implementations,
- Monte Carlo vs analytic Pc agreeing within 3 standard errors,
- a hand-traced toy MDP,
- replicating a published baseline,
- one-command regeneration of every figure.

See [`ROADMAP.md`](ROADMAP.md).

## Development

```bash
python -m pip install -e ".[test]"
pytest -m "not slow"      # fast tests (what CI runs)
```

Lint and type checks run on Python 3.11. On newer versions `[dev]` can make pip install a numpy pre-release.

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy
```

`sandbox/` holds early two-body propagation exercises. It is not part of the package.

## License

MIT, except the test data derived from NASA CARA_Analysis_Tools, which stays under the NASA Open Source Agreement. See [`LICENSE`](LICENSE) and [`tests/data/NOTICE`](tests/data/NOTICE).
