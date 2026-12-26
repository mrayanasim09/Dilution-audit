# Dilution-audit

**Stress-test satellite collision-avoidance decision policies against a wrong tracking covariance.**

> Status: pre-alpha (Pc code, simulator and policies; gates G1–G4, G6 and the simulator gate pass, and [G5 is not met](validation/kuhl_replication.md)). No results yet; early runs that were seen are listed in section 12 and the deviations log of the study design. The study design in [`prereg/HYPOTHESES.md`](prereg/HYPOTHESES.md) was [registered on OSF](https://osf.io/dj3g4) on 2026-12-24, before the full experiment. The binding version is tagged `prereg-v1`. Progress against the validation gates is tracked in [`ROADMAP.md`](ROADMAP.md).

## The question

Operators decide whether to wait or to maneuver from the probability of collision (Pc), which is computed from tracking covariances. Recent work compares adaptive, MDP-based policies with fixed cutoff rules. They save propellant in some simulated settings, sometimes with a lower success rate, and not in every test:

- Kuhl et al., arXiv:2501.02667
- Ferrara et al., arXiv:2508.05876

Kim et al. (arXiv:2609.13428) plan with a fixed burn size and vary the tracking quality, but report no case with a wrong covariance.

Shen et al. ([2026](https://doi.org/10.1088/1742-6596/3350/1/012035)) tune how long a rule waits, trading fuel against missed and false alarms. Georges and Abdin (arXiv:2602.06088) train a policy with memory under poor observations.

All of these policies trust the covariance they are given. It can be used twice: to decide whether to burn, and to size the burn. When the uncertainty is large, Pc is *diluted*: it shrinks because the data are poor, not because the encounter is safe. Hejduk, Snow and Newman (2019) analyse this case.

This project asks:

> When the reported covariance is wrong, which error adds more risk: the wrong decision to burn, or the wrong size of the burn? And how much of the protection of an adaptive policy does a simple tuned rule give?

## What the package will do

`dilution-audit` is a policy-agnostic audit harness. You plug in any wait-or-maneuver policy, such as a threshold rule, an MDP or an RL agent. The harness then:

- applies controlled covariance miscalibration (a scale factor on sigma),
- keeps **observed** and **true** quantities separate (policies see only observed values, and scoring uses only true ones),
- splits the added risk into a **decision error** and a **burn-size error**,
- breaks results down by a signed dilution coordinate.

The simulator, the static rules, the MDP and the evaluator exist. `audit()` comes later.

## Try the simulator

```bash
python -m pip install git+https://github.com/mrayanasim09/Dilution-audit
```

```python
from dilution_audit import simulate
from dilution_audit.pc import pc_circle_many

events = simulate("G-A", n=10_000, seed=1)
seen = events.observed(k=0.5)  # reported sigma is half the true one
now = seen.until(24)  # what a policy knows 24 h before closest approach
pc = pc_circle_many(now.miss[:, -1], now.cov[:, -1], now.hbr)
print(events.mean(pc >= 1e-4))  # weighted number of alerts per conjunction
risk = pc_circle_many(events.estimate[:, -1], events.true_cov[:, -1], events.hbr)
print(events.mean(risk))  # collision risk if nobody ever burns
```

- **Units:** km and hours. In the encounter plane, x is the long axis of the starting covariance and the direction of a burn, and z is the short axis.
- **Averages:** use `events.mean`. Events have different weights, so `np.mean` gives a wrong answer.
- **No looking ahead:** at time `t` a policy may only use `seen.until(t)`. Later updates are close to the truth.
- **`reach`:** the largest factor on sigma, `k` times your policy's own inflation, that these events can be used for (4 if you say nothing). `evaluate` stops with an error above it. If your own policy inflates sigma, give it an `inflation` attribute.

## Test a policy

```python
import numpy as np

from dilution_audit import Rule, evaluate, simulate
from dilution_audit.policy import burn_size

events = simulate("G-A", n=10_000, seed=1)
rule = Rule(cutoff=24, threshold=1e-4)  # burn from 24 h on if Pc is at least 1e-4
for k in (1.0, 0.5):
    out = evaluate(rule, events, k)  # the rule sees sigma wrong by the factor k
    print(k, events.mean(out.fuel), events.mean(out.risk))


class CloseMiss:
    """Your own policy: burn in the last day if the miss is below 500 m."""

    def burn(self, seen):
        return (seen.hours[-1] <= 24) & (np.linalg.norm(seen.miss[:, -1], axis=1) < 0.5)

    def size(self, seen):
        return burn_size(seen.miss[:, -1], seen.cov[:, -1], seen.hbr, goal=1e-5)


out = evaluate(CloseMiss(), events, k=0.5)
print(events.mean(out.fuel), events.mean(out.risk))
```

- **Your policy** needs two methods, `burn` and `size`. `seen` holds only the updates up to now, so it cannot look ahead.
- **Which error adds risk?** `evaluate(rule, events, k=0.5, size_k=1.0)` decides with the wrong covariance and sizes the burn with the true one.
- **Fuel** is the move divided by the time left, so compare it, but do not read it as a real delta-v.

Planned, not final:

```python
report = audit(my_policy, events, k=0.5)
```

## Run the experiment

There are no results yet. The code of the experiment is finished, and a small version on invented events runs in a few minutes:

```bash
git clone https://github.com/mrayanasim09/Dilution-audit
cd Dilution-audit
python -m pip install -e ".[study]"
dilution-audit reproduce study/toy.toml
```

This writes tables to `results/toy/report.md` and figures to `results/toy/figures`. The numbers mean nothing, because the events are made up. They show that one command repeats every step from its seeds. The registered experiment uses the same command with [`study/study.toml`](study/study.toml), after its open settings are decided and published.

## How correctness is checked

The registered experiment runs after these checks. One of them, the replication, is not met. The [deviations log](prereg/HYPOTHESES.md#deviations-log) says what stands in for it. The checks are:

- reproducing NASA CARA's public 2D Pc test cases,
- agreeing with independent Pc implementations,
- Monte Carlo vs analytic Pc agreeing within 3 standard errors,
- simulated errors having the covariance they claim, within sampling error, and counted collisions agreeing with the exact Pc,
- a [hand-traced toy MDP](validation/g4_hand_trace.md),
- replicating a published baseline ([tried twice, not met](validation/kuhl_replication.md)),
- one-command regeneration of every figure.

See [`ROADMAP.md`](ROADMAP.md).

## Development

```bash
python -m pip install -e ".[test]"
pytest
```

Lint and type checks run on Python 3.11. On newer versions `[dev]` can make pip install a numpy pre-release.

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy
```

`sandbox/` holds early two-body propagation exercises. It is not part of the package.

## License

MIT, except the test data derived from NASA CARA_Analysis_Tools, which stays under the NASA Open Source Agreement. See [`LICENSE`](LICENSE) and [`tests/data/NOTICE`](tests/data/NOTICE).
