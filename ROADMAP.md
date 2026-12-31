# Roadmap and validation gates

Work proceeds in phases. No phase starts until the gates before it pass, and every gate's evidence is public (CI logs, tests, reports). One exception, decided on 2026-12-25: the code, checks and pilot of phase 4 are done before G4 and G5 are settled. G4 passed on 2026-12-26. A comparison with published counts of alarms over time (test 4), with a rule that is not one of the study's, passed on 2026-12-30. By the author's decision, the main run no longer waits for a test. The pilot finished on 2026-12-31, so it now waits only for the dated update on OSF and the tag `prereg-v1.1`. G5 is recorded as not met; see the entries of 2026-12-25 and 2026-12-30 on G5 and on tests 1 to 4 in the deviations log of `prereg/HYPOTHESES.md`. The pilot prints interval widths and standard errors only, no results. The checkboxes are updated as work lands.

| Phase | Scope | Gate | Status |
|---|---|---|---|
| 0 | Repo, CI, pre-registration | CI green; input check against ESA Kelvins data; pre-registration timestamped on OSF | ✅ Registered on OSF ([dj3g4](https://osf.io/dj3g4)). The binding version is the tag; see the [deviations log](prereg/HYPOTHESES.md#deviations-log) |
| 1 | 2D Pc, maximum Pc, dilution coordinate, Monte Carlo Pc | **G1** NASA CARA test cases · **G2** agreement with independent implementations · **G3** MC vs analytic within 3 SE | ✅ |
| 2 | Mechanistic scenario generator (observed vs true), miscalibration transforms | Estimate errors have the covariance they claim at every CDM; counted collisions agree with the exact Pc within 3 SE where Pc ≥ 1e-2 | 🟡 Code and gate done, user guide pending |
| 3 | Baseline family, backward-induction MDP, dilution ablation | **G4** hand-traced toy MDP + closed-form anchor · **G5** Kuhl et al. baseline replication | 🟡 Code and G4 done, G5 is not met |
| 4 | Pilot, test of H1, split between decision and burn-size error | **G6** one command regenerates every figure; results frozen | 🟡 Code done. Of the study itself, the risk caps and the settings of the MDPs are computed |
| 5 | Validation report, documentation, v0.1.0 release with DOI | Independent reproduction by a third party | ⬜ |

## Gate checklist

- [x] P0: CI green on Python 3.11 to 3.13 (Linux)
- [x] P0: generator inputs checked against ESA Kelvins data (`validation/kelvins_plausibility.md`)
- [x] P0: design revision decided (`decisions/0006-design-review.md`)
- [x] P0: `prereg/HYPOTHESES.md` finalised, tagged `prereg-v1` and posted on OSF (an earlier version is attached there, see the deviations log)
- [x] G1: NASA CARA_Analysis_Tools 2D Pc test cases reproduced
- [x] G2: Pc and maximum Pc agree with keepout-ca and pyrmathconjunction (test-only oracles)
- [x] G3: Monte Carlo Pc agrees with analytic Pc within 3 standard errors
- [x] P2: simulated errors have the covariance they claim, and counted collisions agree with the exact Pc (`tests/test_scenario_gate.py`)
- [x] G4: three-epoch toy MDP matches a hand trace exactly (`validation/g4_hand_trace.md`)
- [ ] G5: Kuhl et al. (arXiv:2501.02667) rule-based baseline replicated, with deviations documented (tried twice, not met: `validation/kuhl_replication.md`)
- [x] G6: `dilution-audit reproduce` regenerates every number and figure from stored seeds and configs (shown in CI on invented events, `study/toy.toml`)
