# Roadmap and validation gates

Work proceeds in phases. No phase starts until the gates before it pass, and every gate's evidence is public (CI logs, tests, reports). The checkboxes are updated as work lands.

| Phase | Scope | Gate | Status |
|---|---|---|---|
| 0 | Repo, CI, pre-registration draft | CI green; pre-registration timestamped on OSF | 🟡 OSF registration pending |
| 1 | 2D Pc, maximum Pc, dilution coordinate, Monte Carlo Pc | **G1** NASA CARA test cases · **G2** agreement with independent implementations · **G3** MC vs analytic within 3 SE | 🟡 passing locally; awaiting CI |
| 2 | Mechanistic scenario generator (observed vs true), miscalibration transforms | Plausibility check against ESA Kelvins data | ⬜ |
| 3 | Baseline family, backward-induction MDP, dilution ablation | **G4** hand-traced toy MDP + closed-form anchor · **G5** Kuhl et al. baseline replication | ⬜ |
| 4 | Sweep runner, bootstrap bands, boundary maps | **G6** one command regenerates every figure; results frozen | ⬜ |
| 5 | Validation report, documentation, v0.1.0 release with DOI | Independent reproduction by a third party | ⬜ |

## Gate checklist

- [ ] P0: CI green on Python 3.11 to 3.13 (Linux and macOS)
- [ ] P0: `prereg/HYPOTHESES.md` finalised, tagged `prereg-v1` and posted on OSF
- [ ] G1: NASA CARA_Analysis_Tools 2D Pc test cases reproduced
- [ ] G2: Pc and maximum Pc agree with keepout-ca and pyrmathconjunction (test-only oracles)
- [ ] G3: Monte Carlo Pc agrees with analytic Pc within 3 standard errors
- [ ] G4: three-epoch toy MDP matches a hand trace exactly
- [ ] G5: Kuhl et al. (arXiv:2501.02667) rule-based baseline replicated, with deviations documented
- [ ] G6: `dilution-audit reproduce` regenerates every figure from stored seeds and configs
