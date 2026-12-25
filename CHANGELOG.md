# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `dilution-audit`, a command that runs the registered experiment step by step from `study/study.toml`, and `dilution-audit reproduce`, which gives every number and figure again. Every result file records the settings and the code that made it. `study/toy.toml` is a small version on invented events, and CI runs it. Needs the new extra `[study]` (pyarrow and matplotlib).
- `stats`: fuel at equal risk, intervals, the verdict of H1 and the split of the added risk.
- `Rule`, `evaluate`, `Policy` and `Outcome`: static rules with exact burn sizes, and an evaluator for any policy that separates the decision from the burn size and allows a second burn.
- `Events.reach`: `evaluate` raises if a policy inflates sigma more than the simulated region covers.
- The Pc functions for many events work in parts, so memory no longer grows by 5 kB per event.
- `mdp` and `search`: an MDP trained by backward induction, and the tuning of rules and MDPs under a risk cap.
- `validation/kuhl_replication.md`: an attempt to replicate the rules of Kuhl et al., Table 4, which does not meet the pass rule (gate G5 stays open).
- `simulate`, `Events` and `Observed`: weighted close passes from two covariance models, with true and reported values kept apart, and `scale` to make a covariance wrong. The gate in `tests/test_scenario_gate.py` checks the errors and the collision count.
- `dilution_audit.pc`: 2D Pc in the encounter plane (circle, square, equal-area square), CARA-style covariance remediation, maximum Pc over covariance scale, signed dilution coordinate, Monte Carlo Pc with standard error.
- G1 fixture from NASA CARA_Analysis_Tools (11 Alfano 2009 cases and the Omitron case) and its build script; G2 agreement tests against pyrmathconjunction and keepout-ca (`[oracle]` extra, separate CI job); G3 Monte Carlo agreement and property tests.
- `pc_circle_many`, `max_pc_over_scale_many` and `dilution_coordinate_many` for many events at once.
- New study design (decision 0006): one hypothesis on how close a tuned rule comes to the MDP, and a split of the added risk into decision error and burn-size error. The pre-registration is rewritten to match, compares fuel at equal risk, and was made final on 2026-12-24. Registered on OSF as [dj3g4](https://osf.io/dj3g4).
- `scripts/check_kelvins.py` compares the short axis of the generator with Kelvins. The long axis and the axis ratio are now drawn together.
- `scripts/plan_numbers.py`: the chance of each H1 verdict and the shrink of both generators, as quoted in the plan.
- Design review (decision 0006), and `scripts/design_review.py`, which reproduces its tables.
- `scripts/feasibility.py`: reproduces the feasibility run of decision 0005.
- `scripts/check_kelvins.py` and `validation/kelvins_plausibility.md`: generator inputs checked against, and then set from, ESA Kelvins data.
- Pre-registration revised after feasibility runs (decision 0005): relative saving in H1, risk matched per regime, absolute risk as co-primary, Kelvins check before registration.
- NASA Open Source Agreement and a notice for the NASA-derived test data, which is not MIT and is left out of the source archive.
- Pre-registration revised before registration (decision 0004): regime definition, sequential estimate errors, event population, burn size, testable H1 and H2, 279 baseline rules, tighter fuel precision.
- Pre-registration: baseline grid, ρ, δ, precision targets, rare-event sampling and the second generator are now specified.
- Package skeleton (`src/dilution_audit`), CI (Python 3.11–3.13, Linux), lint and type checks.
- Pre-registration draft (`prereg/HYPOTHESES.md`), roadmap with validation gates, decision records.

### Fixed
- `encounter_plane` and `pc2d` raise `ValueError` if either covariance has a clearly negative eigenvalue. Before, only the sum was checked, so one covariance with the wrong sign could lower Pc without a warning.
- `pc_circle_many` is accurate when both sigmas are below 2% of the hard-body radius. Before, Pc could be off by more than 20% for a miss near the edge of the disc. The same change makes maximum Pc and the dilution coordinate exact for a miss just outside the disc.
- Study plan: events are drawn from a wider region with weights, because policies that inflate sigma also burn for events below the 1e-7 floor (decision 0006, change 19). `scripts/plan_numbers.py` prints the shares, now with the exact boundary of the region and for a policy that burns at every chance.
- Study plan: one ellipse as the event region, half of the events drawn in the floor, an own event set for k > 1, a stress run for H1 and a stricter check of the simulator (decision 0006, changes 23 to 31). `scripts/early_split.py` reproduces an early look at the main measurement. `scripts/check_kelvins.py` counts the passes below the floor.
- `pc_monte_carlo` clips eigenvalues as Pc does. Before, it raised `LinAlgError` on covariances that Pc accepts.
- `pc_circle_many`, `max_pc_over_scale_many` and `dilution_coordinate_many` raise `ValueError` for a miss vector or covariance without an event dimension. A flat miss vector was read as two events.
- `pc_monte_carlo` raises `ValueError` for fewer than one sample. Before, zero samples divided by zero and a negative number returned a Pc of 0.
- `scripts/feasibility.py` no longer lets the adaptive policy stop monitoring with a burn of size zero, and chooses its risk weight by the reported regime. The table in decision 0005 is corrected.
- `pc_circle_many` and `max_pc_over_scale_many` accept one miss vector with many covariances. Before, the second raised `IndexError`.
- A covariance that is not symmetric, or has a clearly negative eigenvalue, now raises `ValueError`. Before, it gave a wrong Pc without a warning.
- `max_pc_over_scale` and `dilution_coordinate` clip eigenvalues as Pc does, so they no longer fail on covariances that Pc accepts.
- The G2 job in CI fails if an oracle package does not load. Before, its tests were skipped and the job passed.
- Pc could come out at half its true value, or at zero for the square, when the covariance was very thin compared with the hard-body radius. Both shapes are now integrated along the covariance's thin axis.
- Eigenvalue clipping now follows NASA CARA's limit exactly. Before, a clipped covariance could raise an error (found with CARA's `testNonPositiveDefinite` case, now part of G1).
- A direct hit could return NaN, or a Pc of zero when the states were not exactly at closest approach.
- NaN or infinite inputs, a negative hard-body radius and zero relative velocity now raise `ValueError`.
- G2 now also checks maximum Pc against keepout-ca.
