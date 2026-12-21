# Pre-registration: Calibration-Robustness of Collision-Avoidance Decisions

**Status: DRAFT, not yet registered.** It becomes binding when it is tagged `prereg-v1` and posted on OSF, before any full parameter sweep. Items marked **[DECIDE]** are still open. Changes after registration are listed in the deviations log at the end, each with a reason.

## 1. Research question

When does an adaptive wait-or-maneuver policy lose its fuel advantage over the best cutoff-rule baseline if the tracking covariance is miscalibrated? How does the answer depend on the probability-dilution regime?

## 2. Hypotheses

- **H1.** Under a calibrated covariance, the adaptive policy's fuel advantage over the best baseline is concentrated in the dilution regime (s > 0).
- **H2.** Once covariance miscalibration passes a threshold k*, that advantage shrinks to zero or reverses.
- **H3.** H1 and H2 both hold under two independent scenario generators.
- **Null results.** A null result for any hypothesis is reported in full and counts as a publishable outcome.

## 3. Definitions

| Symbol | Definition |
|---|---|
| Pc | 2D probability of collision at TCA, computed from *observed* state and covariance |
| s | Signed dilution coordinate, `s = log10(σ_true / σ_at_max_Pc)`. The event is diluted when s > 0 |
| Pc_max / Pc | Severity measure, reported only and never used to define regimes |
| k | Miscalibration scale applied to the covariance (k < 1 means overconfident, k > 1 means conservative) |
| Collision | True miss distance < hard-body radius, using the simulator's ground truth |
| Risk(π) | True collision rate of policy π, estimated with stratified sampling and reweighted to the population |
| Fuel(π) | Mean Δv (or Δm) per event |

## 4. Policies compared

- **Baseline family.** Maneuver at the first epoch at or after cutoff t_c where Pc ≥ p*. The grid is t_c ∈ {first alert, 48 h, 24 h} × p* ∈ {1e-4, 1e-5}. **[DECIDE: confirm grid; verify the 1e-4 and 1e-5 sources at the PDF]**
- **Adaptive policy.** Backward-induction MDP. Its state is the Pc bucket, the time-to-TCA epoch, the maneuver-taken flag and the *observed* dilution bucket.
- **Ablation.** The same MDP without the dilution bucket.

## 5. Primary estimand: fuel advantage at matched risk

1. **Tuning (calibrated covariance, tuning seeds only).** The *best baseline* B* is the family member with the lowest fuel whose Risk ≤ ρ, where ρ is the target risk level **[DECIDE ρ]**. The adaptive policy's risk-penalty weight is tuned so that its Risk ≤ Risk(B*). Both policies are then **frozen**.
2. **Evaluation (evaluation seeds, disjoint from tuning seeds).** For each miscalibration level k and dilution regime, both frozen policies act on the same miscalibrated observed quantities. We estimate:
   - ΔF(k) = Fuel(B*) − Fuel(adaptive)
   - ΔR(k) = Risk(adaptive) − Risk(B*)
3. **The advantage holds at k** when the lower simultaneous 95% band of ΔF(k) is above 0 **and** the upper simultaneous 95% band of ΔR(k) is at or below the non-inferiority margin δ **[DECIDE δ]**.
4. **Threshold k\*** (H2) is the smallest |log k| at which the advantage no longer holds. It is reported with a bootstrap CI.

B* is selected under calibrated conditions because a real operator does not know the covariance is miscalibrated.

## 6. Secondary analyses (pre-specified, reported regardless of outcome)

- **Pareto-frontier gap.** Fuel-vs-risk frontiers of the whole baseline family against the adaptive policy swept over its risk weight, compared at Risk(B*).
- **Oracle baseline.** ΔF and ΔR against the best baseline *per cell* (a baseline that knows the miscalibration). This is a conservative comparison.
- **Dilution ablation.** The adaptive policy with and without the dilution bucket.
- **Safe-event share.** Results as a function of the share of safe events in the population.

## 7. Statistical plan

- Stratified sampling by true outcome class, with results reweighted to the population.
- Bootstrap over events, with **simultaneous 95% bands** across all cells of the boundary map (max-statistic bootstrap).
- **Episodes per cell, N.** A pilot run on pilot-only seeds measures the variance. N is then fixed so that the half-width of the ΔF band is ≤ **[DECIDE target]**, and recorded here *before* the full sweep.
- The number of unsafe dilution-regime events is reported for every cell.
- Every CI that crosses zero is flagged.

## 8. Scenario generators

- **G-A (primary), mechanistic.** The covariance shrinks with each tracking update (Kuhl-style multiplicative factors), and measurements are drawn from the true covariance. A log-Pc random walk is not used. **[DECIDE parameters after the plausibility check]**
- **G-B (for H3).** A mechanistically different covariance-evolution model. **[DECIDE which model]**
- **ESA Kelvins data (CC-BY-4.0)** is used only to check that generator distributions are plausible. It is never used to fit the miscalibration.

## 9. Miscalibration

- **Primary:** scalar scale k ∈ [0.5, 2].
- **Stress test:** k ∈ [0.2, 5], reported separately.
- **Extensions:** mean bias and directional bias, if time allows.
- Every transformed covariance must pass a positive-definiteness check.

## 10. Maneuver model and limitations (stated in advance)

Impulsive single burn, Δm ≈ Δv × lead time, covariance unchanged after the burn. No claims are made about real operators or real fleets. All claims are conditional on the generator and these assumptions.

## 11. Validation gates (all must pass before the full sweep)

G1 NASA CARA 2D Pc test cases · G2 agreement with independent Pc implementations · G3 Monte Carlo vs analytic Pc within 3 SE · G4 hand-traced 3-epoch toy MDP (plus a closed-form 2-epoch anchor) · G5 replication of the Kuhl et al. baseline · G6 one-command figure regeneration.

## Deviations log

_None yet._
