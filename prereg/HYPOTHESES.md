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

- **Baseline family (18 rules).** Maneuver at the first CDM epoch at or after cutoff t_c where Pc ≥ p*. The grid is t_c ∈ {72, 64, 56, 48, 40, 32, 24, 16, 8} h × p* ∈ {1e-4, 1e-5}.
  - The t_c set is the nine rule-based planners of Kuhl et al. (arXiv:2501.02667, Table 4), which makes G5 a direct replication. t_c = 72 h is "first alert" because the first CDM arrives at 72 h, and t_c = 24 h is the cut-off policy of Ferrara et al. (arXiv:2508.05876).
  - p* = 1e-5 is the threshold used by Kuhl et al. p* = 1e-4 is NASA CARA's mitigation threshold (Hejduk & Snow 2019; NASA CARA risk-assessment page). **[VERIFY 1e-4 wording in CA Handbook Rev 2, Vol. 1]**
  - A larger family makes the best baseline harder to beat, so the comparison is conservative.
- **Adaptive policy.** Backward-induction MDP. Its state is the Pc bucket, the time-to-TCA epoch, the maneuver-taken flag and the *observed* dilution bucket.
- **Ablation.** The same MDP without the dilution bucket.

## 5. Primary estimand: fuel advantage at matched risk

1. **Tuning (calibrated covariance, tuning seeds only).** The *best baseline* B* is the family member with the lowest fuel whose Risk ≤ ρ. **ρ = Risk of the status-quo rule R₀ (t_c = 24 h, p* = 1e-4)**, which is a 24-hour cut-off combined with the CARA threshold. Tying ρ to the status quo avoids an arbitrary absolute risk number. Sensitivity analysis: ρ from (24 h, 1e-5). The adaptive policy's risk-penalty weight is tuned so that its Risk ≤ Risk(B*). Both policies are then **frozen**.
2. **Evaluation (evaluation seeds, disjoint from tuning seeds).** For each miscalibration level k and dilution regime, both frozen policies act on the same miscalibrated observed quantities. We estimate:
   - ΔF(k) = Fuel(B*) − Fuel(adaptive)
   - ΔR(k) = Risk(adaptive) − Risk(B*)
3. **The advantage holds at k** when the lower simultaneous 95% band of ΔF(k) is above 0 **and** the upper simultaneous 95% band of ΔR(k) is at or below the non-inferiority margin δ. **δ is relative: Risk(adaptive)/Risk(B*) ≤ 1.10**, tested on the log risk ratio. A relative margin is used because absolute risk differs by orders of magnitude between dilution regimes. 10% is small compared with the Pc changes that a covariance scale error of 0.5–2 produces, so no accepted advantage is bought with a risk increase as large as the effect under study. The full ΔR curve is also published so readers can apply their own margin.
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
- **Episodes per cell, N.** A pilot run on pilot-only seeds measures the variance. N is then fixed so that, in the calibrated cell, (a) the half-width of the ΔF band is ≤ 5% of Fuel(B*), and (b) the half-width of the log-risk-ratio band is ≤ log(1.05), which is half the margin δ, so the non-inferiority test has power. N is recorded here *before* the full sweep. If a compute cap is hit, the achieved precision is reported.
- **Rare-event estimation.** True collisions are rare, so the true miss vector is drawn from a proposal concentrated near the hard-body region (stratified importance sampling), and every estimate carries its importance weights. Effective sample size is reported for each cell.
- The number of unsafe dilution-regime events is reported for every cell.
- Every CI that crosses zero is flagged.

## 8. Scenario generators

- **G-A (primary), multiplicative-update model.** This follows Kuhl et al.: CDMs every 8 h from 72 h to TCA. The secondary is observed with p_obs = 0.5, and each observation scales its covariance by (1 − k_d) with k_d ~ U(0.05, 0.3). The primary covariance is scaled by (1 − k_c) with k_c = 0.05 at every update (Kuhl et al., Table 5). Measurements are drawn from the true covariance. A log-Pc random walk is not used. These defaults may be changed only after the Kelvins plausibility check, and any change is logged as a deviation.
- **G-B (for H3), Kalman process-noise model.** The covariance is propagated between observations with additive process noise, so it *grows* between updates (the state-noise-compensation mechanism of Zaidi & Hejduk 2016). It *shrinks* only through a linear-Gaussian measurement update. Observation times are irregular (Poisson). This differs from G-A in three ways: the covariance can grow, the size of each shrink depends on the measurement geometry, and the cadence is not fixed.
- **ESA Kelvins data (CC-BY-4.0)** is used only to check that generator distributions are plausible. It is never used to fit the miscalibration.

## 9. Miscalibration

- **Primary:** scalar scale k ∈ [0.5, 2] on the covariance (k < 1 is undersized, k > 1 oversized). Zaidi & Hejduk (2016) report that undersized covariances are far more common in practice than oversized ones, so k < 1 is the operationally important side. Both sides are still reported.
- **Stress test:** k ∈ [0.2, 5], reported separately.
- **Extensions:** mean bias and directional bias, if time allows.
- Every transformed covariance must pass a positive-definiteness check.

## 10. Maneuver model and limitations (stated in advance)

Impulsive single burn, Δm ≈ Δv × lead time, covariance unchanged after the burn. No claims are made about real operators or real fleets. All claims are conditional on the generator and these assumptions.

## 11. Validation gates (all must pass before the full sweep)

G1 NASA CARA 2D Pc test cases · G2 agreement with independent Pc implementations · G3 Monte Carlo vs analytic Pc within 3 SE · G4 hand-traced 3-epoch toy MDP (plus a closed-form 2-epoch anchor) · G5 replication of the Kuhl et al. baseline · G6 one-command figure regeneration.

## Deviations log

_None yet._
