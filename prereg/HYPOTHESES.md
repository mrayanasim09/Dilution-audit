# Pre-registration: Calibration-Robustness of Collision-Avoidance Decisions

**Status: DRAFT, not yet registered.** It becomes binding when it is tagged `prereg-v1` and posted on OSF, before any full parameter sweep. Items marked **[DECIDE]** are still open. Changes after registration are listed in the deviations log at the end, each with a reason.

## 1. Research question

When does an adaptive wait-or-maneuver policy lose its fuel advantage over the best cutoff-rule baseline if the tracking covariance is miscalibrated? How does the answer depend on the probability-dilution regime?

## 2. Hypotheses

- **H1.** Under a calibrated covariance (k = 1), the adaptive policy saves more fuel per event in the diluted regime than in the robust regime, ΔF(diluted) − ΔF(robust) > 0, and the risk condition of §5.3 holds in each regime separately.
- **H2.** Once covariance miscalibration passes a threshold k*, the advantage is lost: the fuel saving vanishes or the added risk exceeds the margin.
- **H3.** H1 and H2 both hold under two independent scenario generators.
- **Null results.** A null result for any hypothesis is reported in full and counts as a publishable outcome.

## 3. Definitions

| Symbol | Definition |
|---|---|
| Pc | 2D probability of collision at TCA, computed from *observed* state and covariance |
| s | Signed dilution coordinate, `s = log10(σ / σ_at_max_Pc)` |
| Regime | Diluted when s > 0, robust when s ≤ 0. Fixed once per event, before any decision: s is computed at the first CDM from the *estimated* miss and the *true* (unscaled) covariance, and does not change with k. An estimated miss inside the hard-body radius counts as diluted |
| Policy's dilution bucket | The same coordinate computed from the *reported* covariance. This is the only version a policy sees, and it shifts by log10(k) |
| Missed collision | A collision that still happens under policy π |
| Pc_max / Pc | Severity measure, reported only and never used to define regimes |
| k | Miscalibration scale on *sigma*: reported covariance = k² × true covariance (k < 1 means overconfident, k > 1 means conservative) |
| Collision | True miss distance, after any burn, < hard-body radius, using the simulator's ground truth |
| Risk(π) | True collision rate of policy π, estimated with stratified sampling and reweighted to the population |
| Fuel(π) | Mean Δv (or Δm) per event of the population in §8 |

## 4. Policies compared

- **Baseline family (279 rules).** Maneuver at the first CDM epoch at or after cutoff t_c where Pc ≥ p*. The grid is t_c ∈ {72, 64, 56, 48, 40, 32, 24, 16, 8} h × 31 thresholds p*, evenly spaced in log from 1e-5 to 1e-2 (10 per decade).
  - The t_c set is the nine rule-based planners of Kuhl et al. (arXiv:2501.02667, Table 4). G5 uses those nine rules with p* = 1e-5. t_c = 72 h is "first alert" because the first CDM arrives at 72 h, and t_c = 24 h is the cut-off policy of Ferrara et al. (arXiv:2508.05876).
  - The grid contains p* = 1e-5 (Kuhl et al.) and p* = 1e-4 (NASA's recommended mitigation threshold, CA Handbook Rev 2, Vol. 1, PDF p. 46).
  - Thresholds above 1e-4 are included because they can give a cheaper rule at the same risk limit. A larger family makes the best baseline harder to beat, so the comparison is conservative.
- **Adaptive policy.** Backward-induction MDP. Its state is the Pc bucket, the time-to-TCA epoch, the maneuver-taken flag and the *observed* dilution bucket.
- **Ablation.** The same MDP without the dilution bucket.

## 5. Primary estimand: fuel advantage at matched risk

1. **Tuning (calibrated covariance, tuning seeds only).** The *best baseline* B* is the family member with the lowest fuel whose Risk ≤ ρ. **ρ = Risk of the reference rule R₀ (t_c = 24 h, p* = 1e-4)**: a decision 24 h before TCA, which Ferrara et al. describe as NASA's recommended procedure, combined with NASA's mitigation threshold. Sensitivity analyses: ρ from (48 h, 1e-4), because Hejduk & Snow (2019) put the commitment point near 2 days to TCA, and ρ from (24 h, 1e-5). The adaptive policy's risk-penalty weight is tuned so that its Risk ≤ Risk(B*). **[DECIDE: overall only, or in each regime separately. Proposed: in each regime, because H1 needs the risk condition in both.]** The number of tuning events is fixed so that the standard error of the log risk ratio is ≤ 0.03. Both policies are then **frozen**.
2. **Evaluation (evaluation seeds, disjoint from tuning seeds).** For each miscalibration level k and dilution regime, both frozen policies act on the same miscalibrated observed quantities. We estimate:
   - ΔF(k) = Fuel(B*) − Fuel(adaptive)
   - ΔR(k) = Risk(adaptive) − Risk(B*)
3. **Verdict per cell.** The two conditions are (a) ΔF(k) > 0 and (b) **Risk(adaptive)/Risk(B*) ≤ δ = 1.10**, tested on the log risk ratio with simultaneous 95% bands. A cell is
   - *holds* when the lower ΔF band is above 0 **and** the upper risk-ratio band is at or below 1.10;
   - *lost* when the ΔF band is wholly at or below 0 **or** the risk-ratio band is wholly above 1.10;
   - *inconclusive* otherwise, or when either policy has fewer than 30 missed collisions in the cell.

   The margin is relative because absolute risk differs by orders of magnitude between regimes. The value 1.10 is a judgement. The full risk-ratio curve is published so readers can apply their own margin.
4. **Threshold k\*** (H2) is reported per regime as two numbers: k\*₋ (below 1) and k\*₊ (above 1). Each is where the *estimated* curve first crosses ΔF = 0 or a risk ratio of 1.10, moving away from k = 1. It is reported with a bootstrap CI and the condition that failed, or as "beyond range". H2 is supported only by *lost* cells, never by inconclusive ones.

B* is selected under calibrated conditions because a real operator does not know the covariance is miscalibrated.

## 6. Secondary analyses (pre-specified, reported regardless of outcome)

- **Pareto-frontier gap.** Fuel-vs-risk frontiers of the whole baseline family against the adaptive policy swept over its risk weight, compared at Risk(B*).
- **Oracle baseline.** ΔF and ΔR against the best baseline *per cell* (a baseline that knows the miscalibration). This is a conservative comparison.
- **Dilution ablation.** The adaptive policy with and without the dilution bucket.
- **Safe-event share.** Results as a function of the share of safe events in the population.

## 7. Statistical plan

- Stratified sampling by true outcome class, with results reweighted to the population.
- Bootstrap with **simultaneous 95% bands** across all cells of the boundary map: whole events are resampled within strata, paired across policies and k, with a studentised max-statistic.
- **Episodes per cell, N.** A pilot run on pilot-only seeds measures the variance. N is then fixed so that, in the calibrated cell, (a) the half-width of the ΔF band is ≤ 1% of Fuel(B*), and (b) the half-width of the log-risk-ratio band is ≤ log(1.05), about half the margin. (a) is 1% because the largest saving over the best rule in Kuhl et al. Table 4 is about 6%, on safe encounters. (b) needs roughly 3,000 to 7,000 missed collisions per policy. N is recorded here *before* the full sweep. Other cells report the precision they achieve.
- **Rare-event estimation.** The true miss vector is drawn first and the observations follow from it. The proposal is a mixture of the population distribution (for fuel) and a distribution concentrated near the hard body (for risk). Every estimate carries its importance weights, and the effective sample size is reported for each cell.
- **Secondary risk check.** Residual true Pc after the decision is reported beside the collision rate.
- The number of unsafe dilution-regime events is reported for every cell.
- Every CI that crosses zero is flagged.

## 8. Scenario generators

- **Event population (both generators).** An event is one conjunction whose calibrated Pc at the first CDM (72 h) is at least 1e-7, which is 1/100 of the lowest baseline threshold. **[DECIDE: proposed values below. A feasibility check on them put about 16–18% of events and 63% of collisions in the diluted regime.]**

  | Quantity | Proposed value | Basis |
  |---|---|---|
  | True miss vector | Uniform over a disc in the encounter plane, radius 6 × the largest starting sigma | Design choice: no preferred miss near the origin |
  | Hard-body radius | Sum of two radii, each U(5, 10) m | Kuhl et al., Algorithm 7 |
  | Secondary sigma at 72 h, long axis | Log-uniform, 100 m to 5 km | Design choice, to be checked against Kelvins |
  | Short/long axis ratio | Log-uniform, 0.05 to 1, random orientation | Design choice, to be checked against Kelvins |
  | Primary sigma at 72 h | Log-uniform, 10 to 100 m, isotropic | Design choice, to be checked against Kelvins |

- **G-A (primary), multiplicative-update model.** CDMs every 8 h from 72 h to 8 h. The primary covariance is scaled by (1 − k_c), k_c = 0.05, at every update. The secondary is observed with p_obs = 0.5, and each observation scales its covariance by (1 − k_d), k_d ~ U(0.05, 0.3) (Kuhl et al., Eqs. 7–9 and Table 5; the factors act on the covariance, not on sigma). A log-Pc random walk is not used.
  - **Estimate errors are sequential:** e_i = e_{i+1} + N(0, Σ_i − Σ_{i+1}), where i+1 is the next, later CDM. Kuhl et al. draw each epoch independently around the truth. Nine such draws together hold several times the information the last covariance claims, which would favour waiting. The G5 replication follows their Algorithm 7 instead: independent draws, with the covariance grown backwards from TCA by (1 + k).
  - These defaults may be changed only after the Kelvins plausibility check, and any change is logged as a deviation.
- **G-B (for H3), Kalman process-noise model.** The covariance at TCA shrinks only through linear-Gaussian measurement updates, and process noise adds uncertainty that no early observation can remove (process noise is the covariance-tuning mechanism of Zaidi & Hejduk 2016). It differs from G-A in two ways: the size and direction of each shrink depend on the measurement geometry, and observation times are irregular. Estimate errors follow the same sequential rule. **[DECIDE: proposed values below.]**

  | Quantity | Proposed value | Basis |
  |---|---|---|
  | Starting covariance at TCA | Same distribution as G-A | Isolates the update mechanism |
  | Observations | Poisson, mean one per 16 h; each measures one random direction in the plane | Same mean rate as G-A |
  | Measurement variance | Mean of the two starting variances | Design choice; gives a similar median shrink to G-A |
  | Process noise | Half the starting covariance, decaying as (time to TCA)³ | Position variance from white acceleration noise grows as time³; the half is a design choice |

- **ESA Kelvins data (CC-BY-4.0)** is used only to check that generator distributions are plausible. It is never used to fit the miscalibration.

## 9. Miscalibration

- **Primary:** scalar scale k ∈ [0.5, 2] on sigma, so the covariance is multiplied by k² (k < 1 is undersized, k > 1 oversized). Zaidi & Hejduk (2016) state, without giving data, that undersized covariances are far more common in practice than oversized ones, so k < 1 is the operationally important side. Both sides are still reported.
- **Stress test:** k ∈ [0.1, 5], reported separately. Both ranges are design choices. For scale, the tuning example in Zaidi & Hejduk (2016) raised sigma by factors of 3.5, 2 and 8 (radial, in-track, cross-track), which corresponds to k of about 0.29, 0.5 and 0.13 before tuning.
- **Extensions:** mean bias and directional bias, if time allows.
- Every transformed covariance must pass a positive-definiteness check.

## 10. Maneuver model and limitations (stated in advance)

Impulsive single burn, Δm ≈ Δv × lead time, covariance unchanged after the burn. The burn is sized from the *reported* covariance, for every policy, to bring the reported Pc down to 1e-4 × 10^−1.5 ≈ 3.2e-6. That is NASA's recommended post-mitigation goal (CA Handbook Rev 2, Vol. 1, PDF p. 46). It moves the miss along one fixed encounter-plane axis, in whichever direction needs less Δv. A collision is judged on the true miss after the burn.

No claims are made about real operators or real fleets. All claims are conditional on the generator and these assumptions.

## 11. Validation gates (all must pass before the full sweep)

G1 NASA CARA 2D Pc test cases · G2 agreement with independent Pc implementations · G3 Monte Carlo vs analytic Pc within 3 SE · G4 hand-traced 3-epoch toy MDP (plus a closed-form 2-epoch anchor) · G5 replication of the Kuhl et al. baseline · G6 one-command figure regeneration.

## Deviations log

_None yet._
