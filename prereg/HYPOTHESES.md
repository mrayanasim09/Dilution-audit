# Pre-registration: Calibration-Robustness of Collision-Avoidance Decisions

> **Do not register this version.** A review found that the burn direction in §8 is wrong and that H2 is already decided by the feasibility runs. A replacement is proposed in [decision 0006](../decisions/0006-design-review.md) and is not yet accepted. The text below is unchanged.

**Status: DRAFT, not yet registered.** It becomes binding when it is tagged `prereg-v1` and posted on OSF, before any full parameter sweep. Feasibility runs were seen before registration: on the first proposed population, which informed H1, H2, §5 and §8, and once on the final values of §8, after which nothing was changed. They are summarised in [decision 0005](../decisions/0005-feasibility-revisions.md); their seeds are not reused. Changes after registration are listed in the deviations log at the end, each with a reason.

## 1. Research question

When does an adaptive wait-or-maneuver policy lose its fuel advantage over the best cutoff-rule baseline if the tracking covariance is miscalibrated? How does the answer depend on the probability-dilution regime?

## 2. Hypotheses

- **H1.** Under a calibrated covariance (k = 1), the relative fuel saving S = 1 − Fuel(adaptive)/Fuel(B*) differs between the diluted and robust regimes by more than 3 percentage points, in either direction, and the risk condition of §5.3 holds in each regime. A 95% band for the difference that lies wholly within ±3 points is reported as "no meaningful difference"; anything else is inconclusive. The margin is half the ~6% saving in Kuhl et al. Table 4, and was set after feasibility runs.
- **H2.** For at least one k in the primary range [0.5, 2] and one regime, the advantage is *lost* (§5.3). If every cell *holds*, H2 is rejected.
- **H3.** The H1 and H2 verdicts are the same under two covariance-update models that share one event population. Policies are re-tuned within each.
- **Null results.** A null result for any hypothesis is reported in full and counts as a publishable outcome.

## 3. Definitions

| Symbol | Definition |
|---|---|
| Pc | 2D probability of collision at TCA, computed from *observed* state and covariance |
| s | Signed dilution coordinate, `s = log10(σ / σ_at_max_Pc)` |
| Regime | Diluted when s > 0, robust when s ≤ 0. Fixed once per event, before any decision: s is computed at the first CDM from the *estimated* miss and the *true* (unscaled) covariance, and does not change with k. An estimated miss inside the hard-body radius counts as diluted |
| Policy's dilution bucket | The same coordinate computed from the *reported* covariance. This is the only version a policy sees, and it shifts by log10(k) |
| Pc_max / Pc | Severity measure, reported only and never used to define regimes |
| k | Miscalibration scale on *sigma*: reported covariance = k² × true covariance (k < 1 means overconfident, k > 1 means conservative) |
| Collision | True miss distance, after any burn, < hard-body radius, using the simulator's ground truth |
| Risk(π) | True collision rate of policy π, estimated as in §7 |
| Fuel(π) | Mean Δv per event of the population in §8 |

## 4. Policies compared

- **Baseline family (279 rules).** Maneuver at the first CDM epoch at or after cutoff t_c where Pc ≥ p*. The grid is t_c ∈ {72, 64, 56, 48, 40, 32, 24, 16, 8} h × 31 thresholds p*, evenly spaced in log from 1e-5 to 1e-2 (10 per decade).
  - The t_c set is the nine rule-based planners of Kuhl et al. (arXiv:2501.02667, Table 4). G5 uses those nine rules with p* = 1e-5. t_c = 72 h is "first alert" because the first CDM arrives at 72 h, and t_c = 24 h is the cut-off policy of Ferrara et al. (arXiv:2508.05876).
  - The grid contains p* = 1e-5 (Kuhl et al.) and p* = 1e-4 (NASA's recommended mitigation threshold, CA Handbook Rev 2, Vol. 1, PDF p. 46).
  - Thresholds above 1e-4 are included because they can give a cheaper rule at the same risk limit. A larger family makes the best baseline harder to beat, so the comparison is conservative.
- **Adaptive policy.** Backward-induction MDP. Its state is the Pc bucket, the time-to-TCA epoch, the maneuver-taken flag and the *observed* dilution bucket. The state also holds the regime label from the first reported CDM, which selects the risk weight (§5.1).
- **Ablation.** The same MDP without the dilution bucket. It keeps the regime label only to select the risk weight, so it is a time-varying Pc threshold.

## 5. Primary estimand: fuel advantage at matched risk

1. **Tuning (calibrated covariance, tuning seeds only).** The *best baseline* B* is the family member with the lowest fuel whose Risk ≤ ρ. **ρ = Risk of the reference rule R₀ (t_c = 24 h, p* = 1e-4)**: a decision 24 h before TCA, which Ferrara et al. describe as NASA's recommended procedure, combined with NASA's mitigation threshold. Sensitivity analyses: ρ from (48 h, 1e-4), because Hejduk & Snow (2019) put the commitment point near 2 days to TCA, and ρ from (24 h, 1e-5). The adaptive policy has one risk weight per regime label. Bisection gives two neighbouring weights whose tuning risks bracket B*'s in that regime. Reported fuel and risk are the fixed weighted average of the two policies' results that equals B*'s tuning risk. The number of tuning events is fixed so that the standard error of the log risk ratio is ≤ 0.005 in each regime. The averaging weight is frozen with the policies. Both policies are then **frozen**.
2. **Evaluation (evaluation seeds, disjoint from tuning seeds).** For each miscalibration level k and dilution regime, both frozen policies act on the same miscalibrated observed quantities. We estimate:
   - ΔF(k) = Fuel(B*) − Fuel(adaptive)
   - S(k) = 1 − Fuel(adaptive)/Fuel(B*)
   - ΔR(k) = Risk(adaptive) − Risk(B*)
   - **Co-primary, without a hypothesis:** Risk(π, k)/Risk(π, 1) for each policy and regime, because miscalibration can hurt both policies together while their difference barely moves.

   The grid is k ∈ {0.5, 0.71, 1, 1.41, 2}, and {0.1, 0.2, 3, 5} for the stress test.
3. **Verdict per cell.** The two conditions are (a) ΔF(k) > 0 and (b) **Risk(adaptive)/Risk(B*) ≤ δ = 1.10**, tested on the log risk ratio with simultaneous 95% bands. A cell is
   - *holds* when the lower ΔF band is above 0 **and** the upper risk-ratio band is at or below 1.10;
   - *lost* when the ΔF band is wholly at or below 0 **or** the risk-ratio band is wholly above 1.10;
   - *inconclusive* otherwise, or when either policy's risk has a relative standard error above 10%.

   The margin is relative because absolute risk differs by orders of magnitude between regimes. The value 1.10 is a judgement. The full risk-ratio curve is published so readers can apply their own margin.
4. **Threshold k\*** is reported per regime as two numbers: k\*₋ (below 1) and k\*₊ (above 1). Each is where the *estimated* curve first crosses ΔF = 0 or a risk ratio of 1.10, moving away from k = 1. It is reported with a bootstrap CI and the condition that failed, or as "beyond range". It describes the curve; H2 itself is decided by the *lost* cells.

B* is selected under calibrated conditions because a real operator does not know the covariance is miscalibrated.

## 6. Secondary analyses (pre-specified, reported regardless of outcome)

- **Pareto-frontier gap.** Fuel-vs-risk frontiers of the whole baseline family against the adaptive policy swept over its risk weight, compared at Risk(B*).
- **Oracle baseline.** ΔF and ΔR against the best baseline *per cell* (a baseline that knows the miscalibration). This is a conservative comparison.
- **Dilution ablation.** The adaptive policy with and without the dilution bucket.
- **Covariance size.** S and the risk ratio by secondary long-axis sigma at 72 h (< 1 km, 1–10 km, > 10 km), with risk re-matched to B* within each band. Same verdict rules, no bearing on H1–H3. In feasibility runs most of the saving came from the largest band, so the overall saving depends on the population.
- **Burns sized from the true covariance**, to separate decision errors from burn-sizing errors.

## 7. Statistical plan

- **Risk estimate.** Risk is the mean *true* Pc after the decision, computed with the exact Pc and the true covariance. This is the expected collision rate given the data, with less noise than counting collisions. Counted collisions are a check and must agree within 3 standard errors.
- Bootstrap with **simultaneous 95% bands** across all cells of the boundary map: whole events are resampled, paired across policies and k, with a studentised max-statistic. Tuning and evaluation are repeated over at least 10 seed pairs, and the bands include tuning noise.
- **Events per cell, N.** A pilot run on pilot-only seeds measures the variance. N is then fixed so that, in the calibrated cell, (a) the half-width of the ΔF band is ≤ 1% of Fuel(B*), because the largest saving over the best rule in Kuhl et al. Table 4 is about 6%, on safe encounters; (b) the half-width of the log-risk-ratio band is ≤ log(1.05), about half the margin; and (c) the half-width for S(diluted) − S(robust) is ≤ 1 percentage point. N is recorded here *before* the full sweep. Other cells report the precision they achieve.
- Every CI that crosses zero is flagged.

## 8. Scenario generators

- **Event population (both generators).** An event is one conjunction whose calibrated Pc at the first CDM (72 h) is at least 1e-7, which is 1/100 of the lowest baseline threshold. Covariances are drawn from the distributions below, which describe events *passing* that floor. Given the covariance, the estimated miss at 72 h is uniform over the region where Pc ≥ 1e-7. Later estimates follow m(i+1) = m(i) + N(0, Σ(i) − Σ(i+1)), and the true miss is the last estimate plus N(0, Σ(last)).

  | Quantity | Value | Basis |
  |---|---|---|
  | Hard-body radius | Sum of two radii, each U(5, 10) m | Kuhl et al., Algorithm 7 |
  | Secondary sigma at 72 h, long axis | Log-uniform, 370 m to 75 km | Set from Kelvins (5th to 95th percentile) |
  | Short/long axis ratio | Log-uniform, 0.0017 to 0.19, random orientation | Set from Kelvins (5th to 95th percentile) |
  | Primary sigma at 72 h | Log-uniform, 5 to 48 m, isotropic | Set from Kelvins (5th to 95th percentile) |

- **G-A (primary), multiplicative-update model.** CDMs every 8 h from 72 h to 8 h. The primary covariance is scaled by (1 − k_c), k_c = 0.05, at every update. The secondary is observed with p_obs = 0.5, and each observation scales its covariance by (1 − k_d)^4.5, k_d ~ U(0.05, 0.3). The form is that of Kuhl et al. (Eqs. 7–9 and Table 5; the factors act on the covariance, not on sigma). The power 4.5 is ours: it matches the median shrink from 72 h to 8 h to Kelvins (0.61 decades of sigma, against 0.16 with the published factors). A log-Pc random walk is not used.
  - **Estimate errors are sequential:** the errors behind the population rule above satisfy e(i) = e(i+1) + N(0, Σ(i) − Σ(i+1)), where i+1 is the next, later CDM. Kuhl et al. draw each epoch independently around the truth. Nine such draws together hold several times the information the last covariance claims, which would favour waiting. The G5 replication follows their Algorithm 7 instead: independent draws, with the covariance grown backwards from TCA by (1 + k).
  - The G5 replication keeps the published factors, without the power.
- **G-B (for H3), Kalman process-noise model.** The covariance at TCA shrinks only through linear-Gaussian measurement updates, and process noise adds uncertainty that no early observation can remove (process noise is the covariance-tuning mechanism of Zaidi & Hejduk 2016). It differs from G-A in two ways: the size and direction of each shrink depend on the measurement geometry, and observation times are irregular. Estimate errors follow the same sequential rule. G-A and G-B share one population and a similar median shrink, so H3 tests the update mechanism only, not independence in general.

  | Quantity | Value | Basis |
  |---|---|---|
  | Starting covariance at TCA | Same distribution as G-A | Isolates the update mechanism |
  | Observations | Poisson, mean one per 16 h; each measures one random direction, in units of the starting covariance | Same mean rate as G-A. The orbital motion that stretches the covariance stretches the measurement errors too |
  | Measurement variance | 0.02, in the same units | Matches the Kelvins median shrink |
  | Process noise | Half the starting covariance, decaying as (time to TCA)³ | Position variance from white acceleration noise grows as time³; the half is a design choice |

- **ESA Kelvins check (CC-BY-4.0), before registration.** It uses inputs only: no policy is run on Kelvins data, and it is never used for k.
  - *Sample:* the training file. For each event, the CDM nearest 72 h (64–80 h) with reported Pc ≥ 1e-7, and the last CDM at ≤ 16 h. Both covariances are projected onto the encounter plane. The projection is accepted if the recomputed Mahalanobis distance is within 5% of the dataset's own column for 90% of events. The log shrink is scaled to 64 h.
  - *Pass if* the medians of the secondary long axis, the axis ratio and the primary sigma are within a factor of 2 of the values first proposed (100 m to 5 km, 0.05 to 1, 10 to 100 m); the median combined shrink is within ±0.1 decade of G-A's; and the median of d²/(d² + 2 ln(Pc/1e-7)), which is 0.5 for a uniform miss, is between 0.35 and 0.65.
  - *If it fails,* Kelvins sets the failed inputs once: each failed range becomes log-uniform between the 5th and 95th Kelvins percentiles, and a failed shrink is matched to the Kelvins median in G-A and G-B. This rule was fixed before the data was downloaded.
  - *Result (2026-12-24):* the projection and the uniform-miss test passed. The three covariance inputs and the shrink failed, so Kelvins set them, before any policy was run on the new values. See [`validation/kelvins_plausibility.md`](../validation/kelvins_plausibility.md).
  - Reported covariances may themselves be miscalibrated, so this checks plausibility, not truth.

## 9. Miscalibration

- **Primary:** scalar scale k ∈ [0.5, 2] on sigma, so the covariance is multiplied by k² (k < 1 is undersized, k > 1 oversized). Zaidi & Hejduk (2016) state, without giving data, that undersized covariances are far more common in practice than oversized ones, so k < 1 is the operationally important side. Both sides are still reported.
- **Stress test:** k ∈ [0.1, 5], reported separately. Both ranges are design choices. For scale, the tuning example in Zaidi & Hejduk (2016) raised sigma by factors of 3.5, 2 and 8 (radial, in-track, cross-track), which corresponds to k of about 0.29, 0.5 and 0.13 before tuning.
- **Not in this registration:** mean bias and directional bias.
- Every transformed covariance must pass a positive-definiteness check.

## 10. Maneuver model and limitations (stated in advance)

Impulsive single burn, Δm ≈ Δv × lead time, covariance unchanged after the burn. The burn is sized from the *reported* covariance, for every policy, to bring the reported Pc down to 1e-4 × 10^−1.5 ≈ 3.2e-6. That is NASA's recommended post-mitigation goal (CA Handbook Rev 2, Vol. 1, PDF p. 46). It moves the miss along one fixed encounter-plane axis, in whichever direction needs less Δv. No policy may maneuver when the reported Pc is already at or below that goal. A collision is judged on the true miss after the burn.

No claims are made about real operators or real fleets. All claims are conditional on the generator and these assumptions.

## 11. Validation gates (all must pass before the full sweep)

G1 NASA CARA 2D Pc test cases · G2 agreement with independent Pc implementations · G3 Monte Carlo vs analytic Pc within 3 SE · G4 hand-traced 3-epoch toy MDP (plus a closed-form 2-epoch anchor) · G5 replication of the Kuhl et al. baseline · G6 one-command figure regeneration.

## Deviations log

_None yet._
