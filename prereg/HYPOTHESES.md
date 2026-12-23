# Pre-registration: What Fails First When the Covariance Is Wrong?

**Status: DRAFT, not yet registered.** It becomes binding when it is tagged `prereg-v1` and posted on OSF, before the full experiment. Runs already seen are listed in §12, and their seeds are not reused. The reasons for each choice are in [decision 0006](../decisions/0006-design-review.md). Changes after registration go in the deviations log at the end, each with a reason.

## 1. Research question

When the reported covariance is wrong, what fails first: the decision to burn, or the size of the burn? And how much of the protection of an adaptive wait-or-maneuver policy does a simple tuned rule give?

The first question is answered by a measurement (§6), which leads the paper. The second is answered by the only hypothesis (§2, §5).

## 2. Hypothesis

- **H1.** When both sides are tuned to keep true risk under one cap for every k in {0.5, 0.71, 1}, the best static rule needs at most 5% more fuel than the MDP.
- Supported, refuted and inconclusive are defined in §5. Each outcome is reported in full and counts as publishable.
- Meeting the cap is a constraint, not a finding: a policy that inflates sigma by c at scale k is the same policy as the plain one at c·k.

## 3. Definitions

| Symbol | Definition |
|---|---|
| Pc | 2D probability of collision at TCA, computed from the *reported* state and covariance unless "true" is stated |
| k | Miscalibration scale on *sigma*: reported covariance = k² × true covariance (k < 1 means overconfident, k > 1 means conservative) |
| Risk(π) | Mean *true* Pc after the policy's decision (§7) |
| Fuel(π) | Mean Δv per event of the population in §8 |
| Cap | Risk at k = 1 of the reference rule R₀: t_c = 24 h, p\* = 1e-4, no inflation, burn goal 3.2e-6. Computed once per generator on separate seeds and then fixed as a number |
| s | Signed dilution coordinate, `s = log10(σ / σ_at_max_Pc)`, from the *reported* covariance |
| Regime | Diluted when s > 0 at the first CDM, robust when s ≤ 0. A descriptive breakdown only |

R₀ combines a decision 24 h before TCA, which Ferrara et al. (arXiv:2508.05876) describe as NASA's recommended procedure, with NASA's recommended mitigation threshold (CA Handbook Rev 2, Vol. 1, PDF p. 46).

## 4. Policies compared

- **Static rules.** Maneuver at the first CDM at or after cutoff t_c where Pc ≥ p\*. The grid is t_c ∈ {72, 64, 56, 48, 40, 32, 24, 16, 8} h × 31 thresholds p\*, evenly spaced in log from 1e-5 to 1e-2: 279 rules. The nine cutoffs are the rule-based planners of Kuhl et al. (arXiv:2501.02667, Table 4).
- **MDP.** Backward induction on binned states: time to TCA, Pc and burn cost. The true k is hidden from it.
- **Freedoms, the same for both sides:**
  - inflate the reported sigma by {1, 1.41, 2} before using it;
  - size burns to a Pc of {3.2e-6, 1e-5, 3e-5, 1e-4};
  - mix any two of its candidate policies at random with fixed shares. The candidates are the 279 rules at the 12 settings above, or every MDP trained at those settings while its risk weights are searched.
- **MDP grid.** It is refined, on tuning seeds at k = 1, until doubling the Pc bins, the burn-cost bins or the training events each changes fuel at the cap by less than 1%. The convergence table is published.
- **Ablation, at k = 1 only.** The MDP with a dilution bucket added to its state.

## 5. Test of H1

1. **Tuning (tuning seeds).** Each side takes the candidate or mixture with the least fuel, averaged over k ∈ {0.5, 0.71, 1}, whose risk is at or below the cap at each of the three k. The MDP trains on events with k drawn equally from the three values. It has one non-negative risk weight per k, and a k whose cap does not bind gets weight zero. One weight shared by all k would spend its fuel at the wrong k and favour the rule.
2. **Evaluation (fresh seeds).** Q = Fuel(rule) / Fuel(MDP), each averaged over the three k. At least 10 pairs of tuning and evaluation seeds, tuned again in each pair. The interval is a two-sided 95% t interval on log Q over the pairs.
3. **Valid** only if, for each side and each k, the upper bound of a one-sided 95% t interval for risk is at most 1.10 times the cap. If not, H1 is reported as not tested.
4. **Verdict.**
   - *Supported:* the upper bound of Q is at most 1.05 in both G-A and G-B.
   - *Refuted:* the lower bound of Q is above 1.05 in G-A or in G-B.
   - *Inconclusive:* otherwise.

   No correction for two generators is needed: support needs both, and each wrong refutation has a chance of at most 2.5%.
5. **Why 5%.** The largest fuel saving of any planner over the best rule in Kuhl et al. Table 4 is about 6%, on safe encounters. A gap of 5% or less therefore means that the tuned rule gives up less than the best published saving. It is a judgement. With the precision of §7, a true Q up to about 1.03 can be supported and one from about 1.07 can be refuted. The measured Q and its interval are published, so readers can apply their own margin.

## 6. Main measurement: decision error against burn-size error

No hypothesis is attached. Three policies are used: R₀, the best rule and the MDP, the last two tuned at k = 1 to the cap with the freedoms of §4, then **frozen**.

- **R(d, b)** is the risk when the decision uses covariance d and the burn size uses covariance b, each reported (r) or true (t, meaning k = 1). The policy's own inflation applies to both. If the decision says burn but the size comes out as zero, it counts as no burn and monitoring continues.
- **Two orders.** Decision first: R(r,t) − R(t,t), then sizing R(r,r) − R(r,t). Sizing first: R(t,r) − R(t,t), then decision R(r,r) − R(t,r).
- **Shares.** The decision share is the mean of its two values, and so is the sizing share. They add up to R(r,r) − R(t,t). All four risks and the interaction are published. The same split is reported for fuel.
- **Headline cells.** Risk in G-A at k = 0.5 and k = 0.71 on both axes, for the three policies: six cells. "Burn size fails first" is claimed in a cell only if sizing adds more risk than the decision in *both* orders, and the reverse for the decision. Each difference is judged with a t interval over the seed pairs, simultaneous over the six cells (Bonferroni, 95%). Otherwise the cell is reported as "no clear order".

Everything below is descriptive, with unadjusted 95% intervals:

- the split at k ∈ {1.41, 2} on both axes, at k ∈ {0.5, 2} on the long axis only, and at k ∈ {0.5, 2} on the short axis only;
- Risk/cap for each policy and k, reported before any fuel comparison. Fuel is in cm/s, with the share of the 1% most expensive events;
- a breakdown by regime;
- the headline cells and Q at k = 1 with a fixed hard-body radius of 5.6 m, the Kelvins median.

## 7. Statistical plan

- **Risk estimate.** Risk is the mean *true* Pc after the decision, computed with the exact Pc and the true covariance. This is the expected collision rate given the data, with less noise than counting collisions. Counted collisions are a check and must agree within 3 standard errors.
- **Pairing.** Both sides, and all k, use the same events within a seed pair.
- **Events per seed, N.** A pilot at k = 1 on pilot-only seeds fixes N so that (a) the 95% interval of Q has a half-width of at most 2%, and (b) each policy's risk has a standard error of at most 3% over the seed pairs. N and the cap are recorded here *before* the full experiment.
- Seed pairs are independent, so the intervals include tuning noise.

## 8. Scenario generators

- **Event population (both generators).** An event is one conjunction whose calibrated Pc at the first CDM (72 h) is at least 1e-7, which is 1/100 of the lowest rule threshold. Covariances are drawn from the distributions below, which describe events *passing* that floor. Given the covariance, the estimated miss at 72 h is uniform over the region where Pc ≥ 1e-7. Later estimates follow m(i+1) = m(i) + N(0, Σ(i) − Σ(i+1)), and the true miss is the last estimate plus N(0, Σ(last)).

  | Quantity | Value | Basis |
  |---|---|---|
  | Hard-body radius | Sum of two radii, each U(5, 10) m | Kuhl et al., Algorithm 7 |
  | Secondary sigma at 72 h, long axis | Log-uniform, 370 m to 75 km | Set from Kelvins (5th to 95th percentile) |
  | Short/long axis ratio | Log-uniform, 0.0017 to 0.19 | Set from Kelvins (5th to 95th percentile) |
  | Long axis and ratio together | Drawn jointly: normal copula with correlation −0.66 | Gives the Kelvins rank correlation of −0.64 |
  | Orientation | Long axis along the burn axis of §10 | Kelvins: 0.33° between them (median), 4.9° (95th percentile) |
  | Primary sigma at 72 h | Log-uniform, 5 to 48 m, isotropic | Set from Kelvins (5th to 95th percentile) |

- **G-A (primary), multiplicative-update model.** CDMs every 8 h from 72 h to 8 h. The primary covariance is scaled by (1 − k_c), k_c = 0.05, at every update. The secondary is observed with p_obs = 0.5, and each observation scales its covariance by (1 − k_d)^4.5, k_d ~ U(0.05, 0.3). The form is that of Kuhl et al. (Eqs. 7–9 and Table 5; the factors act on the covariance, not on sigma). The power 4.5 is ours: it matches the median shrink from 72 h to 8 h to Kelvins (0.61 decades of sigma, against 0.16 with the published factors). A log-Pc random walk is not used.
  - **Estimate errors are sequential:** the errors behind the population rule above satisfy e(i) = e(i+1) + N(0, Σ(i) − Σ(i+1)), where i+1 is the next, later CDM. Kuhl et al. draw each epoch independently around the truth. Nine such draws together hold several times the information the last covariance claims, which would favour waiting. The G5 replication follows their Algorithm 7 instead: independent draws, with the covariance grown backwards from TCA by (1 + k).
  - The G5 replication keeps the published factors, without the power.
- **G-B (H1 only), Kalman process-noise model.** The covariance at TCA shrinks only through linear-Gaussian measurement updates, and process noise adds uncertainty that no early observation can remove (process noise is the covariance-tuning mechanism of Zaidi & Hejduk 2016). It differs from G-A in two ways: the size and direction of each shrink depend on the measurement geometry, and observation times are irregular. Estimate errors follow the same sequential rule. G-A and G-B share one population and a similar median shrink, so agreement between them shows robustness to the update mechanism only, not independence in general.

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
  - *Added after that check:* the joint draw and the orientation in the first table. Both describe the starting covariance and come from the same sample. No policy has been run with the joint draw.
  - Reported covariances may themselves be miscalibrated, so this checks plausibility, not truth.

## 9. Miscalibration

- A scale k on sigma, constant over an event. On both axes: k ∈ {0.5, 0.71, 1, 1.41, 2}. On one axis only: k ∈ {0.5, 2}.
- **Why this range.** H1 uses k ≤ 1 because Zaidi & Hejduk (2016) state that undersized covariances are far more common in practice.
  - *Measured.* [Reihs et al. (2017)](https://conference.sdo.esoc.esa.int/proceedings/sdc7/paper/449/SDC7-paper449.pdf) compared the CDM covariances of four ESA satellites with their operational orbits. Sigma needed factors of about 1.25 to 1.9 (radial) and 1.45 to 1.7 (along-track), which is k of about 0.53 to 0.80.
  - *Used in practice.* The scaled-Pc method [typically searches factors of 0.25 to 4 on sigma](https://www.eusst.eu/sites/default/files/documents/ICSSA-22_CONAN.pdf). NASA CARA calls the wider range of 0.2 to 5 [unrealistically large for nearly all cases](https://ntrs.nasa.gov/api/citations/20160001874/downloads/20160001874.pdf).
- **Limits of that evidence.** The four satellites are well tracked. Debris, which dominates the combined covariance, may be worse. The same paper found different factors per axis, so the one-axis cases are included. The k grid is a design choice and not a distribution of real errors.
- Not covered: bias in the mean, and errors that change during an event.
- Every transformed covariance must pass a positive-definiteness check.

## 10. Maneuver model and limitations (stated in advance)

Impulsive single burn, Δm ≈ Δv × lead time, covariance unchanged after the burn. The burn is sized from the *reported* covariance, for every policy, to bring the reported Pc down to the policy's burn goal (§4). The lowest goal, 1e-4 × 10^−1.5 ≈ 3.2e-6, is NASA's recommended post-mitigation goal (CA Handbook Rev 2, Vol. 1, PDF p. 46). The burn moves the miss along one encounter-plane axis, the secondary's long axis, in whichever direction needs less Δv. The factor between Δv × lead time and Δm is set to 1, so ratios of fuel are meaningful and values in cm/s are indicative. No policy may maneuver when the reported Pc is already at or below that goal. A collision is judged on the true miss after the burn.

No claims are made about real operators or real fleets. All claims are conditional on the generator and these assumptions.

## 11. Validation gates (all must pass before the full experiment)

G1 NASA CARA 2D Pc test cases · G2 agreement with independent Pc implementations · G3 Monte Carlo vs analytic Pc within 3 SE · G4 hand-traced 3-epoch toy MDP (plus a closed-form 2-epoch anchor) · G5 replication of the Kuhl et al. baseline · G6 one-command figure regeneration.

## 12. Seen before registration

- Feasibility runs of earlier designs: [decision 0005](../decisions/0005-feasibility-revisions.md), `scripts/feasibility.py`.
- Design-review runs: [decision 0006](../decisions/0006-design-review.md), section 3, `scripts/design_review.py`. They matter for this design:
  - *H1 at k = 1 only.* With sigma ×1.41 and a burn goal of 3e-5 on both sides, two mixed rules and the MDP used almost the same fuel. This makes support for H1 likely at k = 1. Nothing is known for tuning over several k: **no such MDP has been run.**
  - *Main measurement.* The best rule was run at other k with burns sized from the reported and from the true covariance. The closed form P(Gk²/P)^(k²) for the risk left after a burn was also known. So a large share for burn size at k = 0.5 is expected for the rule. No split has been computed for the MDP.
- Kelvins input checks: [`validation/kelvins_plausibility.md`](../validation/kelvins_plausibility.md).

## Deviations log

_None yet._
