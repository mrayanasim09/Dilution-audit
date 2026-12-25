# Pre-registration: Which Error Adds More Risk When the Covariance Is Wrong, the Decision or the Burn Size?

**Status: FINAL, 2026-12-24.** This is the version for registration on OSF. It is binding from the date of that registration, which comes before the full experiment. The registered version is tagged `prereg-v1`. Runs already seen are listed in §12, and their seeds are not reused. The reasons for each choice are in [decision 0006](../decisions/0006-design-review.md). Changes after registration go in the deviations log at the end, each with a reason. Values that can only be known after registration (the MDP grid, N and the cap) are added as a dated update on OSF and tagged `prereg-v1.1`, before any evaluation seed is run.

## 1. Research question

When the reported covariance is wrong, which error adds more risk: the wrong decision to burn, or the wrong size of the burn? And how much of the protection of an adaptive wait-or-maneuver policy does a simple tuned rule give?

The first question is answered by a measurement (§6), which leads the paper. The second is answered by the only hypothesis (§2, §5).

## 2. Hypothesis

- **H1.** When both sides are tuned to keep true risk under one cap for every k in {0.5, 0.71, 1}, the best static rule needs at most 5% more fuel than the MDP.
- Supported, refuted, inconclusive and not tested are defined in §5. Each outcome is reported in full and counts as publishable.
- Meeting the cap is a constraint, not a finding: a policy that inflates sigma by c at scale k is the same policy as the plain one at c·k.

## 3. Definitions

| Symbol | Definition |
|---|---|
| Pc | 2D probability of collision at TCA, computed from the *reported* state and covariance unless "true" is stated |
| k | Miscalibration scale on *sigma*: reported covariance = k² × true covariance (k < 1 means overconfident, k > 1 means conservative) |
| Risk(π) | Mean *true* Pc after the policy's decision (§7), weighted and counted per event as in §8 |
| Fuel(π) | Mean Δv, weighted and counted per event as in §8 |
| Cap | Risk at k = 1 of the reference rule R₀: t_c = 24 h, p\* = 1e-4, no inflation, burn goal 3.2e-6. Computed once per generator on separate seeds and then fixed as a number |
| s | Signed dilution coordinate, `s = log10(σ / σ_at_max_Pc)`, from the *reported* covariance |
| Regime | Diluted when s > 0 at the first CDM, robust when s ≤ 0. A descriptive breakdown only. Because s comes from the reported covariance, k can move an event to the other regime, so the breakdown is also given with the regime fixed at its k = 1 value |

R₀ combines a decision 24 h before TCA, which Ferrara et al. (arXiv:2508.05876) describe as NASA's recommended procedure, with NASA's recommended mitigation threshold (CA Handbook Rev 2, Vol. 1, PDF p. 46). In Ferrara et al. the countdown to that decision starts only once Pc exceeds a threshold. R₀ is consistent with this: it does nothing while Pc is below 1e-4.

## 4. Policies compared

- **Static rules.** Maneuver at the first CDM at or after cutoff t_c where Pc ≥ p\*. The grid is t_c ∈ {72, 64, 56, 48, 40, 32, 24, 16, 8} h × 31 thresholds p\*, evenly spaced in log from 1e-5 to 1e-2: 279 rules. The nine cutoffs are the rule-based planners of Kuhl et al. (arXiv:2501.02667, Table 4).
- **MDP.** Backward induction on binned states. There are two versions: time to TCA, Pc and burn cost; and the same with a dilution bucket (bins of s) added. The dilution version matters when k is unknown, because the same Pc means different things on the two sides of the dilution peak. The true k is hidden from both. Both decide from the current CDM only (no memory), so neither estimates k from how far the miss moves between CDMs. A bin is used only if its training events count like at least 200 equal ones, (Σw)²/Σw² ≥ 200 with the weights w of §8. Otherwise the decision of the bin with the same time and Pc is used, and if that one is also too thin, burn when Pc ≥ 1e-4. Pc is here the Pc that the policy uses, after its own inflation.
- **Freedoms, the same for both sides:**
  - inflate the reported sigma by {1, 1.41, 2, 2.83, 4} before using it;
  - size burns to a Pc of {3.2e-6, 1e-5, 3e-5, 1e-4};
  - mix any two of its candidate policies at random with fixed shares. The candidates are the 279 rules at the 20 settings above, or every MDP trained in the search of §5 at those settings.
- **MDP grid.** It is refined, on tuning seeds at k = 1, until doubling the Pc bins, the burn-cost bins, the dilution buckets or the training events each changes fuel at the cap by less than 1%, for at most three rounds. Any gain that is left is published. The MDPs of H1 are checked separately (§5, step 2). Both convergence tables are published.
- **Ablation.** Fuel at the cap with each MDP version alone, at k = 1 and for H1. Descriptive.

## 5. Test of H1

1. **Tuning (tuning seeds).** Each side takes the candidate or mixture with the least fuel, averaged over k ∈ {0.5, 0.71, 1}, whose risk is at or below the cap at each of the three k. If none does, the one with the lowest largest risk over the three k is used, and the number of such pairs is reported. Each training event gets one k, drawn at random with equal chances from the three values, so every event is used and counted once. It has one non-negative risk weight per k, because one weight shared by all k would spend its fuel at the wrong k and favour the rule.
   - *Search for the MDP's weights, fixed in advance.* The total weight is split over the three k in thirds, which gives 10 splits, including all of it on one k. For each of the 2 MDP versions, 20 settings and 10 splits, the total is searched by bisection on its base-10 logarithm, from 1 to 11 (fuel as displacement in m per hour of lead time), in 13 steps, towards a largest risk equal to the cap. With the two end points this is 15 trained MDPs per split and 6,000 per seed pair, or more if step 2 adopts a finer split of the weights. All of them are candidates, and no others are added.
2. **Convergence of the H1 MDP.** After registration and before the pilot (§7), the search is repeated in both G-A and G-B, on the tuning seeds of the first pilot pair, with the Pc bins, the burn-cost bins, the dilution buckets, the training events and the split of the weights (sixths instead of thirds) each doubled in turn. If a doubling lowers the fuel at the cap by 1% or more in either generator, it is adopted for both and for all pairs, and the check is repeated. It stops after three rounds. If a doubling still gains 1% or more in the third round, the finest grid is used and the remaining gain is published next to the verdict. Only MDP fuel is looked at here, never the fuel of a rule. The rule is searched exhaustively and needs no such check.
3. **Evaluation (fresh seeds).** Exactly 10 pairs of tuning and evaluation seeds, tuned again in each pair. No pairs are added after a result is seen.
   - *Fuel at equal risk.* On the evaluation events, each side's fuel is moved to the cap along the straight line through its own two mixed candidates, so that its largest risk over the three k equals the cap. The line may be extended beyond the two candidates. If two points on the line meet the cap, the one nearer to the chosen mixture is used. If none does, the point with the lowest largest risk is used, and the number of such pairs is reported. A side whose best choice is a single candidate is not moved.
   - Q = Fuel(rule) / Fuel(MDP), each at equal risk and averaged over the three k. The interval is a two-sided 95% t interval on log Q over the 10 pairs. Q without the move is published next to it.
   - *Why.* A side that lands slightly above the cap looks cheaper than it is. In a test with rules only, 6% more risk lowered fuel by about 3%, which is more than half the margin. The move removed that difference (§12).
   - *Valid* only if, for each side and each k, the upper bound of a one-sided 95% t interval for risk *before the move* is at most 1.10 times the cap, in both generators, and if in every pair of the main run each side has a candidate or mixture that met the cap in tuning. If not, H1 is reported as not tested, whatever Q is.
4. **Verdict.**
   - *Supported:* the upper bound of Q is at most 1.05 in both G-A and G-B.
   - *Refuted:* the lower bound of Q is above 1.05 in G-A or in G-B.
   - *Inconclusive:* otherwise.

   If the true Q is exactly 1.05, a wrong refutation has a chance of at most 2.5% per generator, so at most about 5% in total. Wrong support needs both generators and has a chance of at most 2.5%.
5. **What the test can show.** The first number in each cell holds if the half-width of the interval of Q is only just the 2% target of §7. The second holds at 1.4%, the usual width when that target sets N, because §7 doubles N. The same true Q is assumed in both generators (`scripts/plan_numbers.py`).

   | True Q | Supported | Refuted | Inconclusive |
   |---|---|---|---|
   | 1.00 | 99% / 100% | 0% / 0% | 1% / 0% |
   | 1.01 | 93% / 100% | 0% / 0% | 7% / 0% |
   | 1.02 | 66% / 96% | 0% / 0% | 34% / 4% |
   | 1.03 | 22% / 58% | 0% / 0% | 78% / 42% |
   | 1.04 | 2% / 7% | 0% / 0% | 97% / 93% |
   | 1.05 | 0% / 0% | 5% / 5% | 95% / 95% |
   | 1.06 | 0% / 0% | 28% / 45% | 72% / 55% |
   | 1.07 | 0% / 0% | 71% / 93% | 29% / 7% |
   | 1.08 | 0% / 0% | 96% / 100% | 4% / 0% |

   So a true Q of about 1.04 to 1.06 will most likely end as inconclusive, and at the 2% target also 1.03.
6. **Why 5%.** It is a judgement about what matters in practice. In Kuhl et al. (Table 4, safe encounters), deciding at 56 h instead of 72 h costs the rule 5.1% more fuel (0.01166 against 0.01109), at nearly the same success rate (0.999 against 1.0). A gap of 5% is therefore about as large as the cost of deciding 16 hours later. The largest saving of a planner in that table, 6%, is *not* used as a reason: that planner has a success rate of 0.982, so it does not save fuel at equal safety. The planner with a rate of 0.999 saves 1.3%. The measured Q and its interval are published, so readers can apply their own margin.
7. **What a verdict covers.** H1 compares tuned rules with *this class of MDP* (§4). A policy with memory could learn k during an event: from the moves between CDMs alone, k = 0.5 can be told from k = 1 correctly in 95% of G-A events and 76% of G-B events by 24 h before TCA (`scripts/plan_numbers.py`). Such a policy could do better, so support for H1 does not mean that no adaptive policy can beat a rule.

## 6. Main measurement: decision error against burn-size error

No hypothesis is attached, and part of the answer has already been seen: for one fixed rule that differs from R₀ only in its cutoff (40 h instead of 24 h), burn size made up 86 to 96% of the added risk at k = 0.5 and 0.71 (§12). So a large share for burn size is expected for the rules. Earlier test runs also showed, for a tuned rule, the risk with burns sized from the reported and from the true covariance. The risk and fuel of MDPs tuned at k = 1 were also seen at other k (§12). What has not been seen is any split for the MDP, the full split for the final R₀ and best rule, and whether it survives a second burn.

Three policies are used: R₀, the best rule and the MDP, the last two tuned at k = 1 to the cap with the freedoms of §4, then **frozen**. The MDP is trained only on events with k = 1. Its search is that of §5 without the splits: one weight, searched towards the cap at k = 1, for each of the 2 versions and 20 settings (600 trained MDPs per seed pair). If no candidate meets the cap at k = 1, the one with the lowest risk is used and this is reported.

- **R(d, b)** is the risk when the decision uses covariance d and the burn size uses covariance b, each reported (r) or true (t, meaning k = 1). Everything used to decide comes from d: Pc, the burn cost and the dilution bucket in the MDP's state, and the check that a burn is needed (§10). Only the burn that is carried out, and so its fuel, comes from b. The policy's own inflation applies to both. If the decision says burn but the size comes out as zero, it counts as no burn and monitoring continues.
- **Two orders.** Decision first: R(r,t) − R(t,t), then sizing R(r,r) − R(r,t). Sizing first: R(t,r) − R(t,t), then decision R(r,r) − R(t,r).
- **Shares.** The decision share is the mean of its two values, and so is the sizing share. They add up to R(r,r) − R(t,t). In percent, a share is this mean over both orders, averaged over the 10 seed pairs and divided by the mean added risk over the 10 seed pairs. It is a single value without an interval and is given for the headline cells only, because the added risk can be close to 0 elsewhere. The intervals belong to the parts themselves. A share can be above 100% or below 0, because the effect of the decision can change sign between the two orders. All four risks and the interaction are published. The same split is reported for fuel.
- **Headline cells.** Risk at k = 0.5 and k = 0.71 on both axes, for the three policies, in G-A and G-B: twelve cells. "Burn size adds more risk" is claimed in a cell only if sizing adds more risk than the decision in *both* orders, and the reverse for the decision. A claim about a policy and a k needs the same answer in both generators. Each difference is judged with a t interval over the 10 seed pairs, simultaneous over the twelve cells (Bonferroni, 95%). Otherwise the cell is reported as "no clear difference".
- **Prediction, stated in advance.** For an event with a true peak Pc of P (miss at zero, hard-body radius small against sigma), burn goal G and no inflation, the closed form for the risk left after a burn is P(Gk²/P)^(k²). With P = 1e-3, G = 3.2e-6 and k = 0.5 this is 1.7e-4, about 50 times the goal. So burn size is expected to add much of the risk at k = 0.5. The new information is how large its share is next to the decision, for each policy. The closed form is plotted next to the measured values.
- **This measurement leans towards burn size.** The model has one burn (§10). A wrong decision to wait can often be corrected at a later CDM, but a burn that is too small cannot. *Check:* the headline cells of R₀ and the best rule are repeated with a second burn allowed. At each later CDM, if the reported Pc is again at or above p\*, the policy may burn once more, sized to the same goal, and that fuel is added. In R(d, b), d and b apply to both burns. The MDP is left out, because it would have to be trained for a second burn. If a claim does not survive this check, it is reported as depending on the single burn.

Everything below is descriptive, in G-A only, with unadjusted 95% intervals:

- the split at k ∈ {1.41, 2} on both axes, at k ∈ {0.5, 2} on the long axis only, and at k ∈ {0.5, 2} on the short axis only;
- Risk/cap for each policy and k, reported before any fuel comparison. Fuel is in cm/s, with the share of the most expensive events that together carry a weight of 0.01 × (number of drawn events);
- a breakdown by regime;
- the headline cells and Q at k = 1 with a fixed hard-body radius of 5.6 m, the Kelvins median. The cap is computed again from R₀ at that radius, and the best rule and the MDP are tuned again to it. The event region of §8 also uses that radius.

## 7. Statistical plan

- **Risk estimate.** Risk is the mean *true* Pc after the decision, computed with the exact Pc and the true covariance. This is the expected collision rate given the data, with less noise than counting collisions. *Check of the simulator:* the errors of the estimates must have the covariance they claim at every CDM, and each step must be independent of all later errors. Counted collisions, with the event weights of §8, must agree with the exact Pc within 3 standard errors among events with Pc ≥ 1e-2, in a run with ten times the radius. The total count over all events is not used: with a uniform miss it hardly depends on the covariance, so it would not show a wrong one.
- **Pairing.** Both sides, and every k that is compared, use the same events within a seed pair. The cells with k > 1 have their own event set (§8).
- **Events per seed, N.** A pilot after registration fixes N so that (a) the 95% interval of Q has a half-width of at most 2%, and (b) each policy's risk has a standard error of at most 2% over the 10 seed pairs, at each of k = 0.5, 0.71 and 1. It runs the full H1 tuning and evaluation in both generators, on 10 pilot-only seed pairs with fewer events. Widths are scaled to N by 1/√N, the largest N needed is doubled, and that N is used for all tuning and evaluation events. The MDP trains on N events per seed pair, or on the number fixed in §5, step 2, if that is larger. Without the doubling the chance of missing the target would be 50%, because the width of the pilot is as noisy as the final one. With it the chance is about 10%. The pilot script prints only interval widths and standard errors, never Q, fuel or the risk of a policy. If the full experiment misses these targets, no events are added, and the width reached is reported.
- **Breakdowns** (by regime or any other group) are contributions: the weighted sum over the events of the group, divided by *all* drawn events. So the groups add up to the total. The share of the total weight in each group is published next to them.
- **Failed runs.** No seed pair is dropped or replaced. A run is repeated only if a software error stopped it, or if a test that does not use any result of the study shows the error. Then every run it affected is repeated with the same seeds, and the test, the fix, and the old and new values are published in the deviations log. An unexpected result alone is never a reason to repeat a run.
- Seed pairs are independent, so the intervals include tuning noise.

## 8. Scenario generators

- **Event population (both generators).** Covariances are drawn from the distributions below. They describe conjunctions whose calibrated Pc at the first CDM (72 h) is at least 1e-7; for a given covariance, that area of misses is the *floor*. The estimated miss at 72 h has the same density everywhere in a wider *region* (next points). Later estimates follow m(i+1) = m(i) + N(0, Σ(i) − Σ(i+1)), and the true miss is the last estimate plus N(0, Σ(last)).
  - *Region.* A policy that inflates sigma also burns for events below the floor. With sigma × 4, a cutoff of 24 h and p\* = 1e-4, 11 to 16% of all burns come from such events; at 72 h and 1e-5 it is 66 to 68%. The region is therefore one ellipse that holds the floor and every area where Pc, with sigma × c, is at least 1e-6, for c = 1, 1.41, 2, 2.83 and 4. Each half-axis is the largest one needed. Every c is needed because a larger sigma can also lower the largest possible Pc.
  - *Formula.* The areas, and only the areas, use the small-target formula: Pc = P·exp(−d²/2), where d is the miss in sigmas of Σ + (R²/4)·I, R is the hard-body radius and P = R² / (2·√det). Everything that is scored uses the exact Pc.
  - *What is still missed.* With radii of 10 to 20 m, at most 0.2% of the burns of the rules tested. An MDP has no p\*, so it may burn at any reported Pc above its burn goal; for a policy that burns at every chance, at most 0.6%. With the 5.6 m radius of §6 it is about 1% and 2% (means of 16 seeds; single runs are noisy, up to 8%). These are shares of burns, not of fuel (`scripts/plan_numbers.py`, one seed per case).
  - *k above 1.* The cells of §6 with k > 1 on any axis need a wider region (c up to 8). They use a second event set per seed pair, and the k = 1 values they are compared with are computed on that same set.
  - *Draw and weights.* Half of the events are drawn uniformly in the floor and half uniformly in the region. With w = (area of the region) / (area of the floor), the weight is 1 / (0.5 + 0.5/w) inside the floor and 2w outside it. This gives the same means as one uniform draw over the region, with less noise in risk, because nearly all risk lies in the floor. A covariance that cannot reach Pc = 1e-7 for any miss is drawn again. Training, means, risk and fuel all use the weights. Means are the weighted sum divided by the number of drawn events, so they are per conjunction that passes the floor, whatever the region.
  - *The uniform miss below the floor is not confirmed.* Above the floor it passed the Kelvins check below. Between the floor and the region, Kelvins holds only 0.77 of the passes that a uniform miss predicts (95% interval 0.68 to 0.87), and 0.54 for the wider region of k > 1 (`scripts/check_kelvins.py`). The cause is not known. *Stress run for H1:* the weights below the floor are halved, the cap is computed again and both sides are tuned again, in both generators, on the same 10 seed pairs and with the same validity rule and verdicts as in §5. The 0.5 is a round number below the first interval, not a fit to Kelvins. The verdict comes from the main run; the stress result is published next to it.

  | Quantity | Value | Basis |
  |---|---|---|
  | Hard-body radius | Sum of two radii, each U(5, 10) m | Kuhl et al., Algorithm 7 |
  | Secondary sigma at 72 h, long axis | Log-uniform, 370 m to 75 km | Set from Kelvins (5th to 95th percentile) |
  | Short/long axis ratio | Log-uniform, 0.0017 to 0.19 | Set from Kelvins (5th to 95th percentile) |
  | Long axis and ratio together | Drawn jointly: normal copula with correlation −0.66 | Gives the Kelvins rank correlation of −0.64 |
  | Orientation | Long axis along the burn axis of §10 | Kelvins: 0.33° between them (median), 4.9° (95th percentile) |
  | Primary sigma at 72 h | Log-uniform, 5 to 48 m, isotropic | Set from Kelvins (5th to 95th percentile) |

- **G-A (primary), multiplicative-update model.** CDMs every 8 h from 72 h to 8 h. The primary covariance is scaled by (1 − k_c), k_c = 0.05, at every update. The secondary is observed with p_obs = 0.5, and each observation scales its covariance by (1 − k_d)^4.5, k_d ~ U(0.05, 0.3). The form is that of Kuhl et al. (Eqs. 7–9 and Table 5; the factors act on the covariance, not on sigma). The power 4.5 is ours: it was set to match the median shrink from 72 h to 8 h in Kelvins (0.61 decades of sigma, against 0.16 with the published factors), with the two axes drawn separately. With the joint draw above it gives 0.64, which is within the ±0.1 allowed below (`scripts/plan_numbers.py`). A log-Pc random walk is not used.
  - **Estimate errors are sequential:** the errors behind the population rule above satisfy e(i) = e(i+1) + N(0, Σ(i) − Σ(i+1)), where i+1 is the next, later CDM. Kuhl et al. draw each epoch independently around the truth. Nine such draws together hold several times the information the last covariance claims, which would favour waiting. The G5 replication follows their Algorithm 7 instead: independent draws, with the covariance grown backwards from TCA by (1 + k).
  - The G5 replication keeps the published factors, without the power.
- **G-B (H1 and the headline cells of §6), Kalman process-noise model.** The covariance at TCA shrinks only through linear-Gaussian measurement updates, and process noise adds uncertainty that no early observation can remove (process noise is the covariance-tuning mechanism of Zaidi & Hejduk 2016). It differs from G-A in two ways: the size and direction of each shrink depend on the measurement geometry, and observation times are irregular. Estimate errors follow the same sequential rule. G-A and G-B share one population and a similar median shrink, so agreement between them shows robustness to the update mechanism only, not independence in general.

  | Quantity | Value | Basis |
  |---|---|---|
  | Starting covariance (first CDM, 72 h) | Same distribution as G-A | Isolates the update mechanism |
  | Observations | Poisson, mean one per 16 h; each measures one random direction, in units of the starting covariance | Same mean rate as G-A. The orbital motion that stretches the covariance stretches the measurement errors too |
  | Measurement variance | 0.02, in the same units | Matches the Kelvins median shrink |
  | Process noise | Half the starting covariance, decaying as (time to TCA)³ | Position variance from white acceleration noise grows as time³; the half is a design choice |

- **ESA Kelvins check (CC-BY-4.0), before registration.** It uses inputs only: no policy is run on Kelvins data, and it is never used for k.
  - *Sample:* the training file. For each event, the CDM nearest 72 h (64–80 h) with reported Pc ≥ 1e-7, and the last CDM at ≤ 16 h. Both covariances are projected onto the encounter plane. The projection is accepted if the recomputed Mahalanobis distance is within 5% of the dataset's own column for 90% of events. The log shrink is scaled to 64 h.
  - *Pass if* the medians of the secondary long axis, the axis ratio and the primary sigma are within a factor of 2 of the values first proposed (100 m to 5 km, 0.05 to 1, 10 to 100 m); the median combined shrink is within ±0.1 decade of G-A's; and the median of d²/(d² + 2 ln(Pc/1e-7)), which is 0.5 for a uniform miss, is between 0.35 and 0.65.
  - *If it fails,* Kelvins sets the failed inputs once: each failed range becomes log-uniform between the 5th and 95th Kelvins percentiles, and a failed shrink is matched to the Kelvins median in G-A and G-B. This rule was fixed before the data was downloaded.
  - *Result (2026-12-24):* the projection and the uniform-miss test passed. The three covariance inputs and the shrink failed, so Kelvins set them, before any policy was run on the new values. See [`validation/kelvins_plausibility.md`](../validation/kelvins_plausibility.md).
  - *Added after that check:* the joint draw and the orientation in the first table. Both describe the starting covariance and come from the same sample. No policy had been run with the joint draw when it was added. Since then only the checks listed in §12 that ran a rule have used it: burn counts, the split for one fixed rule and the risk of R₀ at k = 1.
  - Reported covariances may themselves be miscalibrated, so this checks plausibility, not truth.

## 9. Miscalibration

- A scale k on sigma, constant over an event. On both axes: k ∈ {0.5, 0.71, 1, 1.41, 2}. On one axis only: k ∈ {0.5, 2}.
- **Why this range.** H1 uses k ≤ 1 because Zaidi & Hejduk (2016) state that undersized covariances are far more common in practice.
  - *Measured.* [Reihs et al. (2017)](https://conference.sdo.esoc.esa.int/proceedings/sdc7/paper/449/SDC7-paper449.pdf) compared the CDM covariances of four ESA satellites with their operational orbits. Sigma needed factors of about 1.25 to 1.9 (radial) and 1.45 to 1.7 (along-track), which is k of about 0.53 to 0.80.
  - *Used in practice.* The scaled-Pc method [typically searches factors of 0.25 to 4 on sigma](https://www.eusst.eu/sites/default/files/documents/ICSSA-22_CONAN.pdf).
- **Limits of that evidence.** The four satellites are well tracked. Debris, which dominates the combined covariance, may be worse. The same paper found different factors per axis, so the one-axis cases are included. The k grid is a design choice and not a distribution of real errors.
- Not covered: bias in the mean, and errors that change during an event. The second was tried with one rule (§12): burn size stayed the larger part of the added risk.
- Every transformed covariance must pass a positive-definiteness check.

## 10. Maneuver model and limitations (stated in advance)

Impulsive single burn, Δm ≈ Δv × lead time, covariance unchanged after the burn. The burn is sized from the *reported* covariance, for every policy, to bring the reported Pc down to the policy's burn goal (§4). The lowest goal, 1e-4 × 10^−1.5 ≈ 3.2e-6, is NASA's recommended post-mitigation goal (CA Handbook Rev 2, Vol. 1, PDF p. 46). The burn moves the miss along one encounter-plane axis, the secondary's long axis, in whichever direction needs less Δv. The factor between Δv × lead time and Δm is set to 1, so ratios of fuel are meaningful and values in cm/s are indicative. No policy may maneuver when the reported Pc, after the policy's own inflation, is already at or below that policy's own burn goal. A collision is judged on the true miss after the burn.

**Burn direction.** A real along-track burn also changes the height of the pass, which is the thin axis. For a circular orbit and measured in sigmas, that part is the larger one in 18 to 23% of events at 24 h and 33 to 42% at 8 h, at a random moment of the orbit. At the best moment it is 34 to 42% and 54 to 66% (`scripts/plan_numbers.py`). The model leaves it out, so late burns are cheaper in reality than here, and values of fuel depend on this choice.

**One burn only.** Real operators can correct a burn that turns out too small. The single burn makes sizing errors permanent, so it favours the finding that burn size adds more risk (§6 says how this is checked).

No claims are made about real operators or real fleets, or about adaptive policies outside the class of §4. All claims are conditional on the generator and these assumptions.

## 11. Validation gates (all must pass before the full experiment)

G1 NASA CARA 2D Pc test cases · G2 agreement with independent Pc implementations · G3 Monte Carlo vs analytic Pc within 3 SE · G4 hand-traced 3-epoch toy MDP (plus a closed-form 2-epoch anchor) · G5 replication of the Kuhl et al. baseline · G6 one-command figure regeneration.

## 12. Seen before registration

- Feasibility runs of earlier designs: [decision 0005](../decisions/0005-feasibility-revisions.md), `scripts/feasibility.py`. An MDP tuned at k = 1, without inflation or a choice of burn goal, was run at k = 0.5, 1, 1.41 and 2 in both generators. Against the best rule of that design it saved 5.4% (G-A) and 7.6% (G-B) of the fuel at k = 1, and 3.6% and 7.0% at k = 0.5. Risk by regime was also seen.
- Design-review runs: [decision 0006](../decisions/0006-design-review.md), section 3, `scripts/design_review.py`. They matter for this design:
  - *H1 at k = 1 only (G-A and G-B, one risk cap, fuel relative to the reference rule).* With sigma ×1.41 and a burn goal of 3e-5, two mixed rules and the MDP used almost the same fuel (0.80 to 0.84). With no inflation and a goal of 3.2e-6, the MDP used 0.77 to 0.87 and two mixed rules 1.00 to 1.01. The first pair of numbers makes support for H1 likely at k = 1, because both sides may choose their inflation and goal.
  - *An MDP tuned at k = 1 and run at other k (G-A).* Relative to the best rule at k = 1, its risk was 0.99 at k = 1, 36 at k = 0.5 and 1.00 at k = 2, and its fuel 0.90, 0.32 and 2.52. For the best rule, risk was 38 and 0.70 and fuel 0.35 and 2.79 at k = 0.5 and 2. **No MDP tuned over several k has been run.**
  - *Main measurement.* The best rule was run at other k with burns sized from the reported and from the true covariance. The closed form P(Gk²/P)^(k²) for the risk left after a burn was also known. So a large share for burn size at k = 0.5 is expected for the rule. No split has been computed for the MDP.
  - *Which settings can meet the cap at all three k (rules only, risk only; seeds 7001, 7011, 7041 in G-A and 7051 in G-B).* With inflation 1 or 1.41 no single rule could: the lowest worst-case risk was 4 to 75 times the cap. With inflation 2 only the two lowest burn goals could, and with 2.83 and 4 the three lowest. This is why 2.83 and 4 were added. The fuel of these rules was not looked at. So the static side is known to be able to meet the cap, and its fuel there is not known.
  - *Rules tuned at k = 0.5 to a looser cap* were also seen, with their fuel (decision 0006, section 3).
  - *Events below the 1e-7 floor (rules only; G-A, seeds 7021 and 7031).* At 24 h and p\* = 1e-5, 1e-4 and 1e-3 with inflation 1, 1.41 and 2, they would add 0 to 3% to fuel and 0.1 to 9% to risk. The script was not kept.
  - *Burns from events below the floor (fixed rules only, no MDP; seeds 8101 to 8180, 9901 to 9903 and 9950 to 9967).* Shares of burns were counted for sigma × 0.5 to 8, also for a policy that burns at every chance. No fuel or risk was printed. This is why the event region of §8 was widened. `scripts/plan_numbers.py` reproduces the shares with seeds 8161 to 8180; the scripts for the other seeds were not kept. Seeds 8401 to 8506 repeat such counts for the final region.
  - *Comparison at equal risk (rules only, k = 1; G-A, seeds 7100 to 7202).* Two sets of rules were compared, with one side tuned to the cap and then to 1.06 times the cap. As tuned, the fuel ratio moved from 0.819 to 0.792. At equal risk it was 0.822 and 0.821.
  - All other runs above used only events above the floor.
  - *Split of the added risk for one fixed rule (risk only; seeds 8351 to 8355 in G-A, 8388 to 8392 in G-B).* While the simulator was being designed, the split of §6 was computed for a rule that is not one of the three policies: cutoff 40 h, p\* = 1e-4, no inflation, burn goal 3.2e-6. It differs from R₀ only in the cutoff. The risk grew 29 times in G-A and 20 times in G-B at k = 0.5, and 6.7 and 5.2 times at k = 0.71. Burn size made up 96% and 91% of the added risk at k = 0.5, and 96% and 86% at k = 0.71. With a k that changes during the event (five patterns) the share was 76 to 126%. With burns along the thin axis (G-A) it was 94% at k = 0.5, 93% at k = 0.71 and 76 to 138% for a changing k. `scripts/early_split.py` prints all of it. **This is close to the headline cells of §6.**
  - *Checks of the simulator design (seeds 8201, 8202 and 8301 to 8799).* Areas, weights, errors of the estimates, counted collisions, how well k can be told from the moves between CDMs, and burn counts of fixed rules. Also seen: the share of risk that comes from events below the floor for one rule at five settings, some with inflated sigma (at most 0.2%), and the risk of R₀ by regime at k = 1. No fuel.
  - *Numbers without any policy:* the chances in §5 and the shrink of both generators (`scripts/plan_numbers.py`).
- Kelvins input checks, including a second look on 2026-12-24 at passes below the floor: [`validation/kelvins_plausibility.md`](../validation/kelvins_plausibility.md).

## Deviations log

- **2026-12-24, file attached on OSF.** The registration [osf.io/dj3g4](https://osf.io/dj3g4) was submitted at 13:25 UTC. The copy of this file attached to it is the earlier commit 47cecdd by mistake. The binding version is commit 62e56c1, tagged `prereg-v1` and pushed at 13:17 UTC, before the submission. It adds rules for failed tuning, validity in both generators, repeated runs, shares in percent and the grid check at k = 1, and a fuller list of earlier MDP runs. Most of these are also in the answers of the OSF form. OSF does not allow attached files to be replaced. The correct version is [this file at the tag](https://github.com/mrayanasim09/Dilution-audit/blob/prereg-v1/prereg/HYPOTHESES.md). The update of 14:02 UTC corrected only the Methods answer, although its justification also names other changes. Three answers of the form stay empty; what they ask for is in sections 5 to 10 of this file. The statement on the use of AI that the justification names was not added. No run of the study had been made.
- **Logged 2026-12-25: runs between the registration and the pilot.** All were made while the policy code was being designed. None of their seeds is used again.
  - *MDP alone, k = 1 only* (seeds 9001 to 9004, 9121 to 9136, 9141 to 9195, 9201 to 9251 and 9301 to 9388): how much fuel depends on the number of training events and on training only on events that are really reached. They used the small-target Pc.
  - ***Two of the twelve headline cells of §6, and their second-burn check, were seen*** (seeds 9111 in G-A and 9112 in G-B, 400,000 events each, one run per generator). A script that checked where risk should be measured also printed all four risks for R₀ at k = 0.5. Decisions used the exact Pc and burns the small-target formula. Section 6 says that this had not been seen; since this run it has. The share is the mean over both orders.

    | Generator | Burns allowed | R(t,t) | R(r,r) | R(r,t) | R(t,r) | Share of burn size |
    |---|---|---|---|---|---|---|
    | G-A | 1 | 9.74e-07 | 2.76e-05 | 9.99e-06 | 2.80e-05 | 84% |
    | G-B | 1 | 1.50e-06 | 2.86e-05 | 1.21e-05 | 2.80e-05 | 79% |
    | G-A | 2 | 8.91e-07 | 2.07e-05 | 9.98e-06 | 1.89e-05 | 72% |
    | G-B | 2 | 1.43e-06 | 2.33e-05 | 1.21e-05 | 2.03e-05 | 69% |

    Burn size added more risk than the decision in both orders in all four rows. No rule of the study was changed because of these numbers. The paper has to mark these cells as seen before the main run. R₀ at k = 0.71, the best rule and the MDP have not been split.
  - *Rules, burn sizes and checks of the code* (seeds 1 to 8, 8881, 8901 to 8903, 8951, 9101 to 9103, 9196, 9389, 9390, 9401 to 9412, 9420 and 9421). Mostly risk or burn counts. Seed 9196 also gave R(t,r) and R(r,t) at k = 0.5 for a rule that is not in the study's three policies (24 h, p\* = 1e-5, burn goal 1e-4). The README example prints the fuel and risk of one fixed rule at k = 1 and 0.5 (seed 1).
  - The fuel of a rule was never compared with the fuel of an MDP, and no MDP over several k was run on study events.
- **Logged 2026-12-25: training events.** With 200,000 events or fewer, most burns of an MDP on a fine grid came from the fallback for thin bins, and its fuel was up to 23% too high. That would favour H1. So the grid check and the convergence check of §5 start at 800,000 training events, and before the first round the training events are doubled, at most twice, while the fallback decides more than 10% of the burns. A doubled grid that gains less than 1% but still has a share above 10% is reported as "not resolved", not as converged. Training events get a seed of their own, so an MDP is never scored on the events it learned from. The limits on rounds and the rest of §4 and §5 stay as registered.
- **Logged 2026-12-25: one extra check of the MDP.** Training uses all events at every update, also those for which the policy would already have burned. This is the registered method and it stays. A weaker MDP favours H1, so the fuel of the k = 1 MDP at the cap is also computed after training only on events that are really reached, on the final grid and over the 10 main seed pairs. The mean ratio is published. If it is 0.99 or lower in either generator, H1 is repeated with that training as an exploratory result. The verdict does not change.
- **Logged 2026-12-25: how the experiment is run.** Written before any of its steps ran on study events. The settings are in `study/study.toml` and the code is `src/dilution_audit/study.py`. Where the plan left something open:
  - *Events* come in blocks of 200,000, each with its own seed. N and the number of training events are whole blocks. The study sets no upper limit. If a number is too large for the memory of the computer, the program refuses that step. If the N of the pilot cannot be run, another N and the reason are logged here before the main run starts, the config carries a note that names the entry, and the report shows it. All seeds are 1,000,000 or higher and were not used before. The two generators never share a seed.
  - *Cap:* the mean over ten sets of 4 million events per generator, rounded to four digits and published with its standard error.
  - *Checks of the MDP grid.* The grid for k = 1 and the grid for H1 are decided separately. Both checks start at 3.2 million training events instead of the 800,000 of the entry above, because a weak MDP favours H1, and both use 4 million tuning events. The rule for the early doublings stays. The fallback share is the share of burns, in the mixture chosen at the cap, that a fallback decided. The highest value over the two MDP versions, the two generators and the k values counts.
  - *Reading a doubling.* Only a doubling that saves 1% or more is adopted, as §5 says. A doubling that saves less than 1% in both generators but raises fuel by 1% or more in one is reported as "not resolved", because §4 asks for a change below 1%. Everything that one round adopts is adopted together. What the third round adopts is used, but that combination is not measured again.
  - *Pilot:* 1 million tuning and 1 million evaluation events per seed pair. Its data are stored in a folder named `blind` and are not opened. The 2% for the standard error of risk is relative to that risk. The report shows the error relative to the cap as well, which is the unit of the validity check. N is always larger than the number of pilot events.
  - *When the pilot stops.* If a side misses the cap in tuning in any pilot pair, or if fuel after the move to equal risk is not positive, the pilot shows only the number of such cases and stops. In the main run the same would make H1 "not tested", although it could be rarer there with more events. What happens then is logged here before anything else runs.
  - *No Q.* If fuel after the move to equal risk is not positive for one side in a pair of the main run, that pair has no Q, and H1 is reported as not tested. In the same way, no mean ratio is given for two MDPs if one of the fuels is not positive in any pair.
  - *Training on reached events* (the extra check above). After the normal training, passes go from the first update to the last. Each pass decides every bin again from the events that have not been burned before. Bins with fewer than 200 effective events, and bins decided by a fallback, keep their decision. The passes stop when one changes nothing, or after 20. The whole search for the risk weight is repeated with this training, and the mixture is chosen again. H1 is also repeated with it if the ratio cannot be given.
  - *Added comparison:* Q at k = 1 with the normal radius, next to the one with the 5.6 m radius of §6. It is descriptive and has no verdict.
  - *Seen before.* The cells of R₀ at k = 0.5, with one burn and with two, are marked as seen in the tables of the split and in the figure.
  - *What is checked before the main run and the report.* The decided values in the config must be what their steps gave. The config and the code must be those of the tag `prereg-v1.1`. Files made with other settings, other code or another version of numpy or scipy are refused. If a bug is fixed after the tag, the fix gets a new tag and an entry here, and the old values are kept.
  - *Seeds used since the last entry:* 9430, 9500 to 9502, 9510 to 9582 (some of them) and 9590. They served to measure time, memory and weights, the fuel of MDPs trained at k = 1, and the relative standard error of one rule with a cutoff of 32 h. No fuel of a rule was compared with that of an MDP, and no split was computed. The first raw random numbers of the seeds 100,000 to 100,799 were also drawn, without simulating events.
  - *An MDP over several k was trained once, for timing* (seed 9430, G-A, up to 800,000 events). The script trained five MDPs on events with k = 0.5, 0.71 and 1, all k with the same risk weight, and scored the last one on its own training events. It printed only times and memory. Fuel and risk were not printed or stored, so nothing about H1 was seen. The project's own rule was not to run such a training before the pilot, and this run broke it.
