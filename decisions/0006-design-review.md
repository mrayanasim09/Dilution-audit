# 0006: Design review and new design

Date: 2026-12-24 · Status: **accepted**, with the changes in section 5 · Amends 0002 to 0005

An internal critical review tried to break the design before registration. Its evidence was checked again before anything was written here. Part 1 corrects facts. Part 2 is the proposal as it was first written. Sections 4 and 5 record what was decided and changed. The binding text is `prereg/HYPOTHESES.md`.

## 1. What was wrong

| Finding | Evidence |
|---|---|
| **Burn direction.** Section 8 gives the covariance a random angle to the burn. An along-track burn moves the miss along the secondary's long axis | The two objects' velocities project onto the same line of the encounter plane, because the plane is normal to their difference. In the Kelvins sample the angle is 0.33° (median) and 4.9° (95th percentile): `scripts/check_kelvins.py` |
| **H2 is already decided** | The robust risk ratio was 1.14 to 1.25 at k = 1.41 and 2 in the feasibility runs (0005), against a margin of 1.10. It is clearest in G-B (1.24 to 1.25, standard error at most 0.02) |
| **The verdict label misleads.** *Lost* can fire where the policy's own risk has fallen, and *holds* where it has grown about 20 times | Section 5.3 compares the two policies only with each other |
| **The premise was too strong** | Kuhl et al., Table 4: the planner that saves 6% on safe encounters has a success rate of 0.982 against 1.0. Ferrara et al., Table 8: on historical data the trained policies used more propellant in total than the cut-off (0.71 to 0.74 against 0.61 kg) |
| **Unequal freedoms.** Neither side could inflate sigma or change its burn goal | At k = 1 these two settings replace much of the apparent value of adaptivity (table below) |
| **The MDP state has no burn cost** | At the fixed goal, burn cost in the state saves more than the dilution bucket |
| **Part of the effect is algebra** | For a small target, the risk left after a burn is P(Gk²/P)^(k²), where P is the largest true Pc for that covariance and G the burn goal. No policy appears in it. It agrees with the exact Pc within 2% for k = 0.5 to 2 in `tests/test_pc_properties.py` |
| **The feasibility script chose the policy by the true regime at k ≠ 1** | Section 4 specifies the reported one. Corrected in the script and in the 0005 table |

Closest earlier work, to be cited and separated from this study: [Greco et al. 2021](https://conference.sdo.esoc.esa.int/proceedings/sdc8/paper/117) (a robust Bayesian agent that advises whether and when to maneuver, with possibly incorrect CDMs) and [Sánchez & Vasile 2023](https://doi.org/10.1016/j.asr.2022.09.023) (burns that are optimal for the worst case in a family of covariances and miss distances; corrected on 2026-12-25). Neither abstract reports how sequential policies and tuned rules degrade when the covariance is wrong. The search was short, so this is "not found", not "does not exist".

## 2. Proposed design

**Question.** When the reported covariance is wrong, what fails first: the decision to burn, or the size of the burn? How much of the protection of an adaptive policy does a simple tuned rule give?

**H1 (the only hypothesis).** When both sides are tuned to keep true risk under one cap for every k in {0.5, 0.71, 1}, the best static rule needs at most 5% more fuel than the MDP.

- **Cap:** the risk at k = 1 of the rule (24 h, 1e-4, no inflation, NASA's burn goal), computed once on separate seeds and then fixed as a number.
- **Freedoms, the same for both sides:** sigma inflation {1, 1.41, 2}; burn goal {3.2e-6, 1e-5, 3e-5, 1e-4}; mixing of two policies to reach the cap.
- **Rule:** the 279 rules of section 4. **MDP:** time, Pc and burn cost, trained on events with k drawn equally from the three values and hidden from it.
- **Tuning:** least fuel, averaged over the three k, with the largest of the three risks at or below the cap.
- **Estimand:** Q = Fuel(rule) / Fuel(MDP), each averaged over the three k, on fresh seeds. At least 10 seed pairs, tuned again in each. A pilot at k = 1 fixes N so that the 95% interval of Q has a half-width of at most 2%.
- **Valid** only if each side's risk has an upper bound of at most 1.10 times the cap at every k.
- **Supported:** the upper bound of Q is at most 1.05 in both G-A and G-B. **Refuted:** the lower bound is above 1.05 in either. **Otherwise:** inconclusive.

Meeting the cap is a constraint and not a finding: a policy that inflates sigma by c at scale k is the same policy as the plain one at c·k.

**Main measurement (no hypothesis): decision error against burn-size error.** Policies tuned at k = 1 are frozen. R(d, b) is the mean true risk when the decision uses covariance d and the burn size uses covariance b, each reported (r) or true (t).

- Decision share = ½[(R(r,t) − R(t,t)) + (R(r,r) − R(t,r))]. Sizing share = ½[(R(t,r) − R(t,t)) + (R(r,r) − R(r,t))]. They add up to R(r,r) − R(t,t).
- All four risks and the interaction are published. One error "matters more" only if it is larger in both orders. The same is done for fuel.
- If the true covariance says burn and the reported one gives a burn of size zero, it counts as no burn and monitoring continues.

**Scope.**

- k on both axes {0.5, 0.71, 1, 1.41, 2}; on the long axis only {0.5, 2}; on the short axis only {0.5, 2}.
- Three policies: the reference rule, the tuned rule, the MDP with burn cost. The MDP with the dilution bucket is one ablation at k = 1.
- Risk against the cap is the first result, then fuel in cm/s with the share of the top 1% of events.
- The dilution regime, from the *reported* covariance, is a descriptive breakdown.
- G-A for everything, G-B for H1 only.
- Long axis on the burn axis. Axis length and ratio drawn together, as they are correlated in Kelvins. A sensitivity run at a 5.6 m hard-body radius. A convergence table for the MDP.

**Dropped:** the old H1 to H3, k\*, the size bands and the k = 0.1 to 5 stress test.

## 3. What has already been seen

These runs use the aligned geometry and the simplified Pc (`scripts/design_review.py`). They must be disclosed at registration, and their seeds are not reused. Not results.

At k = 1, one risk cap. Fuel is relative to the reference rule; range over two seed pairs. Risk was within 3% of the cap in these cells.

| Sigma inflation, burn goal | Two mixed rules | MDP, dilution | MDP, burn cost |
|---|---|---|---|
| G-A: ×1, 3.2e-6 | 1.00 to 1.01 | 0.86 to 0.87 | 0.81 to 0.83 |
| G-A: ×1.41, 3e-5 | 0.81 to 0.82 | 0.80 to 0.81 | 0.80 to 0.82 |
| G-B: ×1, 3.2e-6 | 1.00 | 0.86 | 0.77 |
| G-B: ×1.41, 3e-5 | 0.83 to 0.84 | 0.83 | 0.82 to 0.83 |

Policies tuned at k = 1 and run at other k (G-A). Fuel / risk, relative to the best rule at k = 1.

| k | Best rule | Rule, sigma ×1.41, 1.6e-4, goal 3e-5 | MDP, dilution |
|---|---|---|---|
| 1 | 1.00 / 1.00 | 0.88 / 0.88 | 0.90 / 0.99 |
| 0.5 | 0.35 / 38 | 0.33 / 18 | 0.32 / 36 |
| 2 | 2.79 / 0.70 | 2.23 / 1.83 | 2.52 / 1.00 |
| 0.5, long axis only | 0.41 / 35 | 0.38 / 16 | 0.38 / 32 |
| 0.5, short axis only | 0.88 / 4.7 | 0.79 / 2.6 | 0.79 / 3.9 |

Other rules, including some tuned at k = 0.5 to a looser cap, and the best rule with burns sized from the true covariance were also seen. **No MDP tuned over several k has been run. It must not be run before registration, because that is H1.**

## 4. Decisions (2026-12-24)

| Point | Decision | Why |
|---|---|---|
| New question and H1 | Accepted, with the changes in section 5 | The old H2 was already decided, and the old H1 compared sides with unequal freedoms. The new H1 has not been run, except for its k = 1 part |
| Margin | 5%, kept | It is just below the largest published saving over the best rule (about 6%, Kuhl et al. Table 4), and a half-width of 2% can resolve it. A larger margin would let a real published gain count as "no loss". A smaller one could not be tested at this precision |
| Range of k | {0.5, 0.71, 1} for H1 and 0.5 to 2 for the split, kept | Reihs et al. (2017) measured factors on sigma of about 1.25 to 1.9 for four ESA satellites, which is k of 0.53 to 0.80. Sources and limits: section 9 of the pre-registration |
| What leads the paper | The split between decision error and burn-size error | It was not found in earlier work, it applies to any policy, and it gives a result whichever way H1 goes. H1 stays the only confirmatory test |

A further close paper was found: [Kim, Eddy & Kochenderfer (2026)](https://arxiv.org/abs/2609.13428), a chance-constrained planner tested on eight NASA CARA conjunctions. It varies tracking quality and cadence, holds the burn at 0.1 m/s, and does not report a case where the planner is given a wrong covariance. It must be cited, and it makes the burn-size half of the question the clearer gap. The search used two search engines and was still short.

## 5. Changes to the proposal in section 2

1. **One risk weight per k for the MDP.** With one shared weight, the MDP could not aim its fuel at the k whose cap binds, which would have favoured the rule and H1.
2. **Mixing is defined the same way for both sides,** over all their candidates.
3. **Only six cells are tested in the split:** risk in G-A at k = 0.5 and 0.71 for three policies, with one correction for all six. The rest is descriptive.
4. **Intervals are t intervals over seed pairs,** instead of a bootstrap across a map (0002), because the map is dropped.
5. **Axis length and ratio are drawn from a normal copula with correlation −0.66.** The short axis then runs from 12 to 764 m (5th to 95th percentile), against 12 to 669 m in Kelvins. Independent draws gave 3 to 2,910 m (`scripts/check_kelvins.py`).

A review of the rewritten plan on the same day found faults in it. These changes follow from it:

6. **Fuel is compared at equal risk.** The plan allowed each side up to 1.10 times the cap but compared raw fuel. In a test with rules only, 6% more risk lowered fuel by about 3%, against a margin of 5%. Moving each side to the cap along the line between its two mixed policies removed the difference and lowered the spread between seed pairs from 1.6% to 1.3%.
7. **Inflation {1, 1.41, 2, 2.83, 4} instead of {1, 1.41, 2}.** Only 2 of the 12 settings could meet the cap with a single rule, both at the edge of the grid. Now 8 of 20 can, in both generators.
8. **The amount of search is fixed:** exactly 10 seed pairs, and 3,000 trained MDPs per pair by a written search. Both were open, so the verdict could have been influenced by when to stop.
9. **The convergence check also covers the MDPs of H1,** after registration and before evaluation. Otherwise a weak MDP could make H1 pass.
10. **The standard error of risk is at most 2% instead of 3%.** At 3%, a policy exactly at the cap fails the validity check about 8% of the time by chance. At 2% it is about 0.2%.
11. **Decision inputs in R(d, b), the burn ban and the list of runs already seen** are written out in full. A NASA slide on scale factors was removed as a source, because it does not say whether they act on sigma or on variance.

The tests behind 6 and 7 are printed by `scripts/design_review.py`.

A second review on the same day led to these changes:

12. **New reason for the 5% margin.** The 6% saving in Kuhl et al. came with a success rate of 0.982, so it was not at equal safety. The margin stays at 5%, because that is about what deciding 16 hours later costs a rule in the same table (5.1%, at 0.999 against 1.0).
13. **"Adds more risk" instead of "fails first".** The study measures sizes, not timing. The plan now says that a single burn favours burn size as the answer, states the closed form as a prediction, and repeats the headline cells of the two rules with a second burn.
14. **The headline cells run in both generators,** so there are twelve instead of six.
15. **The MDP may use the dilution bucket for H1.** The search trains both versions, 6,000 MDPs per seed pair instead of 3,000. Any verdict is limited to this class of MDP.
16. **The chances of each verdict are in the plan.** The earlier text said that a true Q up to 1.03 can be supported. That happens in only 22% of cases.
17. **The pilot covers all three k of H1** and prints only interval widths. N, the cap and the MDP grid are added after registration as a dated update.
18. **The convergence check** runs in both generators and stops after three rounds.

The numbers in 16 are printed by `scripts/plan_numbers.py`.

An audit on the same day led to these changes:

19. **Events are drawn from a wider region, with weights.** Only events with a Pc of at least 1e-7 at 72 h were simulated. Policies that inflate sigma also burn for events below that floor, and change 7 had widened the inflation. With sigma × 4, 11 to 68% of the burns of the rules tested were missing, so cautious policies would have looked cheaper than they are. At most 0.2% are missing in the final form, and at most 0.6% for a policy that burns at every chance with sigma × 0.5 to 4. Included in the plan that was made final on 2026-12-24, in the form of 23.
20. **The k = 1 MDP of the main measurement** is trained on events with k = 1 only, with its own search written out.
21. **The 5.6 m run** computes the cap and tunes every policy again.
22. **The regime breakdown** is also given with the regime fixed at k = 1.

The design of the simulator (2026-12-24) led to these changes. They replace the region of 19:

23. **One ellipse as the region, and half of the events drawn in the floor.** The area for sigma × 8 does not always hold the area for sigma × 4, so every inflation is covered. The new draw makes the noise in risk about 2 times smaller.
24. **The cells with k > 1 have their own event set.** The plan said that all k share the same events and also that k > 1 needs a wider region, which cannot both hold.
25. **The uniform miss below the floor is not confirmed by Kelvins.** Only 0.77 of the predicted passes are there. H1 gets a stress run with half the weight below the floor.
26. **The check of the simulator is stricter.** With the true error made twice too large on purpose, the total collision count still agreed. The check now looks at the errors directly.
27. **Two limitations are stated:** the height part of an along-track burn, and a k that changes during an event.
28. **An early look is disclosed:** the split of the added risk for one fixed rule at k = 0.5 and 0.71 (sections 6 and 12 of the plan, `scripts/early_split.py`).
29. **Rules that could be read in two ways are now exact:** breakdowns divide by all drawn events, the move to equal risk takes the nearest solution, and a bin of the MDP needs 200 effective events.
30. **The pilot's N is doubled.** Without that, the chance of missing the target precision would be 50%. With it the usual half-width is about 1.4%, so the table of 16 now gives the chances at 2% and at 1.4%.
31. **The MDP has no memory, and the plan says what that costs:** the moves between CDMs often reveal k. Each training event gets one k.
32. **Rules for cases that go wrong** (added while the OSF form was filled in, before any result of the final design): what is used if no candidate meets the cap, when H1 then counts as not tested, when a run may be repeated, and how a share in percent is computed. The earlier k = 1 runs of the MDP are now disclosed with both settings.

The numbers in 19 and 23 to 25 are printed by `scripts/plan_numbers.py` and `scripts/check_kelvins.py`, except the noise in 23.
