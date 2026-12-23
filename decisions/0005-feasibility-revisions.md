# 0005: Revisions after feasibility runs

Date: 2026-12-22 · Status: accepted, amended by [0006](0006-design-review.md) · Amends 0002 to 0004

Feasibility simulations on the proposed population were run before registration. They use a simplified Pc formula and a small tabular policy, so they show how the design behaves and are not results. The pre-registration discloses them, and their seeds are not reused.

| Change | What the feasibility runs showed |
|---|---|
| H1 compares *relative* saving, two-sided, with a ±3 point margin | Diluted events alert far more often, so a per-event comparison was true by construction. The relative difference was about 0 to −3 points |
| H2 is decided by *lost* cells in k = 0.5 to 2 | Both policies degrade together, so the advantage may survive. In one population the robust risk ratio reached about 1.2 at k = 1.41 |
| Absolute risk change with k is co-primary | The risk of the best rule roughly doubled at k = 0.5 while the policy comparison barely moved |
| Risk is matched in each regime, with one weight per regime | With one weight, risk moves between regimes and distorts the saving in each |
| Exact risk matching, and a tuning standard error of ≤ 0.005 (was 0.03) | A 7% change in risk moved the saving by about 12 points |
| Risk is estimated by the mean true Pc after the decision, checked against counted collisions | Same quantity as the true collision rate, with less noise. Replaces importance sampling and the 30-collision rule |
| The population is defined by the covariances of events passing the 1e-7 floor | The radius of the miss disc only reweighted the covariances, and moved the saving from about 24% to 10% |
| Secondary breakdown by covariance size | Most of the saving came from events with a long-axis sigma above 1 km |
| The Kelvins check comes before registration, with a pass/fail rule | Shrink alone moved the saving from about 24% to 3% |
| H3 claims agreement between two update models, not independence | G-A and G-B share a population and a similar shrink |
| No burn when the reported Pc is already at or below the goal | Zero-size burns could stop monitoring at no cost |
| Bias extensions and the safe-event-share analysis dropped | Scope |

The dilution regime stays in H1. Covariance size separated the saving better in the feasibility runs, but replacing the regime with it would be choosing a hypothesis after seeing the result.

## Use of Kelvins data

If the Kelvins check fails, Kelvins sets the failed inputs once (decided 2026-12-24, before the data was downloaded). It is never used for k, and no policy is run on it.

It failed on the three covariance inputs and the shrink, and set them ([report](../validation/kelvins_plausibility.md)).

## Feasibility on the final values

The numbers in the table at the top come from the first proposed population, and their scripts were not kept. This run used the final values, after they were committed. It has 3 seed pairs of 250,000 events for each generator, uses the simplified Pc formula, and matches risk as in section 5.1. `scripts/feasibility.py` reproduces it. The first attempt did not match risk exactly in the diluted regime and was replaced; no design value changed. The table was corrected on 2026-12-24 for two faults. The adaptive policy could make a burn of size zero and stop monitoring at no cost, which section 10 forbids. At k ≠ 1 its risk weight was chosen by the true regime instead of the reported one (section 4); this had raised the robust risk ratios at k = 1.41 and 2 to between 1.38 and 1.52. ± is one standard error over seed pairs.

| | G-A | G-B |
|---|---|---|
| Best rule B* | 24 to 32 h, 1e-4 | 24 h, 1e-4 |
| Saving at k = 1 | 5.4 ± 1.2% | 7.6 ± 1.0% |
| Saving at k = 0.5 | 3.6 ± 1.5% | 7.0 ± 1.0% |
| Saving without the dilution bucket | 1.3 ± 0.7% | 1.0 ± 0.8% |
| S(diluted) − S(robust) at k = 1, points | −2.9 ± 1.4 | −7.3 ± 2.7 |
| Risk ratio, robust regime, k = 1.41 and 2 | 1.18 and 1.14 | 1.25 and 1.24 |
| Risk ratio, robust regime, k = 0.5 | 0.91 | 0.91 |
| Risk of B* at k = 0.5 relative to k = 1, diluted and robust | ×29 and ×20 | ×17 and ×12 |

These are not results. No generator value was changed because of them. The hypotheses were changed later: [0006](0006-design-review.md) used the robust risk ratios above to judge that H2 was already decided, and replaced H1 to H3.
