# 0005: Revisions after feasibility runs

Date: 2026-12-22 · Status: accepted · Amends 0002 to 0004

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
