# 0004: Design revisions before registration

Date: 2026-12-22 · Status: accepted, except the items under "Still open" · Amends 0002 and 0003

A design review before registration found definitions that could not be tested as written, and choices that favoured one side. The full wording is in `prereg/HYPOTHESES.md`.

| # | Change | Why |
|---|---|---|
| 1 | The regime is fixed per event at the first CDM, from the estimated miss and the true covariance | With the true miss, every collision is "diluted". With the reported covariance, k moves events between regimes |
| 2 | Estimate errors are sequential across CDMs | Independent draws hold more information than the last covariance claims, which favours waiting |
| 3 | Event population and burn size are defined | Without them, ρ and mean fuel have no defined value |
| 4 | H1 compares fuel saved per event between regimes, with the risk condition in each | "Concentrated in" had several meanings that can disagree |
| 5 | k* is a crossing point, one per side; cells are *holds*, *lost* or *inconclusive*; H2 covers loss through risk as well as fuel | The old k* depended on the number of simulated events |
| 6 | Fuel band ≤ 1% of baseline fuel (was 5%) | The largest saving over the best rule in Kuhl et al. Table 4 is about 6%, on safe encounters |
| 7 | k acts on sigma; stress range 0.1 to 5 | On variance, 0.5 to 2 is only 0.71 to 1.41 in sigma |
| 8 | Mixture proposal for rare events | Sampling only near-collisions misestimates fuel |
| 9 | Paired, stratified, studentised bootstrap; at least 30 missed collisions per policy | Cells with almost no collisions can look safe by chance |
| 10 | 279 baseline rules (was 18) | Thresholds above 1e-4 can give a cheaper rule at the same risk limit |
| 11 | G-B described correctly and given values | A Kalman covariance *at TCA* cannot grow between observations |
| 12 | Tuning size fixed by the standard error of the log risk ratio (≤ 0.03) | Small tuning sets let true risk exceed the margin |
| 13 | δ = 1.10 kept, described as a judgement | A change in Pc is not a change in risk |
| 14 | "Status quo" becomes "reference rule"; 48 h sensitivity added | Hejduk & Snow (2019) put commitment near 2 days |
| 15 | Zaidi & Hejduk "state", not "report" | They give no data for that sentence |
| 16 | NASA's 1e-4 threshold cited to the handbook page | Closes the open check |

For G5: Kuhl et al. shrink the covariance by (1 − k) in the decision model (Eqs. 7–9) but grow it backwards from TCA by (1 + k) when generating encounters (Algorithm 7). G-A uses the first form and G5 the second.

## Still open

1. The event-population values (§8).
2. The G-B values (§8).
3. Whether the adaptive policy's risk is matched overall or in each regime (§5.1).
