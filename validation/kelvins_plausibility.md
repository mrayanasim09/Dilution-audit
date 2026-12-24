# Generator inputs against ESA Kelvins data

Date: 2026-12-24 · Rule: `prereg/HYPOTHESES.md` section 8, fixed before the download · Script: `scripts/check_kelvins.py`

Data: ESA Collision Avoidance Challenge dataset, training file ([Zenodo 4463683](https://zenodo.org/records/4463683), CC-BY-4.0, md5 of the archive `d19dc8875229f2f6893253c38adddc87`). Inputs only: no policy was run on it.

## Is the projection right?

Yes. With each chaser covariance rotated from its own RTN frame, the recomputed 3D Mahalanobis distance is within 5% of the dataset's column for 100% of 162,623 CDMs (the rule needs 90%). Reading both covariances in the target's frame does not reproduce it. Our 2D Pc has a median ratio of 1.00 to the reported risk, and is within a factor of 2 for 96% of the sample.

## Result

Sample: 930 events with a CDM at 64 to 80 h and reported Pc ≥ 1e-7, from 19 missions; 707 of them also have a CDM at ≤ 16 h.

| Input | Proposed (median) | Kelvins 5% / 50% / 95% | Verdict | New value |
|---|---|---|---|---|
| Secondary long-axis sigma | 100 m to 5 km (707 m) | 373 m / 5.3 km / 75 km | fail | 370 m to 75 km |
| Short/long axis ratio | 0.05 to 1 (0.22) | 0.0017 / 0.020 / 0.19 | fail | 0.0017 to 0.19 |
| Primary sigma | 10 to 100 m (32 m) | 5.1 / 14 / 48 m | fail | 5 to 48 m |
| Combined shrink over 64 h, decades of sigma | 0.16 in G-A | 0 / 0.61 / 1.21 | fail | G-A power 4.5, G-B measurement variance 0.02 |
| Uniform-miss share (0.5 if uniform) | 0.35 to 0.65 | median 0.46 | pass | unchanged |

The bootstrap 95% interval of the median shrink is 0.58 to 0.64 (events resampled). Missions with at least 30 events range from 0.43 to 0.79. The power 4.5 was matched to 0.61 with the two axes drawn separately. With the joint draw described below, the median shrink is 0.64 in G-A and 0.61 in G-B (`scripts/plan_numbers.py`), which still passes the ±0.1 test.

## Choices the rule did not cover

Both were made before any policy was run on the new values.

- **G-B observations.** With the proposed G-B, observations in a random direction of the plane cannot reach the Kelvins shrink: real covariances are about 50 times longer than wide, so such an observation never improves the short axis. Observations are now expressed in units of the starting covariance.
- **Size bands** of the secondary analysis moved to < 1 km, 1 to 10 km and > 10 km (14%, 53% and 33% of the Kelvins sample), because almost no events are below the old 300 m limit. The final design has no size bands ([decision 0006](../decisions/0006-design-review.md)).

## Direction of the long axis

Added on 2026-12-24, after the check. The angle between the target's along-track direction and the secondary's long axis, both in the encounter plane, is 0.33° (median), 2.6° (90%), 4.9° (95%) and 25° (99%). The generator first used a random orientation. It now puts the long axis on the burn axis ([decision 0006](../decisions/0006-design-review.md)).

## Axis length and ratio together

Added on 2026-12-24, after the check. In Kelvins the long axis and the axis ratio have a rank correlation of −0.64: long covariances are thinner. The generator now draws them from a normal copula with correlation −0.66, which gives that rank correlation. No policy had been run with this draw when it was added. Since then only the checks listed in section 12 of the plan have used it.

| Short axis at 72 h (m) | 5% | 50% | 95% |
|---|---|---|---|
| Kelvins | 12 | 102 | 669 |
| Generator, drawn together | 12 | 95 | 764 |
| Generator, drawn separately (before) | 3 | 95 | 2,910 |

## Limits

- The primary's own shrink (median 0.49 decades) is not matched. The secondary dominates the combined covariance.
- The hard-body radius was not part of the check. The generator uses 10 to 20 m (Kuhl et al.); the Kelvins sample has a median of 5.6 m, which is a sensitivity case in the pre-registration.
- Reported covariances may themselves be miscalibrated, so this shows plausibility, not truth.

## Passes below the floor

Added on 2026-12-24, before registration. The uniform-miss check above covers only events with Pc ≥ 1e-7. For events below that floor but inside the region that the simulator draws from (section 8 of the plan), one CDM per event was taken, the one nearest 72 h, with any Pc (8,395 events).

| Region | Passes seen | Predicted by a uniform miss | Ratio (95% bootstrap interval) |
|---|---|---|---|
| sigma × 1 to 4 | 1,270 | 1,646 | 0.77 (0.68 to 0.87) |
| sigma × 1 to 8 | 1,996 | 3,706 | 0.54 (0.47 to 0.62) |

So passes below the floor are rarer than predicted. The cause is not known. A limit on the listed distance does not explain it: the shortage is also there within 2 km for the wider region. No generator input was changed. The plan reports this and adds a stress run for H1.
