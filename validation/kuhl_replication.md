# Replication of Kuhl et al., Table 4 (gate G5)

**Result: not replicated.** Gate G5 stays open.

Kuhl et al. ([arXiv:2501.02667](https://arxiv.org/abs/2501.02667)) compare nine rules that burn at the first update at or after a cutoff at which Pc is above 1e-5. This page compares our version of their simulation with the rule-based rows of their Table 4. `scripts/kuhl.py` prints all numbers below.

## Pass rule

It was written down before the first run:

1. Inputs that the paper does not give may be chosen with Table 3 only (the distribution of Pc at closest approach), never with Table 4, and each share must match within 0.05.
2. The success rate of all nine rules must be within 0.01 of Table 4.
3. The cost of each rule relative to the 72 h rule must be within 10%, for safe and for unsafe encounters.
4. The order of the nine rules must be the same in all three columns.

## Result

| Rule | Result |
|---|---|
| 1. Inputs from Table 3 only, each share within 0.05 | **broken for two inputs** (the burn step and how costs are averaged were guessed from Table 4); the shares are met: largest error 0.011 |
| 2. Success within 0.01 | **not met**: 0.004 for the cutoffs from 16 h to 72 h, but 0.032 at 8 h |
| 3. Cost ratios within 10% | **not met**: up to 11% off (safe) and 17% (unsafe) |
| 4. Same order | met |

| Cutoff (h) | Success, paper | ours | Safe cost (m/s), paper | ours | Unsafe cost (m/s), paper | ours |
|---|---|---|---|---|---|---|
| 8 | 0.939 | 0.907 | 0.01842 | 0.01699 | 0.03656 | 0.03742 |
| 16 | 0.978 | 0.976 | 0.01691 | 0.01373 | 0.02383 | 0.02167 |
| 24 | 0.989 | 0.993 | 0.01471 | 0.01204 | 0.01844 | 0.01637 |
| 32 | 0.993 | 0.997 | 0.01332 | 0.01114 | 0.01626 | 0.01408 |
| 40 | 0.996 | 0.999 | 0.01252 | 0.01068 | 0.01539 | 0.01269 |
| 48 | 0.998 | 1.000 | 0.01213 | 0.01040 | 0.01428 | 0.01168 |
| 56 | 0.999 | 1.000 | 0.01166 | 0.01024 | 0.01333 | 0.01097 |
| 64 | 0.999 | 1.000 | 0.01134 | 0.01016 | 0.01244 | 0.01051 |
| 72 | 1.000 | 1.000 | 0.01109 | 0.01010 | 0.01173 | 0.01027 |

"Success" is the share of unsafe encounters in which the rule burned. As in the paper, an encounter is unsafe if Pc is at least 1e-5 at closest approach and was above 1e-5 at some earlier update. A rule with a 72 h cutoff burns at the first such update, so its success is 1 by definition and tests nothing.

## What was taken from where

- **From the paper:** the encounter generator (Algorithms 6 and 7), the rules (Algorithm 4), the cost (Algorithm 5), the ranges of the radii and orbits, and the growth of the covariances.
- **From the Conjunction Summary Message Guide**, which the paper cites for the size of its covariances: the variances of the example message.
- **Fitted to Table 3:** the spread of the misses (radial and horizontal), one factor on the covariances, and the relative spread of the variances. Different values fit Table 3 about equally well.
- **Guessed from Table 4 itself:** the velocity change is counted in steps of 0.01 m/s, and costs are averaged over the encounters in which the rule burned. No cost in that table is below 0.0104 m/s, even for planners that often wait. So the cost columns are not an independent test of these two points.
- **Simplified:** circular orbits and linear relative motion instead of Keplerian orbits with eccentricities of 0.01 to 0.11. The covariances are diagonal in the frame of each object.

The paper does not state the spread of the misses, the exact covariances, the size of the velocity step, or how costs are averaged. These may explain the differences. That is a guess, not a finding.

## Attempts

Five rounds of fits were run, each chosen on Table 3 only, with different shapes of the miss distribution and wider searches. The largest error in Table 3 fell from 0.063 to 0.011. Every round missed the success rate at 8 h, by 0.03 to 0.09. The fit shown here is the last one and the closest to Table 3. A looser pass rule was considered after the first attempt and dropped, because wrong models would pass it too.

## What this means for the study

- The rule code itself agrees with a separate loop written from Algorithm 4, for every encounter and all nine cutoffs (`tests/test_policy.py`).
- The study uses its own generators, not this one.
- The registered plan needs G5 before the full experiment. Until then the authors can be asked for the missing inputs. Whatever is decided is recorded in the deviations log of the plan.
