# 0002: Primary estimand, risk metric, multiplicity, H3 generator

Date: 2026-12-22 · Status: accepted, amended by [0004](0004-design-revisions.md), [0005](0005-feasibility-revisions.md) and [0006](0006-design-review.md)

- **Advantage:** fuel saving at matched risk, judged with a risk non-inferiority margin under miscalibration. The best baseline is selected under calibrated conditions only. The Pareto-frontier gap and an oracle per-cell baseline are pre-specified secondary analyses.
  - *Why:* a policy can look cheaper just by accepting more risk. Matching risk at tuning time and bounding the added risk at evaluation time closes that loophole.
  - *Rejected:* a weighted cost with a fixed λ, because the result would depend on an arbitrary λ.
- **Risk metric:** the true collision rate (true miss distance < hard-body radius), using stratified sampling and reweighting.
  - *Rejected as primary:* residual true Pc, because it is one step removed from the outcome.
- **Multiplicity:** simultaneous 95% bootstrap bands across the boundary map.
  - *Rejected:* uncorrected per-cell CIs, which produce false reversals.
- **H3 second generator:** a mechanistically different covariance-evolution model.
  - *Rejected:* a Kelvins-fitted generator, because it conflicts with using Kelvins only for plausibility checks. (0005 later let Kelvins set the starting covariances and the shrink of both generators, once.)
