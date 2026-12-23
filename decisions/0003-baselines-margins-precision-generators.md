# 0003: Baseline grid, ρ, δ, precision target, second generator

Date: 2026-12-22 · Status: accepted, amended by [0004](0004-design-revisions.md), [0005](0005-feasibility-revisions.md) and [0006](0006-design-review.md)

| Item | Choice | Evidence / reason | Rejected alternative |
|---|---|---|---|
| Baseline grid | t_c ∈ {72…8 h, every 8 h} × p* ∈ {1e-4, 1e-5}: 18 rules | Nine t_c values = Kuhl et al. Table 4, so G5 is a direct replication. 24 h = Ferrara et al. cut-off. 1e-5 = Kuhl. 1e-4 = NASA CARA mitigation threshold | The 3 × 2 grid from the master plan is weaker, because a smaller family gives an easier-to-beat "best" baseline |
| ρ | Risk of the status-quo rule (24 h, 1e-4) | Anchors "acceptable risk" to current practice instead of an invented number | A fixed absolute ρ would be arbitrary and regime-dependent |
| δ | Risk ratio ≤ 1.10 | A relative margin works across regimes whose risk differs by orders of magnitude. It is small compared with the Pc swings caused by covariance errors of 0.5–2× | An absolute δ would be meaningless across regimes |
| Precision | ΔF band ≤ 5% of baseline fuel, and log-RR band ≤ log 1.05 (half of δ) | Precision finer than the margin gives the non-inferiority test power. N is fixed from a pilot before the sweep | "Run until it looks stable" would be a garden-of-forking-paths risk |
| Rare events | Stratified importance sampling of the true miss vector, with ESS reported | Collision probabilities of 1e-4 to 1e-5 per event make plain Monte Carlo infeasible | Plain MC |
| G-B (H3) | Kalman propagation with process noise and Poisson observation times | Mechanistically different from G-A: the covariance can grow, shrinks depend on geometry, and the cadence is irregular. Grounded in the state-noise compensation of Zaidi & Hejduk (2016) | A Kelvins-fitted generator (see 0002) |
| Miscalibration side | Report k < 1 and k > 1, and stress that k < 1 is operationally important | Zaidi & Hejduk (2016): undersized covariances are "far more common in practice" | — |
