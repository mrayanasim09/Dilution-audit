# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `dilution_audit.pc`: 2D Pc in the encounter plane (circle, square, equal-area square), CARA-style covariance remediation, maximum Pc over covariance scale, signed dilution coordinate, Monte Carlo Pc with standard error.
- G1 fixture from NASA CARA_Analysis_Tools (11 Alfano 2009 cases and the Omitron case) and its build script; G2 agreement tests against pyrmathconjunction and keepout-ca (`[oracle]` extra, separate CI job); G3 Monte Carlo agreement and property tests.
- `scripts/check_kelvins.py` and `validation/kelvins_plausibility.md`: generator inputs checked against, and then set from, ESA Kelvins data.
- Pre-registration revised after feasibility runs (decision 0005): relative saving in H1, risk matched per regime, absolute risk as co-primary, Kelvins check before registration.
- NASA Open Source Agreement and a notice for the NASA-derived test data, which is not MIT and is left out of the source archive.
- Pre-registration revised before registration (decision 0004): regime definition, sequential estimate errors, event population, burn size, testable H1 and H2, 279 baseline rules, tighter fuel precision.
- Pre-registration: baseline grid, ρ, δ, precision targets, rare-event sampling and the second generator are now specified.
- Package skeleton (`src/dilution_audit`), CI (Python 3.11–3.13, Linux and macOS), lint and type checks.
- Pre-registration draft (`prereg/HYPOTHESES.md`), roadmap with validation gates, decision records.

### Fixed
- Pc could come out at half its true value, or at zero for the square, when the covariance was very thin compared with the hard-body radius. Both shapes are now integrated along the covariance's thin axis.
- Eigenvalue clipping now follows NASA CARA's limit exactly. Before, a clipped covariance could raise an error (found with CARA's `testNonPositiveDefinite` case, now part of G1).
- A direct hit could return NaN, or a Pc of zero when the states were not exactly at closest approach.
- NaN or infinite inputs, a negative hard-body radius and zero relative velocity now raise `ValueError`.
- G2 now also checks maximum Pc against keepout-ca.
