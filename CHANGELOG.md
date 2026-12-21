# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `dilution_audit.pc`: 2D Pc in the encounter plane (circle, square, equal-area square), CARA-style covariance remediation, maximum Pc over covariance scale, signed dilution coordinate, Monte Carlo Pc with standard error.
- G1 fixture from NASA CARA_Analysis_Tools (11 Alfano 2009 cases and the Omitron case) and its build script; G2 agreement tests against pyrmathconjunction and keepout-ca (`[oracle]` extra, separate CI job); G3 Monte Carlo agreement and property tests.
- Pre-registration: baseline grid, ρ, δ, precision targets, rare-event sampling and the second generator are now specified.
- Package skeleton (`src/dilution_audit`), CI (Python 3.11–3.13, Linux and macOS), lint and type checks.
- Pre-registration draft (`prereg/HYPOTHESES.md`), roadmap with validation gates, decision records.

### Fixed
- Pc could come out at half its true value when sigma was below about 2e-4 of the hard-body radius, the range that clipped covariances fall in.
- A clipped covariance could stay non-positive definite after rounding and raise an error (found with NASA CARA's `testNonPositiveDefinite` case, now part of G1).
- An exact direct hit returned NaN; it now returns a finite Pc. Zero relative velocity now raises `ValueError`.
- G2 now also checks maximum Pc against keepout-ca.
