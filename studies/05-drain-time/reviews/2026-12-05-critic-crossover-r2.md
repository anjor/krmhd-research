# Critic: the limit of T(N) from the crossover form, round 2

## Request

Round 2 of 2. Judge this number, which would go into the study's report: what the drain time c_T = T/τ_nl of the β_i = 0.3, M = 64 runs at 64³, 96³, 128³ and 256³ says about its limit c_∞ = T_∞/τ_nl, from a fit of c_T(k_d) = 2c_∞ / [1 + √(1 + (k_c/k_d)^p)], with k_d the mean k⊥ of the E_A dissipation spectrum.

What changed since round 1 (`reviews/2026-12-05-critic-crossover-r1.md`): the exponent p is now free over 0.8–2 and profiled out with k_c; the error of c_T is the larger of the 4- and 5-block standard errors of 1/T at each N. The study now states: c_∞ ≥ 29.2 at Δχ² = 1 and ≥ 26.1 at Δχ² = 4, with no upper bound, so the four points do not show that T has a limit; with p fixed at 4/3, c_∞ = 31.6 (29.8–33.8 at Δχ² = 1).

Questions:
1. Are the errors and the fit right: the best value, the profile, and the lower bounds?
2. Do the stated bounds express what these four points allow about c_∞, given forms that fit them as well?

Material:
- Fit: `studies/05-drain-time/derivations/crossover-pfree.py`; the round 1 fit `crossover.py`.
- c_T(N) and its measurement: `studies/05-drain-time/derivations/t-series.md`, `t-series-check.py`; P1's 4-block errors in `paper/phase-velocity-slices/data/h1_resolution_n.json`.
- k_d(N): `studies/05-drain-time/analysis/resolution_vs_n.py`, `resolution_vs_n.json`.
- Raw time series: `paper/phase-velocity-slices/data/<run ID>/<run ID>.npz` for the run IDs in `t-series.md`.
- The form's source: `lab/known-results.md` ("The residence time of a forced passive scalar"), DSY (2005) eq. (3.1).

Put your scripts in `studies/05-drain-time/reviews/2026-12-05-critic-crossover-r2/`. Return VERDICT SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.
