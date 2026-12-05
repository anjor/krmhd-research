# Critic: the limit of T(N) from the crossover form, round 1

## Request

Round 1 of 2. Judge this number, which would go into the study's report: the limit c_∞ = T_∞/τ_nl obtained by fitting the form c_T(k_d) = 2c_∞ / [1 + √(1 + (k_c/k_d)^{4/3})] to the drain time c_T = T/τ_nl of the β_i = 0.3, M = 64 runs at 64³, 96³, 128³ and 256³, with k_d the mean k⊥ of the E_A dissipation spectrum. The study states c_∞ = 31.4, with 29.9–33.1 at Δχ² = 1 and 28.4–35.0 at Δχ² = 4.

Questions:
1. Do c_T(N), k_d(N) and the errors used come out of the raw data as stated?
2. Is the fit right: the best value, χ², and the profile intervals?
3. Does the stated interval express the uncertainty of the limit that these four points allow? Consider other forms that fit the same points.

Material:
- Fit: `studies/05-drain-time/derivations/crossover.py`.
- c_T(N) and its measurement: `studies/05-drain-time/derivations/t-series.md`, `t-series-check.py`, `t-series-route2.py`; block errors from `paper/phase-velocity-slices/data/h1_resolution_n.json` (`"0.3"` → `T_of_N` → `sigma`).
- k_d(N): `studies/05-drain-time/analysis/resolution_vs_n.py` and its output `resolution_vs_n.json`.
- Raw time series: `paper/phase-velocity-slices/data/<run ID>/<run ID>.npz` for the run IDs in `t-series.md`.
- The form's source: Donzis, Sreenivasan & Yeung (2005), eq. (3.1), as `lab/known-results.md` states it ("The residence time of a forced passive scalar").

Put your scripts in `studies/05-drain-time/reviews/2026-12-05-critic-crossover-r1/`. Return VERDICT SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.
