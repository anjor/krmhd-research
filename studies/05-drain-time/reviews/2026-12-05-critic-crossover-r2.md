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

## Report

VERDICT: REFUTED
Round: 2
Tested: What the four points c_T = T/τ_nl (β_i = 0.3, M = 64, at 64³, 96³, 128³ and 256³) say about the limit c_∞, using the fit c_T(k_d) = 2c_∞/[1 + √(1 + (k_c/k_d)^p)] with p free over 0.8–2. The error on each point is c_T times the larger of the 4-block and 5-block relative standard errors of 1/T. The study claims:
- c_∞ ≥ 29.2 at Δχ² = 1 and c_∞ ≥ 26.1 at Δχ² = 4.
- There is no upper bound, so the points do not show that T has a limit.
- With p fixed at 4/3, c_∞ = 31.6, with 29.8–33.8 at Δχ² = 1.

Given:
- studies/05-drain-time/derivations/crossover-pfree.py and crossover.py
- t-series.md
- analysis/resolution_vs_n.json
- the round 1 record reviews/2026-12-05-critic-crossover-r1.md and its folder
- the raw .npz files of the four runs in paper/phase-velocity-slices/data/

Checks run (scripts in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-05-critic-crossover-r2/):
- crossover-pfree.py as given: best c_∞ = 40.8 at p = 1.06, χ² = 0.26. The Δχ² = 1 range is 29.2–271.3 and the Δχ² = 4 range is 26.1–4713. With p = 4/3: 31.6, with 29.8–33.8 (Δχ² = 1) and 28.1–36.4 (Δχ² = 4).
- errs.py is my own reading of the raw .npz files:
  - The time base is acc_sum_dt, which equals diff(t) exactly.
  - W is a trapezoid average, D⊥ is the accumulated loss divided by the accumulated dt, and 1/T is the median over m = 2–16.
  - Block errors are computed for 3, 4, 5, 6 and 8 blocks, both from 1/T alone and from c_T with τ_nl taken per block.
  - c_T = 13.152, 16.443, 18.420, 24.623 and k_d/k₁ = 10.44, 16.76, 24.15, 55.36.
  - Relative standard errors with 4 and 5 blocks: 64³ 0.0210/0.0476, 96³ 0.0367/0.0458, 128³ 0.0348/0.0327, 256³ 0.0251/0.0203.
  - So σ = 0.626, 0.754, 0.641, 0.618; the student has 0.629, 0.751, 0.643, 0.616.
- fit.py does a brute-force profile with no optimiser: a grid over c_∞, ln(k_c^p) and p, with the scale factor solved exactly. It also tries other ranges of p, other error sets, other saturating forms, and leave-one-out fits.
- expcheck.py cross-checks the exponential form by scipy least_squares.

Evidence:
- Q1, the errors and the fit: they are right.
  - The errors and inputs reproduce to 0.5%.
  - My grid gives best c_∞ = 40.85, p = 1.06, χ² = 0.263. The lower bounds are 29.3 (Δχ² = 1) and 26.1 (Δχ² = 4). With p = 4/3: 31.8, with 29.9–34.0. These agree with the stated numbers to within about 0.2, which comes from block-edge placement.
  - The lower edges fall inside the p range (p = 1.46 and 1.80), not on its limit. Widening p to 0.8–4 or 0.8–8 leaves them unchanged.
  - The Δχ² = 1 upper edge of about 264–271 exists only because p ≥ 0.8. With p ≥ 0.5 it is open. So "no upper bound" is a fair summary.
- Q2, whether the bounds express what the four points allow: they do not, and this is the reason for the verdict. The lower bounds hold only for this form, as round 1 found for the interval. The upper side is fine.
  - The exponential approach c_∞ − B exp(−k_d/k₀) has three parameters, as the p-free form does. It fits the same points as well: χ² = 0.42 against 0.26, a difference of only 0.16.
  - Its profile gives c_∞ ≥ 25.9 at Δχ² = 1 and ≥ 24.5 at Δχ² = 4.
  - The scipy check confirms it: χ² = 0.92 at c_∞ = 26.3. That is below the p-free form's own Δχ² = 1 threshold of 1.26, so c_∞ ≈ 26 is allowed at Δχ² = 1 by a form that fits equally well. The study's claim is c_∞ ≥ 29.2.
  - A stretched exponential with fixed scale and free stretch gives ≥ 26.5 (Δχ² = 1) and ≥ 24.1 (Δχ² = 4), with χ² = 0.47.
  - Even within the study's own form, other reasonable error sets move the bounds down:
    - the largest relative error over 3–8 blocks gives 28.0 and 25.1;
    - errors from c_T with τ_nl per block give 27.8 and 25.3.
  - A lower bound the points support for any of these forms is about 24.5–26, which is about the 256³ value (24.6), and only if c_T keeps rising with N. The figure 29.2 is not form-free and should not be quoted as what the four points allow.
  - The study's other conclusions hold under every form I tried:
    - There is no upper bound: the power law c_∞ − B k_d^(−q) gives a best value of 707.
    - The log form, which has no limit, fits with χ² = 0.47.
    - The four points do not show that T has a limit.
  - Leave-one-out fits: dropping 256³ lowers the bounds to 20.1 and 18.9, so the bound rests on that one point.

Not checked:
- Whether DSY eq. (3.1) or the mapping R_λ ∝ k_d^(p/2) applies to r = 2 hyper-diffusion in KRMHD. I treated it as an assumption.
- Correlation inside blocks beyond comparing block counts.
- Each block error rests on 3–4 degrees of freedom, so the Δχ² thresholds are only approximate.

Ignored: the study's statement that "the four points do not show that T has a limit". I tested it as part of the claim and did not take it as given. I did not read reviews/2026-12-05-critic-crossover-r2.md, which sits outside my folder.
