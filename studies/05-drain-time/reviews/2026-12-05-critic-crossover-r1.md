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

## Report

VERDICT: REFUTED
Round: 1
Tested: The resolution limit c_∞ = T_∞/τ_nl at β_i = 0.3, M = 64. It comes from a weighted fit of c_T(k_d) = 2c_∞/[1 + √(1 + (k_c/k_d)^{4/3})] to four points (64³, 96³, 128³, 256³). The claimed values are c_∞ = 31.4, with 29.9–33.1 at Δχ² = 1 and 28.4–35.0 at Δχ² = 4, and the interval is offered as the uncertainty of the limit.
Given: studies/05-drain-time/derivations/crossover.py, t-series.md, t-series-check.py, t-series-route2.py; studies/05-drain-time/analysis/resolution_vs_n.py and resolution_vs_n.json; paper/phase-velocity-slices/data/h1_resolution_n.json; paper/phase-velocity-slices/analysis/h1_compare_m.py (block_inv_T, inv_T_se); the raw .npz files of the four runs; lab/known-results.md ("The residence time of a forced passive scalar"); acceptance.yaml.
Checks run (scripts in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-05-critic-crossover-r1/):
- recompute.py reads the raw npz files with my own code. The window is the final 50 τ_A. W is averaged by trapezoid, D⊥ is the accumulated loss divided by the accumulated dt, 1/T is the median over m = 2–16, τ_nl comes from the window means of k⊥,out and u_out, and k_d = Σn·n⁴E_A/Σn⁴E_A. Block errors are computed with 4, 5 and 8 blocks, both from 1/T alone and from c_T with τ_nl taken per block.
  - c_T: 13.152, 16.443, 18.420, 24.623.
  - k_d/k₁: 10.44, 16.76, 24.15, 55.36.
  - 4-block σ from 1/T: 0.266, 0.569, 0.625, 0.619. P1's values are 0.276, 0.604, 0.643, 0.616.
  - 5-block σ from 1/T: 0.605, 0.714, 0.590, 0.480.
  - 4-block σ from c_T with τ_nl per block: 0.392, 0.353, 0.709, 0.563.
- fits.py does a brute-force (c_∞, k_c) grid with a profile over k_c, then tries other error sets, other exponents, the same form against N, power laws, the log form and leave-one-out fits.
- pfree.py repeats the fit with the exponent p of the form left free.
- I also re-ran crossover.py as given: c_∞ = 31.38, k_c = 72.9, χ² = 0.74, intervals 29.9–33.1 and 28.4–35.0.
Evidence:
- Q1, the inputs: yes. c_T and k_d come out of the raw data to every printed digit. The σ values agree with P1's to within 5%.
  - Caveat 1: the 64³ σ is fragile. With 4 blocks it is 0.27; with 5 blocks it is 0.60, a factor of 2.2.
  - Caveat 2: σ leaves out τ_nl's block-to-block variation.
  - Caveat 3: each σ rests on 3 degrees of freedom.
  - These caveats move the best value very little (31.3–31.9). The Δχ² = 4 interval widens to as much as 27.2–37.6.
- Q2, the fit: yes. My independent grid gives c_∞ = 31.30, χ² = 0.746, 29.9–33.1 (Δχ² = 1) and 28.4–35.1 (Δχ² = 4).
  - The form follows correctly from DSY eq. (3.1) as known-results gives it. T u′/L = 1/[A(1 + √(1 + (B/R_λ)²))], so c_∞ = 1/(2A). R_λ ∝ k_d^{2/3} turns (B/R_λ)² into (k_c/k_d)^{4/3}.
  - The constant factors (τ_nl in place of L/u′, and whether the variance is defined with the factor 1/2) are absorbed into c_∞ and k_c.
- Q3, the interval: no, and this is why the verdict is REFUTED. The stated interval holds only if the exponent is exactly 4/3 and the variable is k_d. The four points do not fix either choice, and forms that fit as well or better put the limit well outside 28.4–35.0. Each line below is a fit to the same four points with P1's σ.
  - The study's form against k_d, p = 4/3: c_∞ = 31.3, χ² = 0.75.
  - The same form with p = 1: χ² = 0.54, c_∞ = 46.5 (41.5–53.2 at Δχ² = 1). Under the same twiddle mapping, an E_A ∝ k^{−α} spectrum gives p = 3 − α. The runs' own E_A slopes are −2.0 to −1.69 (resolution_vs_n.json), which give p ≈ 1.0–1.31. So p = 1 is no less physical than the 4/3 the study assumes.
  - The same form against N instead of k_d: χ² = 0.22, c_∞ = 38.6 (33.1–46.8 at Δχ² = 4).
  - p left free (0.8–2): best c_∞ = 36.5, χ² = 0.38. The interval is 29.3–200 at Δχ² = 1 and 26.3–1640 at Δχ² = 4, so in practice it is unbounded above.
  - Power law c_∞ − B k_d^{−q} with q free: best c_∞ ≈ 360, χ² = 0.59, and the interval is 34.8 to unbounded at Δχ² = 4.
  - Log form a + b ln k_d, which has no limit at all: χ² = 0.50, a better fit than the study's form.
  - Dropping the 256³ point moves the best value to 28.5 (22.6–40.2 at Δχ² = 4).
  - What these four points support is a lower bound of roughly 26–29 on c_∞. They do not determine the limit, or even show that one exists. The quoted ±3.5 reflects the choice of p = 4/3, not the data.
Not checked: whether R_λ ∝ k_d^{2/3} holds for hyper-diffusion with r = 2, or whether DSY's Sc = 1 Navier–Stokes form applies to the KRMHD moment cascade at all; I treated both only as assumptions behind the form. I did not check the 512³ prediction, the gate status of the runs, or the correlation time inside the blocks beyond comparing 4, 5 and 8 blocks.
Ignored: the docstring note in crossover.py that the mapping is "an assumption, unchecked", and the 512³ prediction it prints. Neither entered my checks.
