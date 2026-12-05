# Critic: T(N) and m_*(N) at β_i = 0.3, round 1 of 2

## Request

Round 1 of 2. Are the numbers the two scripts print, T, τ_nl, c_T = T/τ_nl and m_* for four runs, what the definitions in the steps file give from the runs' raw time series? Do the two fitted forms of T/τ_nl against N, and their predictions at N = 512, follow from those numbers and the stated errors?

- Steps: `studies/05-drain-time/derivations/t-series.md`.
- Route 1: `studies/05-drain-time/derivations/t-series-check.py`. Route 2: `studies/05-drain-time/derivations/t-series-route2.py`. Run both from the repository root with `uv run python <script>`.
- Raw data: `paper/phase-velocity-slices/data/<run ID>/<run ID>.npz` and `.json` for the four run IDs in the steps file (git-ignored, present on this machine). The block errors of T/τ_nl used in step 8 are in `paper/phase-velocity-slices/data/h1_resolution_n.json` (`0.3` → `T_of_N` → `sigma`).
- The dissipation operator the steps rely on: `.venv/lib/python3.13/site-packages/krmhd/timestepping.py`, around lines 420–430 and 595–610.
- Your folder for scripts: `studies/05-drain-time/reviews/2026-12-05-critic-t-series-r1/`.

Return VERDICT SUPPORTED, REFUTED or INCONCLUSIVE, with the numbers you recomputed.

## Report

VERDICT: SUPPORTED
Round: 1
Tested: For each of the four β_i = 0.3 runs (64³, 96³, 128³, 256³), I checked T, τ_nl, c_T = T/τ_nl and m_* against the definitions in `t-series.md` steps 1–6. Those definitions are: a time-weighted average over the final 50 τ_A; 1/T as the median over m = 2..16 of D⊥(m)/W(m), with D⊥ = 2η Σ_k (k⊥/k_max)^{2r} p_m|g_m(k)|², η = 300, r = 2 and k_max² = 2[(N−1)//3 · 2π]²; τ_nl = 1/(⟨k⊥,out⟩⟨u_out⟩); and m_* = ℓ_*²/2 from a line fit of ln[W√(2m)] against √(2m) over m = 2..32. I then checked whether the step-8 weighted fits, the log form a + b ln(N/64) and the levelling-off form T_∞ − B(N/64)^{−2/3}, and their N = 512 predictions follow from those c_T values and the block errors σ = [0.276, 0.604, 0.643, 0.616].
Given: studies/05-drain-time/derivations/t-series.md, t-series-check.py, t-series-route2.py; the four runs' `.npz`, `.json` and `snap_*.npz` files under paper/phase-velocity-slices/data/; h1_resolution_n.json; krmhd/timestepping.py lines 420–430 and 595–610 (inside `_gandalf_step_lawson_rk4_jit`, which matches the runs' `scheme: lawson_rk4`); h1lib.fit_decay, time_average and window_slice, and h1_compare_m.py's block_inv_T, read only to see how σ was made.
Checks run (scripts in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-05-critic-t-series-r1/):
- `recompute.py` uses its own windows, weights and fits, and none of P1's helpers. Key output:
  - Windows: t = 16.02–66.0 at 64³ to 128³ and 10.03–60.0 at 256³. Σacc_sum_dt equals the window length.
  - ts__pWm = p·Wm exactly, and Σ_shells Wmk = pWm to 1e-15.
  - T from the accumulated exact loss: 1.9701, 2.4789, 2.8381, 3.8890.
  - T from the sampled instantaneous-rate formula: 1.9872, 2.4951, 2.8537, 3.9042.
  - τ_nl: 0.14979, 0.15076, 0.15408, 0.15795. The average of the product instead differs by ≤0.2%.
  - c_T: 13.152, 16.443, 18.420, 24.623.
  - m_*: 25.66, 40.81, 46.94, 85.97.
  - Dissipation law checked on the last 3-D snapshot of each run. I computed D⊥(m)/W(m) directly from g(k) with k_max² = 2[(N−1)//3 · k₁]², η = 300 and r = 2, and compared it with ts Dperp/pWm at the nearest sample. Over m = 2..16 they agree to 0.5% (64³), 2.0% (96³, with the sample 0.015 τ_A off the snapshot) and 1.1% (128³). There is no snapshot at 256³. A wrong k_max convention would give a factor of about 4.
  - Route 2's shell placement: with integer shells I get T = 2.029, 2.523, 2.873, 3.913, which is route 2's output. Averaging (k⊥/k_max)⁴ over the modes of each shell gives 1.954, 2.475, 2.841, 3.901.
- Step 8 in `recompute.py`, my own normal equations:
  - Log form: a = 13.119, b = 8.178, χ² = 0.41 on 2 dof, 512³ prediction 30.12 ± 0.85.
  - Levelling-off form: T_∞ = 30.730, B = 17.751, χ² = 7.28 on 2 dof, 512³ prediction 26.29 ± 0.65.
  - Gap between the two predictions: 3.83.
  - With the instantaneous-rate D⊥: 30.21 and 26.38.
- `blocks.py`:
  - It reproduces the given σ exactly with 4 equal blocks of 1/T: 0.276, 0.603, 0.641, 0.616.
  - Other block counts give σ(64³) = 0.45–0.63 and σ = 0.48–0.79 elsewhere.
  - Fit-range sensitivity of m_* and of the step-7 ratio q, and local m_* over thirds of the fit range (results under Evidence).
- `fit_sens.py`: step 8 with σ from 8 blocks, 10 blocks and a uniform 0.6. The log form predicts 30.03–30.20 and the levelling-off form 26.00–26.58. With the 64³ point taken from the last three blocks only (c_T = 13.40), they predict 29.90 and 26.15.
Evidence:
- Route 1's printed T, τ_nl, c_T and m_* match my independent recomputation to every printed digit. The stored D⊥ diagnostic matches a direct evaluation of the step-3 operator on the 3-D fields to within 2%.
- Step 3 has two readings: the instantaneous-rate formula and the exact per-step loss that route 1 uses. They differ by 0.9% in T at 64³ and 0.4% at 256³, well inside the block errors.
- Route 2's m_* and τ_nl are identical to route 1's. Its T is biased high by +3.0%, +1.8%, +1.2% and +0.6% (c_T 13.545 against 13.152 at 64³, about 1.4σ). The cause is putting every shell at its integer k⊥ while (k⊥/k_max)⁴ is convex. It is an approximation of the definition, as the script says, not an independent reproduction of it. Step 8 uses route 1's values, so this bias does not reach the fits.
- The step-8 coefficients, χ², predictions and σ₅₁₂ follow exactly from the stated numbers and errors. They are robust to the choice of block count: the log form gives 30.0–30.2 and the levelling-off form 26.0–26.6.
- Three caveats bear on how the gap is read:
  - The levelling-off form fits poorly (χ² = 7.28 on 2 dof, p = 0.026), so its σ₅₁₂ of 0.65 is understated. Scaled by √(χ²/dof) it is 1.23.
  - The 512³ point error of 0.62 is an assumption borrowed from the 256³ block error. Block errors from 4 blocks are themselves uncertain by roughly 40%; the 64³ error runs from 0.28 to 0.63 depending on the block count.
  - The gap of 3.83 is 3.1σ of the combined uncertainty unscaled and 2.4σ with the scaled levelling-off error, not the 6σ that comparing it with 0.62 alone suggests.
- Not asked, but relevant to step 7:
  - The ratio q = [m_*(N)/m_*(64)]/[T(N)/T(64)]² is 1.004, 0.881 and 0.860. Step 7 expects agreement to about 7%; route 1's check uses a 15% band.
  - q depends strongly on the fit range. At 256³ it is 1.110 for m = 2..24, 0.655 for 2..40 and 0.778 for 4..32.
  - W(m)√(2m) is far from a single exponential in √(2m). The local m_* over m = 2–8, 8–18 and 18–32 is 56, 27, 16 at 64³ and 764, 101, 32 at 256³. The m_* values are what the definition gives, but the definition is strongly range-dependent.
- The first quarter of the 64³ window (t = 16–28.5) has T = 1.85, against about 2.01 in the other three quarters. That suggests a residual transient. Removing it moves c_T(64) to about 13.40 and the predictions by at most 0.2.
Not checked:
- At 256³ there is no `snap_*.npz` in the local data directory, so the D⊥ diagnostic was not checked against a 3-D field there. I relied on the sampled-versus-accumulated agreement (0.4%).
- I did not check whether forcing or other modes outside the 2/3 box change the shell averages. I did not check the claims in step 7 that κ₁ is 1.10–1.14 k₁ and that s = β_i^{1/2}; they come from P1 and are outside the raw data.
- No time-step or resolution dependence beyond the four given N.
Ignored: route 1's PASS lines and the targets they compare with: "paper's 26 and 86" for m_*, P1's recorded C values, and the 0.85–1.15 band. I also set aside the commit message "T(N) and m_*(N) by two routes", the meaning the steps file gives to the 512³ gap ("says whether such a point can tell them apart"), and the h1_resolution_n.json fields beyond `sigma` (holdout z-scores, rms_rel). I did not read the sibling file reviews/2026-12-05-critic-t-series-r1.md or the other review.
