# Critic: T_ps of the passive-scalar controls at 128³ and 256³, round 1 of 2

## Request

Round 1 of 2.

Two passive-scalar controls (s ≈ 0, M = 2, 90 τ_A each) ran at 128³ and 256³, started from the end states of the β_i = 0.3 streaming runs with g reset to zero. The quantity is the scalar's residence time T_ps (τ_A), its free energy over its loss rate in the steady state, over the final 50 τ_A (the window of `acceptance.yaml`).

Questions:
1. What are T_ps and its error at 128³ and at 256³, recomputed from the raw time series? Do the two routes in the study (⟨W₀⟩/⟨D⊥,₀⟩, and the shell-summed W₀ over the injection rate) agree, and which error statistic is sound here?
2. Do the runs pass the gates of `acceptance.yaml` (energy conservation, balance, steady state, block check, k⊥ and Hermite resolution)? Give each value.
3. Is the window in the scalar's steady state? g starts at zero at t = 0.

Raw material:
- `studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703/` and `studies/05-drain-time/data/controls/P1_control-s0-n256_20261206_005701/`: each holds `<run>.npz` (time series under `ts__*`) and `<run>.json`.
- Configs: `studies/05-drain-time/configs/control_s0_n128.yaml`, `control_s0_n256.yaml`.
- Gate limits: `studies/05-drain-time/acceptance.yaml`; gate checker `lab/checks/gates.py`.
- The study's scripts: `studies/05-drain-time/derivations/t-ps-check.py`, `derivations/t-ps-route2.py`, `derivations/t-ps.md`, `code/block_tps.py`.

Put your scripts in `studies/05-drain-time/reviews/2026-12-06-critic-tps-controls-r1/`.

## Report

VERDICT: REFUTED
Round: 1
Tested: T_ps = ⟨W₀⟩/⟨D⊥,₀⟩ (τ_A) over the final 50 τ_A of the s ≈ 0, M = 2 controls at 128³ and 256³, with its error and its agreement with the second route (W₀/ε_g). I also tested whether both runs pass the acceptance.yaml gates, which they must for T_ps to count as a gated result. The T_ps arithmetic reproduces exactly. The verdict is REFUTED because both runs fail the steady_state gate on W, and the 256³ run also fails the block check on W₀/ε under the reading used before. No near_misses entry covers these two runs.
Given: data/controls/P1_control-s0-n128_20261206_005703/*.npz and *.json, data/controls/P1_control-s0-n256_20261206_005701/*.npz and *.json, configs/control_s0_n128.yaml, configs/control_s0_n256.yaml, acceptance.yaml, lab/checks/gates.py, derivations/t-ps-check.py, derivations/t-ps-route2.py, derivations/t-ps.md, code/block_tps.py
Checks run (scripts in studies/05-drain-time/reviews/2026-12-06-critic-tps-controls-r1/):
- recompute.py. Independent of P1's helpers. It recomputes T_ps by both routes, the budget, block statistics for 2, 4, 5, 8 and 10 blocks, every gate, and 5 τ_A bin means of W₀, D⊥,₀ and ε over 0–90.
- errors.py. Blocking (Flyvbjerg–Petersen) of the linearised ratio x = W_b/⟨W⟩ − D_b/⟨D⟩, window 50 against 75, T_ps on sliding 50 τ_A windows, and the rise of W₀ from g = 0.
- acf_ratio.py. Integrated autocorrelation time of x on 0.125 τ_A bins built from the accumulated loss, with a Sokal window and with a fixed maximum lag.
- For comparison I also ran the study's own scripts: gates.py (--steady-tol 0.15 --steady-window 50 --m-tol 0.02), block_tps.py with width 50, t-ps-check.py --width 50 and t-ps-route2.py --width 50. Their output matches mine.
Evidence:
Q1, T_ps. Window: 128³ t = 40.001–90, 256³ t = 40.014–90.
- 128³:
  - ⟨W₀⟩ = 0.79312, and the shell-summed W₀ gives the same value to 5 digits.
  - ⟨D⊥,₀⟩ = 0.30084, ε_g = 0.30498, D_ν,₀ = 0.
  - Route 1 gives T_ps = 2.636. Route 2 gives 2.600.
- 256³:
  - ⟨W₀⟩ = 0.92917, ⟨D⊥,₀⟩ = 0.29275, ε_g = 0.29683.
  - Route 1 gives T_ps = 3.174. Route 2 gives 3.130.
- The budget ε − D⊥,₀ − dW₀/dt closes to 1.8e-6 of ε at 128³ and 2.6e-6 at 256³. g₁ and g₂ hold 1.3e-6 and 1.6e-6 of W.
- The routes differ by 1.4% at both N. That gap is exactly the storage term (dW₀/dt)/ε = +1.4%, well inside the error, so the routes agree.
- Sound error: the 4-block SE of the route-1 block ratios.
  - 128³: ±0.087 (3.3%), block values [2.87, 2.55, 2.66, 2.47].
  - 256³: ±0.085 (2.7%), block values [3.41, 3.09, 3.03, 3.12].
  - Two independent checks bracket it. Blocking of x plateaus at 2.4–3.1% relative (128³) and 2.3–2.9% (256³). The windowed ACF gives 2.5–3.1% (128³, τ_int ≈ 0.4–0.65 τ_A) and 2.7–3.4% (256³, τ_int ≈ 0.6–0.95 τ_A). That is 0.065–0.082 absolute at 128³ and 0.087–0.107 at 256³.
  - The ratio is well behaved because the block W₀ and D⊥,₀ are strongly correlated: r = 0.85 at 128³ and 0.98 at 256³.
  - With 4 blocks the SE has only 3 degrees of freedom, so it is itself uncertain by about 40%. At 256³ a conservative figure is about 0.10.
- Statistics that are not sound:
  - The per-sample SE, about 0.9% relative, underestimates the error about 3×.
  - The SE of W₀ alone does not plateau. It is still rising at 8 τ_A blocks (4.8% and 5.8%).
  - Route 2's block SE (0.095 at 128³; 0.13–0.17 at 256³) is noisy because injection does not track W₀ on block scales. It also depends on where the block edges fall: at 256³ the block-check value is 0.218 with edges from 40.000 and 0.244 with edges from 40.014.
- Window sensitivity: a 75 τ_A window gives 2.605 at 128³ and 3.118 at 256³, within 1 SE. Of the 26 overlapping 50 τ_A windows starting at t = 15…40, the final window gives the highest T_ps at both N. The range is 2.584–2.636 at 128³ and 3.117–3.174 at 256³, about 2%, which is below 1 SE.
Q2, gates. Limits are those of acceptance.yaml; my values are listed as 128³ / 256³.
- energy_conservation: E_A 1.34e-3 / 2.03e-3, W 8.4e-8 / 2.3e-7. PASS (limit 0.01).
- energy_balance: E_A 0.0099 / 0.0080, W 0.0136 / 0.0137. PASS (limit 0.05).
- steady_state:
  - E_A 0.112 / 0.113 passes, but W fails. W is 0.169 / 0.185 sample-weighted and 0.169 / 0.187 time-weighted, against a limit of 0.15. FAIL at both N.
  - acceptance.yaml has no near-miss entry for either run.
- block_check (limit 0.20, 4 blocks):
  - T_ps (W/D): 0.151 / 0.121.
  - W₀/ε: 0.177 / 0.244, or 0.218 with block_tps.py's edges.
  - E_A: 0.078 / 0.105.
  - The near_misses entry for P1's 64³ control was accepted on T_ps, W₀/ε and E_A. On that reading 128³ passes and 256³ FAILS on W₀/ε.
  - If "the averages used" means W₀ and D⊥,₀ separately: W₀ is 0.270 / 0.305 and D⊥,₀ is 0.232 / 0.198. Then both runs fail.
- kperp_resolution: E_A 7.5e-5 / 1.55e-4, W 2.5e-5 / 6.2e-5. PASS (limit 1e-3).
- hermite_resolution: 1.9e-15 / 4.0e-15. PASS (limit 0.02), but the setup forces this result. At s ≈ 1e-4, g₁ and g₂ hold about 1e-6 of W, so this gate cannot fail.
- gates.py computes the quantities acceptance.yaml names and compares them with its limits. The block check is not in gates.py; only block_tps.py computes it.
Q3, steady state of the scalar.
- After the start from g = 0, W₀ reaches the window mean by t ≈ 6–8 τ_A: 0.50 of the mean at t = 2 and 1.41 at t = 8 at 128³; 0.94 of the mean at t = 8 at 256³.
- The window starts 12–15 T_ps after the start, so whatever is left of the start-up is of order e^-12.
- From 15 to 90 τ_A the 5 τ_A bin means fluctuate without drift: 0.68–0.98 at 128³ and 0.69–1.19 at 256³.
- Over the window the linear trend is +8% of the mean at 128³ and −18% at 256³. The signs are opposite, and both are consistent with noise, since τ_int(W₀) ≈ 5–7 τ_A leaves about 4 independent samples in the window.
- The mean over 15–40 (0.83 / 0.90) matches the window mean (0.79 / 0.93).
- So the window is past the start-up. The steady_state failure comes from the large slow fluctuations of W (std/mean 0.17–0.19), not from start-up left in the window.
Not checked:
- Time-step dependence. That would need new runs.
- Convergence in N. T_ps rises 2.04 (64³, the value quoted in t-ps-check.py's docstring, not rechecked) → 2.64 → 3.17, so each value holds only at its own N.
- Whether the 0.15 steady-state limit should be waived for these runs, as it was for the 64³ control. That decision belongs to the PI.
- Which averages the block_check means. acceptance.yaml does not say, so I report both readings.
- The mismatch between the 75 τ_A window in configs and t-ps.md and the 50 τ_A window of the request is bookkeeping. I only checked that the number changes by at most 1.8%.
Ignored: the commit title "the budget is overspent", the comments in the configs that predict the result ("about 4 T_ps", the 64³ fluctuation figures), and the gate values and outcome recorded in the run JSONs (recomputed, not trusted). I did not read the request file in reviews/ outside my folder.
