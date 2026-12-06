# Critic: the 64³ pilot tails and the number of tails the pass rule needs, round 1 of 2

## Request

Round 1 of 2.

Five forcing-off tails were run at 64³ from states of a passive-scalar control (s ≈ 0, M = 2): at each state the density (g₀) forcing is switched off, the Alfvénic forcing continues, and g₀ decays for 15 τ_A. The study compares the scalar's mean sink rate over ages 0–3 τ_A, ⟨γ_scalar⟩ = −ln S(3)/3, with the streaming moments' ⟨γ_streaming⟩ over the same ages, through r = ⟨γ_scalar⟩/⟨γ_streaming⟩ (`studies/05-drain-time/acceptance.yaml`, term `age_sink_match`; a match needs the 2σ interval of r inside 1 ± 0.10).

Questions:
1. Recompute from the raw time series the per-tail values of D⊥,₀(3)/ε and of T_ps D⊥,₀(3)/W₀(0), their relative scatter between tails, and ⟨γ_scalar⟩ with its error by route A (S(3) = ⟨D⊥,₀(3)⟩/ε) and route A′ (S(3) = T_ps ΣD_i(3)/ΣW₀,i(0)). What are they?
2. Is route A′ a consistent estimator of S(3) when the start states are drawn from the forced steady state? Is its error estimate (jackknife over tails, with T_ps's error added) sound for five tails?
3. Recompute the number of tails that gives σ_r ≤ 0.05 at 64³, 128³ and 256³ for each route, and σ_r for 5 and 10 tails, under the stated assumption that the per-tail scatter holds at every N. Does the arithmetic hold, and how uncertain are these counts given that the scatter comes from five tails?

Raw material:
- Tail runs (raw, git-ignored): `studies/05-drain-time/data/pilot/P1_pilot-tail-n64-t*/` (each holds `<run>.npz` with the time series under `ts__*`: `t`, `pWm` (W(m)), `acc_loss_eta` (accumulated perpendicular loss by m), `acc_sum_dt`; and `<run>.json`).
- Their configs: `studies/05-drain-time/configs/pilot_tail_n64_t*.yaml`; start states made by `studies/05-drain-time/code/tail_states.py` from P1's s = 0 run `paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/` (injection rate ε = 0.30519 and T_ps = 2.043 ± 0.06 τ_A as used; check them against that run's output).
- Measurement: `studies/05-drain-time/code/tail_sink.py` → `studies/05-drain-time/runs/pilot-tails-n64/tail_sink.json`.
- Streaming side: `studies/05-drain-time/code/age_fit_blocks.py` → `studies/05-drain-time/runs/age_fit_blocks.json`; `studies/05-drain-time/runs/age_fit.json`.
- Tail count: `studies/05-drain-time/derivations/tail-count.py`.

Put your scripts in `studies/05-drain-time/reviews/2026-12-06-critic-pilot-tails-r1/`.

## Report

VERDICT: SUPPORTED
Round: 1
Tested: (1) From the raw data of the five 64³ forcing-off tails: the per-tail values of D⊥,₀(3)/ε and T_ps·D⊥,₀(3)/W₀(0), their relative scatter between tails, and ⟨γ_scalar⟩ = −ln S(3)/3 with its error by route A (S = ⟨D(3)⟩/ε) and route A′ (S = T_ps·ΣD_i(3)/ΣW₀,i(0)). (2) Whether A′ is a consistent estimator and whether its error estimate is sound with 5 tails. (3) The tail counts that give σ_r ≤ 0.05 at 64³, 128³ and 256³, σ_r at n = 5 and n = 10, and how uncertain those counts are.
Given: the raw tail npz files in studies/05-drain-time/data/pilot/P1_pilot-tail-n64-t*/; the forced-run npz, its JSON and its snapshots in paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/; code/tail_sink.py and code/tail_states.py; configs/pilot_tail_n64_t020.yaml and control_s0_n128.yaml / control_s0_n256.yaml; runs/age_fit_blocks.json and runs/age_fit.json; runs/pilot-tails-n64/tail_sink.json and tail_sink.png; derivations/tail-count.py; acceptance.yaml.
Checks run: scripts are in studies/05-drain-time/reviews/2026-12-06-critic-pilot-tails-r1/
- forced.py: ε and T_ps from the forced run; W₀ at the start states. Over the gate window t ∈ [3.02, 103], ⟨inj_g⟩ = 0.30519, which matches the ε used exactly. T_ps = 2.043 equals ⟨W₀⟩/⟨D⊥,₀⟩ on that window (2.0434) and ⟨W₀⟩/⟨inj⟩ on t > 20 (2.0439). On the gate window, ⟨W₀⟩/⟨inj⟩ = 2.006. That window starts 3 τ_A after g = 0 at t = 0 (keep_g false), so it carries the spin-up. Each tail's W₀(0) matches the forced run's W₀ at its start time to within 0.6%.
- tails.py: my own D(τ), taken as the accumulated m = 0 loss differenced across [3 − h, 3 + h], and the sink check.
  - The sink is complete: the residual of the W₀ budget is about 1e-6 of W₀(0); there is no ν-loss or injection at m = 0, W₁/W₀ is about 4e-6, and −dW₀/dt at τ = 3 agrees with D(3) to within 2%.
  - With h = 0.1, D(3)/ε = [0.1385, 0.1662, 0.3864, 0.2123, 0.4048]: mean 0.262, relative scatter 0.479.
  - T_ps·D(3)/W₀(0) = [0.1715, 0.2036, 0.2586, 0.2210, 0.2870]: mean 0.228, relative scatter 0.199.
  - D(0..0.2)/ε has mean 0.98, consistent with S(0) = 1.
  - Route A: ⟨γ⟩ = 0.4470 ± 0.0729 by jackknife (0.0714 by the delta method), so r = 0.874 ± 0.146.
  - Route A′: ⟨γ⟩ = 0.4781, jackknife error 0.0290 (0.0280 by the delta method), 0.0306 with T_ps added, so r = 0.935 ± 0.069.
  - Changing h to 0.05 or 0.2 moves ⟨γ⟩ by less than 0.001. With h = 0.5 it moves by −0.017, which is curvature bias from the wide window.
- tps_err.py and tps_ratio.py: the error of T_ps. Block-mean W₀ over the global ε gives 4–8.5% relative. But the injection fluctuates by 8–19% between blocks, and its correlation with block W₀ is 0.56–1.0 (0.85–1.0 for blocks of 10 τ_A or longer); W₀ follows the injection. The right statistic is therefore the ratio W_b/inj_b. Its relative SE is 1.3–4.2% depending on the window and on blocks of 5–25 τ_A, mostly 2–3%. W_b/D_b gives 1.4–3.6%.
- count.py and count_sens.py: the tail counts recomputed from my values and from the student's, plus a χ²(4) analysis, a bootstrap, and sensitivity to e_st and e_T. I also ran derivations/tail-count.py (it only reads and prints).
Evidence:
Q1, recomputed against the student's figures:
- Per tail, my values agree with tail_sink.json to within 1% for four tails. For t103 they differ by 2%: 0.4048 against 0.4127, and 0.2870 against 0.2926. The cause is how the edges of the ±0.1 τ_A window are handled, while D oscillates on sub-τ_A scales.
- Scatter: 0.479 against 0.482 for A, and 0.199 against 0.203 for A′.
- ⟨γ⟩: A is 0.4470 ± 0.073 against 0.4446 ± 0.073; A′ is 0.4781 ± 0.031 against 0.4756 ± 0.032.
- r: A is 0.874 ± 0.146 against 0.869 ± 0.147; A′ is 0.935 ± 0.069 against 0.930 ± 0.070.
- All differences are below 0.003 in ⟨γ⟩, far inside the errors.
- The figure shows the same thing: at τ = 3 the five D/ε traces sit at about 0.14–0.41, around the streaming S(3) = e^(−1.534) = 0.216.

Q2, route A′:
- A′ is consistent. For stationary start states, E[D(3)] = ε̄·S(3) and E[W₀(0)] = ε̄·T_ps, so ΣD/ΣW₀ → S(3)/T_ps whatever ε̄ is. This needs D to be the whole sink of W₀, which I verified, and the tail flow to keep the forced run's statistics; the Alfvénic forcing continues with a fresh seed.
- The ratio bias is O(1/n). The delta method gives about +0.005 in ⟨γ⟩ for A′ and +0.008 for A, both negligible.
- One soft spot: 2.043 is ⟨W₀⟩/⟨D⟩, not ⟨W₀⟩/⟨inj⟩, on the gate window. The definition wants ⟨inj⟩, which gives 2.006 there because of the spin-up, but 2.044 on t > 20. Using 2.006 would raise r(A′) by about 0.012, which is within the stated error.
- The error recipe is sound as a standard error. The jackknife matches the delta method, 0.029 against 0.028. T_ps's 0.06 (2.9%) sits inside my ratio-block range of 1.3–4.2%. Adding it in quadrature is about right: the ratio D/W₀ barely correlates with the level of W₀ (ρ(D₃, W₀₀) = 0.988), so the T_ps error enters almost in full.
- Two limits with 5 tails:
  - The jackknife SE has 4 degrees of freedom. A ±2σ interval then covers about 88% under t₄, not 95%; the 97.5% quantile of t₄ is 2.78.
  - The SE itself is uncertain by roughly ×0.6 to ×2.9 at 95%.

Q3, tail counts:
- The arithmetic holds exactly. The formula σ_r = sqrt(e_S²/(3γ)² + e_st²) is right, because δ⟨γ⟩ = e_S/3.
- Tails needed for σ_r ≤ 0.05: route A needs 82, 319 and 172 at 64³, 128³ and 256³. Route A′ needs 21, ∞ and 84.
- σ_r at n = 5: route A gives 0.145, 0.198 and 0.258; route A′ gives 0.072, 0.096 and 0.116.
- σ_r at n = 10: route A gives 0.106, 0.144 and 0.183; route A′ gives 0.058, 0.077 and 0.087.
- My own scatter values give 81/314/170 for A and 20/∞/81 for A′.
- How uncertain the counts are:
  - Each count scales with x². From 5 tails, the χ²(4) 95% range of x² is 0.36× to 8.3× the estimate. With e_T fixed, that gives 30–675 for A and 8–172 for A′ at 64³; 115–2631 for A at 128³; and 62–1419 for A and 31–691 for A′ at 256³. The bootstrap range of x_A′ is 0.084–0.26.
  - At 128³ the streaming block error of 4.37% already sits near the limit. If the true e_st is 20% higher, no number of tails passes on either route; if it is lower, the counts fall to about 99 for A and 28 for A′.
  - Route A′ carries a second, unstated assumption: e_T = 0.0294 is borrowed from 64³ for every N. Finite counts need e_T < 0.053 at 64³, < 0.027 at 128³ and < 0.037 at 256³. So 128³ being infinite and 256³ needing 84 are knife-edge results: at 256³, e_T = 0.02 gives 43, e_T = 0.033 gives about 155, and e_T ≥ 0.037 gives ∞.
  - The 128³ and 256³ controls run 90 τ_A against 100 τ_A at 64³. Their e_T is unknown and could well be larger.
- Read the counts as order-of-magnitude only.
Not checked: the streaming ⟨γ_streaming⟩ and its block error. I checked only that 0.5114 is the 0–3 τ_A mean of the fitted γ(θ); I did not refit it or redo its blocks. Route B. Whether the per-tail scatter, or e_T, actually holds at 128³ and 256³; there are no data for that. The dollar costs in tail-count.py.
Ignored: the "verdict: inconclusive" fields in runs/pilot-tails-n64/tail_sink.json (I recomputed r myself). The "result" wording in the recent commit messages (not read).
