# Critic: T_ps at 128³ and 256³ from the passive-scalar controls, round 2

## Request

Round 2 of 2.

Two passive-scalar controls (s ≈ 0, M = 2, 90 τ_A each) ran at 128³ and 256³, started from the end states of the β_i = 0.3 streaming runs with g reset to zero. The quantity is the scalar's residence time T_ps (τ_A), its free energy over its loss rate in the steady state, over the final 50 τ_A (the window of `acceptance.yaml`).

Questions:
1. What are T_ps and its error at 128³ and at 256³, recomputed from the raw time series? Do the two routes in the study (⟨W₀⟩/⟨D⊥,₀⟩, and the shell-summed W₀ over the injection rate) agree, and which error statistic is sound here?
2. Do the runs pass the gates of `acceptance.yaml` (energy conservation, balance, steady state, block check, k⊥ and Hermite resolution), with its `near_misses`? Give each value.
3. Is the window in the scalar's steady state? g starts at zero at t = 0.

What changed since round 1 (`reviews/2026-12-06-critic-tps-controls-r1.md`): `acceptance.yaml` now lists near misses for these two runs (steady state of W at both N, the block check on W₀/ε at 256³), accepted at the PI's check-in of 6 December, and its `block_check` term names the averages the check is read on. The raw data, configs and scripts are unchanged. The study's run IDs are `05_control-s0-n128_20261206_005640` and `05_control-s0-n256_20261206_005640`; their raw folders are named below.

Raw material:
- `studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703/` and `studies/05-drain-time/data/controls/P1_control-s0-n256_20261206_005701/`: each holds `<run>.npz` (time series under `ts__*`) and `<run>.json`.
- Configs: `studies/05-drain-time/configs/control_s0_n128.yaml`, `control_s0_n256.yaml`.
- Gate limits and near misses: `studies/05-drain-time/acceptance.yaml`; gate checker `lab/checks/gates.py`.
- The study's scripts: `studies/05-drain-time/derivations/t-ps-check.py`, `derivations/t-ps-route2.py`, `derivations/t-ps.md`, `code/block_tps.py`.
- Round 1's scripts, which you may reuse: `studies/05-drain-time/reviews/2026-12-06-critic-tps-controls-r1/`.

Put your scripts in `studies/05-drain-time/reviews/2026-12-07-critic-tps-controls-r2/`.

## Report

VERDICT: SUPPORTED
Round: 2
Declined: Whether the near misses were properly accepted, and whether the IDs in acceptance.yaml (`05_control-s0-n128/n256_20261206_005640`) are the right names for the raw folders (`P1_control-…_005703/_005701`), are bookkeeping or process, which the critic does not judge. I judged only the near-miss values.

Tested: (1) T_ps, the residence time of the passive scalar. It is the time-weighted ⟨W₀⟩ over the final 50 τ_A divided by the mean hyper-diffusive loss of g₀ over the same window (route 1). It is set against ⟨Σ_k W₀(k)⟩ divided by the mean injection into g₀ (route 2). I also tested its error at N = 128 and N = 256, and which error statistic is sound. (2) The acceptance.yaml gates on the 40–90 τ_A window and the near-miss values listed for these runs. (3) Whether the window sits in the scalar's steady state after g was reset to zero at t = 0.

Given: the two raw files, `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703/*.npz|.json` and `.../P1_control-s0-n256_20261206_005701/*.npz|.json`; `configs/control_s0_n128.yaml` and `control_s0_n256.yaml`; `acceptance.yaml`; `lab/checks/gates.py`; `h1lib.gate_energy_balance`; `derivations/t-ps-check.py`, `t-ps-route2.py` and `t-ps.md`; `code/block_tps.py`; the round 1 scripts, which I read but did not reuse.

Checks run: all three scripts are in `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-critic-tps-controls-r2/`. They are my own, read only the raw `ts__*` arrays, and use no P1 or h1lib code.
- `r2.py`: both routes at 50 and 75 τ_A; block statistics for 4, 5, 8 and 10 blocks; ACF errors; every gate; W₀, D⊥,₀ and ε in 5 τ_A bins; the trend of W₀.
- `r2b.py`: the transient budget, which tests which W₀ normalisation the accumulators close on; jackknife over 4 to 20 blocks; Sokal-window τ_int; the lag of D⊥ behind W₀; the shape of the k⊥ truncation.
- `r2c.py`: how the W₀/ε block check depends on where the block edges sit.
- For comparison only, I ran the study's own `t-ps-check.py --width 50`, `t-ps-route2.py --width 50`, `block_tps.py 50` and `gates.py --steady-tol 0.15 --steady-window 50 --m-tol 0.02`. They give my numbers to 4 digits.

Evidence:

1. T_ps over the window 40–90 τ_A (Tw = 50.0):
   - 128³: ⟨W₀⟩ = 0.79312, D⊥,₀ = 0.30084, ε_g = 0.30498, D_ν,₀ = 0. Route 1 gives 2.636; route 2 gives 2.601 (−1.4%).
   - 256³: ⟨W₀⟩ = 0.92917, D⊥,₀ = 0.29275, ε_g = 0.29683. Route 1 gives 3.174; route 2 gives 3.130 (−1.4%).
   - Over 75 τ_A, the window that `t-ps.md` uses, route 1 gives 2.605 and 3.118. Both agree with the 50 τ_A values within the error.
   - The two routes do agree, but they are not independent. Σ_k Wmk[:,:,0] equals pWm[:,0] at every sample to 2e-15, so the two routes share the numerator exactly. Their 1.4% gap is exactly the storage term dW₀/dt / ε = +4.1e-3 / 0.30. Their agreement therefore tests the budget and not W₀. The budget itself closes: ε − D⊥ − D_ν − dW₀/dt = 1.8e-6 and 2.6e-6 of ε.
   - The normalisation is right. From t = 0 to 10 at 128³, the integral of (inj − loss) is 0.89854 and pWm₀ changes by 0.89853. The unweighted Wm₀ changes by 1.625, a factor 1/p₀ = 1.809 too large. So T_ps = pWm₀/D⊥ has no stray p₀ factor.
   - Route 1 is T_ps defined as an energy e-folding time; the amplitude e-folding time would be 2T_ps.

   The error of T_ps (route 1):
   - The study's figure, the standard deviation of 4 block ratios over √4, gives 0.087 (128³) and 0.085 (256³).
   - A jackknife of the whole-window ratio gives a stable plateau: 0.057–0.081 over 4 to 20 blocks at 128³, and 0.082–0.114 at 256³.
   - An ACF on the linearised ratio series W/⟨W⟩ − D/⟨D⟩ gives τ_int 0.8–1.9 τ_A, against 2.7–7 τ_A for W₀ alone. Since D⊥ lags W₀ by only 0.7–0.8 τ_A, much of the W₀ fluctuation cancels in the ratio. The relative error is 3.6–4.3% at 128³ (0.094–0.114) and 3.8–4.8% at 256³ (0.12–0.15).
   - So the 4-block value is right at 128³ but sits at the low end at 256³, about 0.6–0.7 of the ACF figure. With 3 degrees of freedom, the 4-block error is itself uncertain by about ±40%.
   - The sound statistic is a route-1 error from a jackknife with at least 8 blocks, or from the ACF. Defensible values are T_ps = 2.64 ± 0.11 at 128³ and 3.17 ± 0.15 at 256³ (upper ACF).
   - Route-2 block errors are not sound. The injection per sample interval is white noise with std 0.84–0.86 against a mean of 0.30, and blocks of 12.5 τ_A are not in balance. At 256³ its 4-block jackknife is 0.163, against 0.093 for route 1.
   - Not asked, but relevant to T_ps(N): the difference is 0.54. That is 4.4σ with jackknife errors and 2.8–3.1σ with ACF errors.

2. Gates, on the final 50 τ_A (128³ / 256³):
   - Energy conservation passes. |err|/inj is 1.34e-3 / 2.03e-3 for E_A and 8.4e-8 / 2.3e-7 for W (limit 0.01).
   - Energy balance passes. |⟨inj⟩ − ⟨diss⟩|/⟨inj⟩, the form acceptance.yaml names and h1lib computes, is 0.0099 / 0.0080 for E_A and 0.0136 / 0.0137 for W (limit 0.05).
   - Steady state passes on E_A, at 0.112 / 0.113. It fails on W, at 0.169 / 0.185 (limit 0.15). These equal the near-miss values 0.169 and 0.185.
   - Block check, (max − min)/mean over 4 blocks on the named averages, passes. It is 0.151 / 0.121 on T_ps and 0.078 / 0.105 on E_A (limit 0.20). The near miss's "T_ps 0.12" checks out.
   - The W₀/ε near miss of 0.244 at 256³ is reproduced, but it depends on where the blocks start. Starting at t = 40.000 gives 0.218, at 40.014 (the first sample) 0.244, at 40.1 0.202 and at 39.9 0.224. W/D stays at 0.119–0.123 throughout. The comment in acceptance.yaml says the 0.218–0.244 spread is by block count. In fact it comes from shifting the block edges by one sample; 5 blocks give 0.190–0.199.
   - k⊥ resolution passes. The fraction in shells n ≥ nmax (42 / 85) is 7.5e-5 / 1.5e-4 for E_A and 2.5e-5 / 6.2e-5 for W (limit 1e-3). This is a real test: the truncation is square, energy is present out to shells 59 / 120, and the spectrum falls smoothly through nmax.
   - Hermite resolution passes at 1.9e-15 / 4.0e-15 (limit 0.02), but the setup forces this. With s ≈ 0, g₁ and g₂ hold 1e-6 of W, so the gate says nothing about Hermite resolution.

3. Steady state of the scalar:
   - g starts at zero. W₀ averages 0.36 / 0.39 over 0–5 τ_A and is already 0.84 / 0.79 over 5–10. D⊥ reaches about 0.29 by 5–10.
   - The window opens at t = 40, which is at least 12 T_ps after the reset. An exponential fill would be complete to about 1e-6 by then.
   - Inside the window the 5 τ_A bins fluctuate without a monotonic rise. The W₀ trend over the window is +8% at 128³ and −18% at 256³. That second figure is a hump at 35–55 τ_A, not an approach from zero, and with W₀'s τ_int of 4–7 τ_A the window holds only about 4–6 independent samples of W₀.
   - T_ps in the two halves of the window is 2.71 / 2.57 at 128³ and 3.27 / 3.08 at 256³, within about 2 standard errors of a half. Extending the window back to 15 τ_A changes T_ps by −1.2% and −1.8%.
   - So the window is in the scalar's statistical steady state. The W fail of the steady-state gate reflects real, slow fluctuation of W₀ (std/mean 0.17–0.19), not a start-up transient.

   A gap in the code: no study script computes the 4-block E_A block check that acceptance.yaml now names. `block_tps.py` computes T_ps and W/ε, and it prints but does not compare with the limit. I computed the E_A values myself (0.078 / 0.105, pass).

Not checked: dependence on the time step (no runs at another dt). Whether the forcing keys make the two N runs statistically independent (I treated them as independent for the N comparison). The paired streaming runs, and the comparison of T_ps with T. Whether the window or the near misses suit the downstream use: that is the PI's call. There were no figures to check.

Ignored: none. I took no conclusion from the request. I did not read the round 1 report or the existing `reviews/2026-12-07-critic-tps-controls-r2.md`. The comments in acceptance.yaml ("E_A passes", "T_ps 0.12", "0.218-0.244 by block count") I recomputed rather than trusted.
