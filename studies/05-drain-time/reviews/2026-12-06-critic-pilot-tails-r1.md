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
