# Critic: the scalar's mean sink rate over ages 0–3 τ_A from 20 forcing-off tails at 64³, round 1 of 2

## Request

Round 1 of 2.

Twenty forcing-off tails were run at 64³ from twenty states (t = 10, 15, …, 100 and 103 τ_A) of a passive-scalar control (s ≈ 0, M = 2): at each state the density (g₀) forcing is switched off, the Alfvénic forcing continues, and g₀ decays for 15 τ_A. The quantity is r = ⟨γ_scalar⟩/⟨γ_streaming⟩, the ratio of the scalar's mean sink rate over ages 0–3 τ_A, ⟨γ_scalar⟩ = −ln S(3)/3, to the streaming moments' over the same ages (0.5114 ± 0.0184, `runs/age_fit_blocks.json`).

Questions:
1. What is r, with its error, from the twenty tails by each of the study's three routes: A, S(3) = ⟨D⊥,₀(3)⟩/ε; A′, S(3) = T_ps ΣD_i(3)/ΣW₀,i(0); B, a fit of γ(ϑ) = g₀ + (g₁ − g₀)(1 − e^(−ϑ/ϑ_c)) to the tail mean of W₀(τ)/W₀(0)? Do the routes agree?
2. Are the tails independent enough for a jackknife over single tails? Adjacent start states lie 5 τ_A apart.
3. Two tails (t010, t015) fail the E_A balance limit of 0.05 over their 15 τ_A (0.054, 0.059). Does leaving them out change r?

Raw material:
- Tail runs (raw, git-ignored): `studies/05-drain-time/data/pilot/P1_pilot-tail-n64-t*/` (5 tails) and `studies/05-drain-time/data/pilot2/P1_pilot2-tail-n64-t*/` (15 tails); each holds `<run>.npz` (time series under `ts__*`: `t`, `pWm`, `acc_loss_eta`, `acc_sum_dt`, …) and `<run>.json`.
- Configs: `studies/05-drain-time/configs/pilot_tail_n64_t*.yaml`, `pilot2_tail_n64_t*.yaml`; start states from `code/tail_states.py` and `code/pilot2.py`, out of P1's s = 0 run `paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/` (ε = 0.30519, T_ps = 2.043 ± 0.06 as used).
- The study's scripts and outputs: `code/tail_sink.py`, `code/pair_jackknife.py`; `runs/pilot-tails-n64-20/tail_sink.json`, `runs/pilot-tails-n64-18/tail_sink.json`.
- A round-1 critic record on the first five tails: `reviews/2026-12-06-critic-pilot-tails-r1.md`.

Put your scripts in `studies/05-drain-time/reviews/2026-12-06-critic-pilot20-r1/`.
