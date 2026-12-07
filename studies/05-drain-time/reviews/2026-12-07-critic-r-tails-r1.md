# Critic: r at 128³ and 256³ from the forcing-off tails (round 1 of 2)

## Request

Round 1 of 2.

Ten forcing-off tails were run at each of 128³ and 256³ from states of the passive-scalar controls (s ≈ 0, M = 2), the controls' snapshots at t = 45, 50, …, 90 τ_A: at each state the density (g₀) forcing is switched off, the Alfvénic forcing continues with a seed of its own, and g₀ decays for 4 τ_A. The study compares the scalar's mean sink rate over ages 0–3 τ_A, ⟨γ_scalar⟩ = −ln S(3)/3, with the streaming moments' ⟨γ_streaming⟩ over the same ages at the same N, through r = ⟨γ_scalar⟩/⟨γ_streaming⟩. The pass rule is in `studies/05-drain-time/acceptance.yaml`, term `age_sink_match`: a 95% interval with the t quantile at (jackknife blocks − 1) degrees of freedom; "differ" when it excludes 1, otherwise the bound it sets on |r − 1|.

Questions:
1. Recompute from the raw time series, at each N, ⟨γ_scalar⟩ with its error by route A (S(3) = ⟨D⊥,₀(3)⟩/ε), route A′ (S(3) = T_ps ΣD_i(3)/ΣW₀,i(0)) and route B (the analysis script's fit), r with its error, and the 95% interval with its reading under the pass rule. What are they?
2. Are the inputs right: ε at each N (the control's injection rate into g₀ over its window t = 40–90), T_ps and its error (claim C1 in `studies/05-drain-time/claims.md`), and ⟨γ_streaming⟩ with its error at 128³ and 256³?
3. Is the error estimate sound: a jackknife over blocks of one tail (tails started 5 τ_A apart in one control), with T_ps's error added for route A′, and t at 9 degrees of freedom? Would blocks of two tails, or the larger T_ps errors C1 lists as an upper bracket, change the reading at either N?
4. Do the tails pass the gates in `acceptance.yaml` that apply to them?

Raw material:
- Tail runs (raw, git-ignored): `studies/05-drain-time/data/tails-n128/P1_tail-n128-t*/` and `studies/05-drain-time/data/tails-n256/P1_tail-n256-t*/` (each holds `<run>.npz` with the time series under `ts__*` and `<run>.json`).
- Their configs: `studies/05-drain-time/configs/tail_n128_t*.yaml`, `tail_n256_t*.yaml`; start states made by `studies/05-drain-time/code/tail_states_modal.py` from the controls `studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703/` and `P1_control-s0-n256_20261206_005701/` (time series; their snapshots are on the Modal volume).
- Measurement: `studies/05-drain-time/code/tail_sink.py` → `studies/05-drain-time/runs/tails-n128/tail_sink.json`, `runs/tails-n256/tail_sink.json` (blocks of 2: `runs/tails-n128-b2/`, `runs/tails-n256-b2/`).
- Streaming side: `studies/05-drain-time/code/age_fit_blocks.py` → `studies/05-drain-time/runs/age_fit_blocks.json`; `studies/05-drain-time/runs/age_fit.json`.
- Gates: `studies/05-drain-time/code/tail_gates.py` (which calls `lab/checks/gates.py`); `studies/05-drain-time/code/balance_windows.py`.
- The run log: `studies/05-drain-time/runs.md`.

Put your scripts in `studies/05-drain-time/reviews/2026-12-07-critic-r-tails-r1/`. You have 15 minutes.
