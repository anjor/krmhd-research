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
