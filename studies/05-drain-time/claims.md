# Claims

## C1. In the β_i = 0.3 flows, the residence time of a passive scalar (s ≈ 0, Sc = 1) grows with the grid: T_ps = 2.04 ± 0.06, 2.64 ± 0.11 and 3.17 ± 0.15 τ_A at 64³, 128³ and 256³.

- Evidence: runs `05_control-s0-n128_20261206_005640` and `05_control-s0-n256_20261206_005640` (final 50 τ_A), and P1's s = 0 run `P1_forced-s0dt_20261126_195653` at 64³; `derivations/t-ps-check.py` (⟨W₀⟩/⟨D⊥,₀⟩) and `derivations/t-ps-route2.py` (W₀/ε, which differs by the storage term); errors from the critic's jackknife with ≥ 8 blocks and ACF (upper ACF values).
- Falsified by: T_ps at 128³ and 256³ within one combined error of each other, or of the 64³ value, on a longer window or a rerun with other forcing seeds.
- Checkers: critic round 1 REFUTED on the gates only (`reviews/2026-12-06-critic-tps-controls-r1.md`); critic round 2 SUPPORTED, after the PI accepted the near misses (`reviews/2026-12-07-critic-tps-controls-r2.md`); referee: not asked yet.
- Result: not yet
