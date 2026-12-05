# 05-drain-time

## Open threads

- Literature and premise: re-posed at the check-in of 18 December, held 5 December. QUESTION.md now asks whether T tracks the passive-scalar residence time T_ps across N, and what limits the two approach. The rounds on the old question are in `reviews/2026-12-05-referee-premise-r1.md` and `-r2.md`. Next: extend the literature record to the re-posed question, then referee round 1 on it, before the control runs.
- T(N) and m_*(N) series: done by two routes; critic SUPPORTED (`reviews/2026-12-05-critic-t-series-r1.md`). The steady-state near misses at 64³, 96³ and 128³ are accepted, so the series is no longer provisional.
- Passive-scalar control (s ≈ 0, M = 2) at 128³ and 256³: the configs, intent and T_ps measurement are ready (`configs/control_s0_n*.yaml`, `derivations/t-ps*`). The 64³ control's steady-state miss is accepted, so T/T_ps = 0.964 ± 0.034 at 64³ stands. Provisional on the 75 τ_A window call. Next: launch once the referee has judged the re-posed premise; then T/T_ps against `T_tracks_Tps`, and the crossover fits.
- 512³ control: measured from rest at 0.41 s a step and 44.3 GiB on one B200. `configs/smoke_n512_s0_bound.yaml` is ready. A decision for the PI after the 256³ control. The cost model's rules remain a provisional call.
- GANDALF multi-GPU: filed as anjor/gandalf#218 (validate the v0.9.0 slice sharding on real GPUs at 512³, measure memory and time, give a Modal launch path). v0.9.0 already has sharding, the in-place step and multirate; this repository pins v0.8.1. Next: nothing here until #218 reports, and the v0.9.0 upgrade belongs with the streaming 512³ decision.
- Exact slice-radius limit at 512³: P1's `dt_rule: exact` faults in ARPACK at 512³. A gotcha and a check are offered under Waiting for the PI.
- P1 sentence on the growth of T: drafted and pushed (discussion and §5.6; journal, 5 December). The three `INTEGRATE 2.8` markers wait for the PI's sign-off of [A5]. Its numbers are SUPPORTED by the critic: T_ps, and the age-model prediction (`reviews/2026-12-05-critic-t-ps-64-r1.md`). The comparisons with T were REFUTED as like-with-like and are left out of [A5].

## Assignment

- Goal: run the passive-scalar control at 128³ and 256³, test whether T/T_ps holds its 64³ value, and fit the crossover form to T(N) and T_ps(N).
- Done when: both controls are gated, with any near miss put to you; T_ps(N) and T/T_ps have a second route and the critic's verdict; T_∞/τ_nl comes with its error; the referee has judged the re-posed premise; and the report puts the 512³ control to you with its measured cost.
- Compute budget: up to $100 of Modal.
- Agent budget: two sessions of up to 3 hours.
- Check in: Friday 18 December 2026.

## Waiting for the PI

- P1's ARGUMENT.md, amendment [A5] to result 7 (revised after the critic): "At 64³ a passive scalar in the same flow (s = 0) has a residence time of 2.04 ± 0.06 τ_A (block range 1.92–2.15). The age-dependent sink, fitted to the β_i = 0.1 run before the s = 0 run was made, predicts 2.09." Best reading meanwhile: hold the INTEGRATE markers. Blocks: the P1 markers only.
- The re-posed question's wording and anchor (critic, `reviews/2026-12-05-critic-t-ps-64-r1.md`). T/T_ps at 64³ depends on β_i and M (1.16, 0.96, 0.81 at β_i = 1, 0.3, 0.1), so "T is 0.96 of T_ps" in QUESTION.md overstates. Proposed: say that T and T_ps are different measures whose ratio is not 1, and test whether the ratio holds across N at fixed β_i = 0.3 and M = 64. Recompute `ratio_64` on a window of the series' length that starts after the control's fill-up, with the larger of the 4- and 5-block errors (about 0.97 ± 0.05). Best reading meanwhile: the control runs proceed as configured; only the anchor and the wording change. Blocks: nothing until the comparison.
- The 512³ passive-scalar control: 60 τ_A for $420–500, or 90 τ_A for $630–750, or not now. Best reading meanwhile: not now, and decide after the 256³ control. Blocks: nothing in this assignment.
- Known-results correction (offer). In "The residence time of a forced passive scalar", replace "No rate of approach to the limit is known for real flows." with: "No theory gives the rate of approach. For Sc = 1 in isotropic Navier–Stokes DNS with ordinary diffusion and a mean-gradient forcing, R_λ ≈ 8–390, the data follow χL/(⟨φ²⟩u′) = A(1 + √(1 + (B/R_λ)²)) with A ≈ 0.4 and B ≈ 31, so the residence time grows ∝ R_λ at low R_λ and levels off past R_λ ~ B. The energy dissipation's B ≈ 92 is larger. Donzis, Sreenivasan & Yeung (2005), eq. (3.1), fig. 2." Best reading meanwhile: the referee's round 2 uses this form. Blocks: nothing.
- Gotcha (offer). P1's `dt_rule: exact` (ARPACK eigsh in `p1lib.advection_operator_norm`, through `h1lib.exact_slice_radius`) segfaults at 512³ with no Python traceback (runs `05_smoke-n512-*`, `05_diag-n512-*`). Suspected cause: a 32-bit index overflow, since eigsh's 20 Lanczos vectors of N³ entries exceed 2³¹ at 512³; not verified. Fix: `dt_rule: bound`. Proposed check: `lab/checks/dt_rule.py`, FAIL when `dt_rule: exact` and N ≥ 512. Best reading meanwhile: every config past 256³ uses `bound`. Blocks: nothing.

## Runs in flight

None.
