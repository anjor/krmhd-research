# 05-drain-time

## Open threads

- Literature and premise: re-posed at the check-in of 18 December, held 5 December. QUESTION.md now asks whether T tracks the passive-scalar residence time T_ps across N, and what limits the two approach. Its wording and anchor were settled at the evening check-in of 5 December: T and T_ps are different measures, and the ratio is compared across N at β_i = 0.3, M = 64. The rounds on the old question are in `reviews/2026-12-05-referee-premise-r1.md` and `-r2.md`. Next: extend the literature record to the re-posed question, then referee round 1 on it, before the control runs.
- T(N) and m_*(N) series: done by two routes; critic SUPPORTED (`reviews/2026-12-05-critic-t-series-r1.md`). The steady-state near misses at 64³, 96³ and 128³ are accepted, so the series is no longer provisional.
- Passive-scalar control (s ≈ 0, M = 2) at 128³ and 256³: the configs, intent and T_ps measurement are ready (`configs/control_s0_n*.yaml`, `derivations/t-ps*`). The 64³ anchor is 0.970 ± 0.052 on the matched window [16, 66] (`derivations/ratio-64.py`, `acceptance.yaml`); the 128³ and 256³ ratios take T_ps on [16, 66] of each control. The 75 τ_A window for T_ps itself is accepted. The block errors of T_ps on the matched window have one route; the critic judges them with the 128³ and 256³ ratios. Next: launch once the referee has judged the re-posed premise; then T/T_ps against `T_tracks_Tps`, and the crossover fits.
- 512³ control: measured from rest at 0.41 s a step and 44.3 GiB on one B200. `configs/smoke_n512_s0_bound.yaml` is ready. Not now (check-in of 5 December, evening); it comes back as a decision after the 256³ control, with its measured cost. The cost model's rules are accepted.
- GANDALF multi-GPU: filed as anjor/gandalf#218 (validate the v0.9.0 slice sharding on real GPUs at 512³, measure memory and time, give a Modal launch path). v0.9.0 already has sharding, the in-place step and multirate; this repository pins v0.8.1. Next: nothing here until #218 reports, and the v0.9.0 upgrade belongs with the streaming 512³ decision.
- Exact slice-radius limit at 512³: P1's `dt_rule: exact` faults in ARPACK at 512³. The gotcha and `lab/checks/dt_rule.py` are approved and wait in anjor/krmhd-research#17 for the PI's merge. The fault is in P1's script code calling scipy, not in GANDALF.
- P1 sentence on the growth of T: drafted and pushed (discussion and §5.6; journal, 5 December). The PI signed off [A5] at the evening check-in of 5 December. [A5] is in ARGUMENT.md and the three markers are filled (journal, 5 December, 22:40). Next for P1: the paper-referee before the PI's full read; the s = 0 run has no row in tab:runs or tab:checks. Its numbers are SUPPORTED by the critic: T_ps, and the age-model prediction (`reviews/2026-12-05-critic-t-ps-64-r1.md`). The comparisons with T were REFUTED as like-with-like and are left out of [A5].

## Assignment

- Goal: run the passive-scalar control at 128³ and 256³, test whether T/T_ps holds its 64³ value, and fit the crossover form to T(N) and T_ps(N).
- Done when: both controls are gated, with any near miss put to you; T_ps(N) and T/T_ps have a second route and the critic's verdict; T_∞/τ_nl comes with its error; the referee has judged the re-posed premise; and the report puts the 512³ control to you with its measured cost.
- Compute budget: up to $100 of Modal.
- Agent budget: two sessions of up to 3 hours.
- Check in: Friday 18 December 2026.

## Waiting for the PI

- anjor/krmhd-research#17, the `dt_rule` gotcha and check, waits for your merge. Best reading meanwhile: every config past 256³ uses `bound`. Blocks: nothing.

## Runs in flight

None.
