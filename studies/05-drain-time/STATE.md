# 05-drain-time

## Open threads

- Literature and premise: the literature record is in `journal/2026-12-05.md` (08:37, extended at 11:36 for the control). Referee round 1 came back INCONCLUSIVE; the question was reframed at the check-in of 11 December. Round 2 is running (`reviews/2026-12-05-referee-premise-r2.md`). Next: its report.
- T(N) and m_*(N) series: done by two routes; critic SUPPORTED (`reviews/2026-12-05-critic-t-series-r1.md`). The steady-state near misses at 64³, 96³ and 128³ are accepted, so the series is no longer provisional.
- Passive-scalar control (s ≈ 0, M = 2) at 128³ and 256³: configs written (`configs/control_s0_n128.yaml`, `control_s0_n256.yaml`), literature extended and intent committed (journal, 11:36). T_ps measurement ready and tested on P1's 64³ control (`derivations/t-ps*`). Provisional on the 75 τ_A window call. Next: launch once referee round 2 is in, since its question 5 is whether the control can stand in for T.
- 512³ control: the step is measured from rest (0.41 s, 44.3 GiB on a B200). `configs/smoke_n512_s0_bound.yaml` runs it from the padded 256³ state with `dt_rule: bound`, launching with the control runs. The production run waits for the PI, after the 256³ comparison. The cost model's rules remain a provisional call.
- GANDALF multi-GPU: filed as anjor/gandalf#218 (validate the v0.9.0 slice sharding on real GPUs at 512³, measure memory and time, give a Modal launch path). v0.9.0 already has sharding, the in-place step and multirate; this repository pins v0.8.1. Next: nothing here until #218 reports, and the v0.9.0 upgrade belongs with the streaming 512³ decision.
- Exact slice-radius limit at 512³: P1's `dt_rule: exact` faults in ARPACK at 512³. It matters only for streaming runs past 256³. Next: a fix or a gotcha, when a streaming 512³ run is on the table.

## Assignment

- Goal: run the passive-scalar control at 128³ and 256³ and compare its residence time with T there; get the 512³ control to step from the padded 256³ state; file the GANDALF issue for multi-GPU runs; get the referee's round 2 on the reframed question.
- Done when: the two control runs are gated, with any near miss put to the PI, and their residence times stand next to T(N) with a second route and the critic's verdict; the 512³ control has run about 100 steps from the padded 256³ state with `dt_rule: bound`; the GANDALF issue is filed; referee round 2 has its verdict; the report puts the 512³ control to the PI as a decision with its measured cost.
- Compute budget: up to $100 of Modal.
- Agent budget: two sessions of up to 3 hours.
- Check in: at the end of the stretch, and by Friday 18 December 2026 at the latest.

## Waiting for the PI

None.

## Runs in flight

None.
