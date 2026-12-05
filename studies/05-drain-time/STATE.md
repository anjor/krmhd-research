# 05-drain-time

## Open threads

- Literature and premise: referee round 2 came back REFUTED (`reviews/2026-12-05-referee-premise-r2.md`). It names a known answer: the convergence of a Sc = 1 scalar's dissipation in a rough flow, with the DSY crossover form. It also finds the `T_next_point` test unable to separate the forms with one point. Waits for the PI (early check-in requested). Next: check the DSY reference the referee recalled.
- T(N) and m_*(N) series: done by two routes; critic SUPPORTED (`reviews/2026-12-05-critic-t-series-r1.md`). The steady-state near misses at 64³, 96³ and 128³ are accepted, so the series is no longer provisional.
- Passive-scalar control (s ≈ 0, M = 2) at 128³ and 256³: configs, intent and the T_ps measurement are ready (`configs/control_s0_n*.yaml`, `derivations/t-ps*`; T_ps reproduces P1's 64³ value). Blocked: waits for the PI on the premise. The referee's re-posing makes this control central (T_ps(N) against the DSY form), but what it is for is the PI's call. Provisional on the 75 τ_A window call.
- 512³ control: the step is measured from rest (0.41 s, 44.3 GiB on a B200). `configs/smoke_n512_s0_bound.yaml` (the padded 256³ state, `dt_rule: bound`, about $1–2) is ready. Blocked: waits for the PI on the premise. The cost model's rules remain a provisional call.
- GANDALF multi-GPU: filed as anjor/gandalf#218 (validate the v0.9.0 slice sharding on real GPUs at 512³, measure memory and time, give a Modal launch path). v0.9.0 already has sharding, the in-place step and multirate; this repository pins v0.8.1. Next: nothing here until #218 reports, and the v0.9.0 upgrade belongs with the streaming 512³ decision.
- Exact slice-radius limit at 512³: P1's `dt_rule: exact` faults in ARPACK at 512³. It matters only for streaming runs past 256³. Next: a fix or a gotcha, when a streaming 512³ run is on the table.

## Assignment

- Goal: run the passive-scalar control at 128³ and 256³ and compare its residence time with T there; get the 512³ control to step from the padded 256³ state; file the GANDALF issue for multi-GPU runs; get the referee's round 2 on the reframed question.
- Done when: the two control runs are gated, with any near miss put to the PI, and their residence times stand next to T(N) with a second route and the critic's verdict; the 512³ control has run about 100 steps from the padded 256³ state with `dt_rule: bound`; the GANDALF issue is filed; referee round 2 has its verdict; the report puts the 512³ control to the PI as a decision with its measured cost.
- Compute budget: up to $100 of Modal.
- Agent budget: two sessions of up to 3 hours.
- Check in: at the end of the stretch, and by Friday 18 December 2026 at the latest.

## Waiting for the PI

- Early check-in on the premise. Referee round 2 REFUTED the reframed question (`reviews/2026-12-05-referee-premise-r1.md`, `reviews/2026-12-05-referee-premise-r2.md`). At 64³, T matches the passive-scalar residence time (1.97 against 2.04 τ_A). A Sc = 1 scalar in a rough flow is known to converge (DSY 2005), and its crossover form fits T(N) as well as the log form. It puts 512³ at 28.3 ± 1.1, in the ambiguous band, so one point cannot answer the question as posed. The proposed re-posing: does T/T_ps stay constant across N, and what are T_∞ and T_ps,∞ from the crossover form? Best reading meanwhile: none, since nothing launches on this setup until you decide. Blocks: the passive-scalar control, the 512³ step test, and the 512³ decision. Sent on Slack.

## Runs in flight

None.
