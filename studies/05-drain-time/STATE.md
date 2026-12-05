# 05-drain-time

## Open threads

- The stretch of 5 December has ended. Its report is `check-ins/2026-12-11.md`, waiting for its check-in.
- Literature and premise: the literature record is in `journal/2026-12-05.md` (08:37). Referee round 1 came back INCONCLUSIVE (`reviews/2026-12-05-referee-premise-r1.md`). Waits for the PI: the reframing of the question (decision 1 in the report, and below). Next: referee round 2 on the question as the PI leaves it.
- T(N) and m_*(N) series: done by two routes; critic SUPPORTED (`reviews/2026-12-05-critic-t-series-r1.md`). Provisional: the steady-state near misses at 64³, 96³ and 128³ (decision 2).
- 512³ run plan: costed (`analysis/cost_512.py`; report, decision 3). The 512³ crash is in P1's exact slice-radius limit (ARPACK), not GANDALF. The passive-scalar control at 512³ measured 0.41 s a step and 44.3 GiB on a B200 and can run with `dt_rule: bound`. Provisional on the cost-model call. Next: the PI's choice among the options.

## Assignment

- Goal: get the question ready for compute: the literature and what the setup forces, the referee's verdict on the premise, the 64³–256³ series of T and of m_* recomputed with a second route, and a costed plan for 512³ that lets the PI decide on it.
- Done when: the literature note and the referee's record are in the study, T(N) and m_*(N) are recomputed from the saved runs with their second route and the critic's verdict, and the report puts the 512³ options to the PI as a decision with costs.
- Compute budget: up to $100 of Modal, for smoke tests and analysis next to the data. Any production run past 256³ goes to the PI first.
- Agent budget: one session of up to 3 hours.
- Check in: at the end of the stretch, and by Friday 11 December 2026 at the latest.

## Waiting for the PI

- Should the question change from "does T stop depending on the dissipation past 256³" to "how does T depend on the dissipation wavenumber k_d past 256³ (k_d ≈ 55 k₁), and is its growth slowing or keeping a fixed step per doubling of k_d", with the T_convergence gate replaced by comparing the next point against the two fitted forms (log 30.1 ± 0.9, levelling 26.3 ± 1.2 at 512³) instead of against a step of zero? Evidence: the referee's round 1 (`reviews/2026-12-05-referee-premise-r1.md`): one point cannot show convergence, and slow convergence is the likeliest outcome. k_d grows 2.3× per doubling of N (`analysis/resolution_vs_n.json`). Best reading meanwhile: the question as it stands; the 512³ costing goes on. Blocks: referee round 2 on the premise. Sent on Slack on 5 December 2026.
- Offered for `lab/known-results.md` (doesn't block work): an entry on the residence time of a forced passive scalar, log growth in smooth flows and convergence in rough ones, worded in the report. Best reading meanwhile: not added.

## Runs in flight

None.
