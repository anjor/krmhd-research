# 05-drain-time

## Open threads

- Literature and premise: the literature record is in `journal/2026-12-05.md` (08:37). Referee round 1 on the premise came back INCONCLUSIVE (`reviews/2026-12-05-referee-premise-r1.md`). Nothing in the setup fixes T. The η normalised to the grid moves k_d out 2.3× per doubling, with no pile-up at 256³ (`analysis/resolution_vs_n.py`). The criterion fixed at the check-in cannot tell slow convergence from ln N growth with one more point. m_* at β_i = 0.3 is a model value at every N. Waits for the PI: the reframing (T against k_d, a criterion that allows slow convergence) changes the question, so referee round 2 waits for the PI's answer (see Waiting for the PI).
- T(N) and m_*(N) series: done by two routes, and the critic's verdict is SUPPORTED (`derivations/t-series*`, `reviews/2026-12-05-critic-t-series-r1.md`). Provisional: 64³, 96³ and 128³ miss the steady-state limit of 0.15 by small margins (0.158, 0.1535, 0.156), the margins P1 accepted. Next: the PI's call on those near misses in the report.
- 512³ run plan: memory is about 10 GiB × (M + 1) at 512³, so M = 64 (about 650 GiB) and M = 32 (about 320 GiB) fit on no single GPU, and GANDALF has no multi-GPU path. Two smoke tests on a B200 are timing the runs that can fit: the passive-scalar control at M = 2, and β_i = 0.3 at M = 16. Next: read their memory and step times, cost the options and put them to the PI as a decision.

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

- `05_smoke-n512-s0_20261205_083916` and `05_smoke-n512-m16_20261205_083916`: Modal B200 (gandalf-krmhd-b200-cu13), one call each, about 100 steps. Status: `modal app logs gandalf-krmhd-b200-cu13`, or the chain logs in the session scratchpad. Fetch: `modal volume get gandalf-results 05-drain-time/smoke-n512-s0` and `modal volume get gandalf-results 05-drain-time/smoke-n512-m16`. Relaunch, if a session ends before they report: `uv run python paper/phase-velocity-slices/scripts/modal_chain.py studies/05-drain-time/configs/<config>.yaml --subdir 05-drain-time/<label> --app gandalf-krmhd-b200-cu13 --max-calls 1 --max-wall-hours 1`.
