# 05-drain-time

## Open threads

- Premise and question: re-posed at the check-in of 5 December (2), decision 1(a). QUESTION.md now asks whether the cascade removes the Hermite free energy as it removes a passive scalar of the same age. The test is the scalar's sink by age, from forcing-off tails, against the streaming moments' γ(ϑ) over 0–3 τ_A (`acceptance.yaml`, term `age_sink_match`: a match only when the 2σ interval of the ratio of mean sink rates lies inside 1 ± 0.10, accepted 5 December). The literature record is in the journal (5 December, entries headed 23:05 and 23:06, committed 22:15). The referee's round 1 on the ratio test, REFUTED, is `reviews/2026-12-05-referee-reposed-premise-r1.md`. Its round 1 on the age-resolved test is INCONCLUSIVE (`reviews/2026-12-05-referee-age-test-r1.md`); of its fixes, the pilot's scatter and the block error of the streaming side are done. Next: round 2, once the PI has decided the pass rule (waiting for the PI).
- T(N) and m_*(N) series: done by two routes; critic SUPPORTED (`reviews/2026-12-05-critic-t-series-r1.md`). Its near misses are accepted.
- Passive-scalar controls (s ≈ 0, M = 2) at 128³ and 256³: configs ready (`configs/control_s0_n*.yaml`); preflight passes (`lambda_branch.py --no-branch`, `dt_rule.py`); the start states are on the volume. GANDALF stays at v0.8.1 for them (accepted). Launched 6 December 00:56 (runs in flight), with snapshots every 5 τ_A as start states for tails. Next: gate them, T_ps(N) by two routes, the critic.
- Forcing-off tails: the 64³ pilot is done (`runs/pilot-tails-n64/`; journal, 6 December). Each tail scatters by 20% with the ratio of tail means (route A′, a judgment call, provisional) and by 48% with ⟨D(3)⟩/ε. The pass rule cannot return a match at 128³ with any number of tails, and needs about 84 tails at 256³ (`derivations/tail-count.py`). Critic round 1: SUPPORTED, counts order-of-magnitude (`reviews/2026-12-06-critic-pilot-tails-r1.md`). A second 64³ pilot of 15 tails is running (judgment call, provisional). Tails at 128³ and 256³ wait for the PI's decision on the pass rule (waiting for the PI).
- Age-resolved sink at each N: γ(ϑ) fitted to the β_i = 0.3 runs (`code/age_fit.py` → `runs/age_fit.json`; journal, 5 December, entry headed 00:05, committed 22:23). At 64³ the fit predicts T_ps = 2.03 against 2.04 ± 0.06 measured; past 96³ it does not constrain the plateau. No longer provisional. The streaming ⟨γ⟩ over 0–3 τ_A has block errors of 2.4–4.4% at every N, 256³ included (`code/age_fit_blocks.py` → `runs/age_fit_blocks.json`). Next: the comparison with the scalar's S(ϑ) at each N.
- The limit of T: the 64³–256³ series sets no upper bound and does not show that T has a limit; any lower bound is about the 256³ value, 24.6, and depends on the form (two critic rounds, `reviews/2026-12-05-critic-crossover-r1.md`, `-r2.md`). Accepted at the check-in of 5 December (2) as what to report. Done.
- 512³ control: measured from rest at 0.41 s a step and 44.3 GiB on one B200; `configs/smoke_n512_s0_bound.yaml` is ready. Not now; it comes back as a decision after the 256³ control, with its measured cost.
- GANDALF: anjor/gandalf#218 is closed by v0.9.1 (5 December), with measured multi-GPU steps at 512³ and a Modal launch path (`docs/multi_gpu_slices.md`). anjor/krmhd-research#16 is closed, superseded. The upgrade to v0.9.1 goes in a fresh PR with the 512³ decision.
- Exact slice-radius limit at 512³: the gotcha and `lab/checks/dt_rule.py` are on main (anjor/krmhd-research#17). Every config past 256³ uses `bound`.
- P1: [A5] is in ARGUMENT.md and the three INTEGRATE markers are filled (journal, 5 December, entry headed 22:40, committed 21:58). Next for P1, outside this assignment: the paper-referee before the PI's full read; the s = 0 run has no row in tab:runs or tab:checks.

## Assignment

- Goal: run the passive-scalar controls at 128³ and 256³ with forcing-off tails, measure T_ps(N) and the scalar's survival by age, and compare it with the streaming moments' γ(ϑ) at each N.
- Done when: both controls and their tails are gated, with any near miss put to you; T_ps(N) and S(ϑ) have a second route and the critic's verdict; the comparison with γ(ϑ) at each N is a claim the referee has judged; and the report puts the 512³ control to you with its measured cost.
- Compute budget: up to $100 of Modal.
- Agent budget: two sessions of up to 3 hours.
- Report by: Saturday 12 December 2026.

## Waiting for the PI

- The pass rule of `age_sink_match` (blocks the tails at 128³ and 256³; sent on Slack 6 December). The 64³ pilot shows that the match at δ = 0.10 (σ_r ≤ 0.05) is out of reach within the budget. At 128³ the streaming side's 4.4% and T_ps's ~3% alone give σ_r ≈ 0.05, so no number of tails reaches it. At 256³ it takes about 84 tails, about \$200–240. These are order-of-magnitude counts (critic, SUPPORTED). Options:
  - (a) Report r with its 95% interval (t quantile) at each N, from 10 forcing-off tails of 4 τ_A per control: about ±0.15 at 128³ and ±0.17 at 256³, about \$30 in tails, \$72–96 in all. "Differ" when the interval excludes 1, otherwise the bound it sets. Changes in `acceptance.yaml`: delta dropped, tails 10, tail_length 4.
  - (b) Keep δ = 0.10: no verdict possible at 128³, and about \$200–240 more at 256³.
  - (c) Drop the comparison past 64³: the controls give T_ps(N) only.
  - I recommend (a): it fits the budget, and a 15–20% bound on the scalar's sink against the streaming one is what P1's passive-scalar picture needs, while T itself changes by 2× across N.
  - Evidence: journal, 6 December; `derivations/tail-count.py`; `runs/pilot-tails-n64/`; `reviews/2026-12-06-critic-pilot-tails-r1.md`.
  - Meanwhile: the controls run (every option needs them); the second 64³ pilot runs; no tails launch at 128³ or 256³.
- The question's wording (offer, does not block work). The referee's round 1 on the age-resolved test (`reviews/2026-12-05-referee-age-test-r1.md`) notes that in ideal KRMHD frozen flux makes the streaming moments' sink at each age the scalar's, so r ≈ 1 is expected. What the test probes is the breaking of frozen flux by the hyper-resistivity, the κ-weighting of the fit and the map from m to age. Proposed: add to QUESTION.md's "Why it matters" a sentence saying so, with Lithwick & Goldreich (2001, §2.4). Best reading meanwhile: the test runs as defined.

## Runs in flight

- Controls `05_control-s0-n128_20261206_005640` (A100) and `05_control-s0-n256_20261206_005640` (B200), 90 τ_A each, launched with `modal_chain.py` (about 2–5 h and 6–7 h). If a chain stopped, restart it with the same command, which waits for the live call: `uv run python paper/phase-velocity-slices/scripts/modal_chain.py studies/05-drain-time/configs/control_s0_n<N>.yaml --subdir 05-drain-time/control-s0-n<N> --app <gandalf-krmhd | gandalf-krmhd-b200-cu13>`. Output on the gandalf-results volume under `05-drain-time/control-s0-n<N>/`.
- Second 64³ pilot, 15 tails `05_pilot2-tail-n64-t<TTT>_20261206_005559`, on the laptop one after another (about 5 h). The loop is in the session's background; if it stopped, run the missing ones with `uv run python paper/phase-velocity-slices/scripts/run_forced_turbulence.py studies/05-drain-time/configs/pilot2_tail_n64_t<TTT>.yaml --base studies/05-drain-time/data/pilot2`. Read all 20 with `code/tail_sink.py 64 0.30519 2.043 0.06 runs/pilot-tails-n64-20 data/pilot/P1_* data/pilot2/P1_*`.
