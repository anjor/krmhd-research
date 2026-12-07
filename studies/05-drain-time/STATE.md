# 05-drain-time

## Open threads

- Premise and question: re-posed at the check-in of 5 December (2), decision 1(a). QUESTION.md asks whether the cascade removes the Hermite free energy as it removes a passive scalar of the same age; since the check-in of 6 December (decision 4) it also says that in ideal KRMHD frozen flux makes the two sinks equal at each age, so the test probes the hyper-resistivity's breaking of frozen flux, the κ-weighting and the map from m to age. The test is the scalar's sink by age, from forcing-off tails, against the streaming moments' γ(ϑ) over 0–3 τ_A; its pass rule is in `acceptance.yaml`, term `age_sink_match` (check-in of 6 December, decision 1(a)). The literature record is in the journal (5 December, entries headed 23:05 and 23:06). The referee's round 1 on the age-resolved test was INCONCLUSIVE (`reviews/2026-12-05-referee-age-test-r1.md`); the referee on C2 then judged the premise open as a measurement, with r = 1 the ideal-KRMHD expectation (`reviews/2026-12-07-referee-c2-age-sink-r1.md`), which answers what round 2 would have asked, so no round 2 is asked.
- T(N) and m_*(N) series: done by two routes; critic SUPPORTED (`reviews/2026-12-05-critic-t-series-r1.md`). Its near misses are accepted.
- Passive-scalar controls (s ≈ 0, M = 2) at 128³ and 256³: done, on GANDALF v0.8.1, with snapshots every 5 τ_A on the volume. T_ps(N) is claim C1, accepted as a result at the check-in of 7 December (2): 2.04 ± 0.06, 2.64 ± 0.11 and 3.17 ± 0.15 τ_A at 64³, 128³ and 256³, the values of the controls against which T is compared; the rise with N is what the grid-tied hyper-diffusion forces (`claims.md`). The window t = 40–90 is a judgment call, provisional (journal, 7 December, logged late). Done.
- Driver overhead (check-in of 6 December, decision 3(a)): the change is on branch `driver-step-overhead` (worktree outside the lab; commits 69049e3, 7997beb, and the check's fix). Code reviewer round 1 SUPPORTED (`reviews/2026-12-07-code-reviewer-driver-overhead-r1.md`); its finding, false failures of the check's scaling on configs it did not run, is fixed and the check now runs seven cases, all PASS. Whole-run cost a step, old against new: 0.0333 against 0.0200 s at 128³ (A100), 0.1395 against 0.0535 s at 256³ (B200); 0.440 s at 512³ (journal, 7 December; `code/timing_from_log.py`). The eight planted bugs fail the fixed check (0d62f6b). The PI merged anjor/krmhd-research#18 at 11:15 on 7 December. Done; the branch `driver-step-overhead` is left for the PI to delete.
- Forcing-off tails of the scalar and the comparison at each N: done. C2, accepted as a result at the check-in of 7 December (2): over ages 0–3 τ_A, r = 0.956 ± 0.048, 1.060 ± 0.081, 1.050 ± 0.085 at 64³, 128³, 256³; each N gives a bound on |r − 1|, conditional on P1's m → age map (`claims.md`, `runs/r_vs_n/`). The bounds with blocks of one tail rest on a judgment call (7 December, 10:48), provisional. The referee's age-by-age ratio (0.93–1.04) has no second route or critic verdict.
- Streaming survival by age, without the age map (assignment of 7 December (2)): forcing-off tails of the β_i = 0.3, M = 64 runs at 64³, and at 128³ if the measured cost fits; the streaming moments' perpendicular sink by age from their summed losses, against the scalar's S(ϑ). Next: the derivation of the estimator, the literature record, the referee on the setup, then the runs.
- The limit of T: the 64³–256³ series sets no upper bound and does not show that T has a limit; any lower bound is about the 256³ value, 24.6, and depends on the form (two critic rounds, `reviews/2026-12-05-critic-crossover-r1.md`, `-r2.md`). Accepted at the check-in of 5 December (2) as what to report. Done.
- 512³ control: measured at $570–690 for 90 τ_A on one B200 (journal, 7 December). Held at the check-in of 7 December (2), decision 3(b): it is decided together with the 512³ M = 64 run, once that run's step cost is measured on GANDALF v0.9.2. Next: that measurement, after the v0.9.2 pull request.
- GANDALF v0.9.2 (check-in of 7 December (2), decision 4(a)): a fresh pull request moving the 512³ path to v0.9.2, with a v0.8.1-against-v0.9.2 check of P1's driver at 32³ and a 512³ smoke on a v0.9.2 deployment; v0.8.1 stays for this study's runs at 256³ and below. Next: the pull request.
- Exact slice-radius limit at 512³: the gotcha and `lab/checks/dt_rule.py` are on main (anjor/krmhd-research#17). Every config past 256³ uses `bound`.
- P1: [A5] is in ARGUMENT.md and the three INTEGRATE markers are filled (journal, 5 December, entry headed 22:40, committed 21:58). Next for P1, outside this assignment: the paper-referee before the PI's full read; the s = 0 run has no row in tab:runs or tab:checks.

## Assignment

- Goal: measure the streaming moments' perpendicular survival by age directly, with forcing-off tails of the β_i = 0.3, M = 64 runs at 64³, and at 128³ if its measured cost fits, and compare it with the scalar's survival at the same N without P1's map from m to age; move the 512³ path to GANDALF v0.9.2 and measure the 512³ M = 64 cost on it.
- Done when: the streaming tails at 64³ are gated and their survival by age is compared with the scalar's as a claim the critic and the referee have judged; the 128³ cost is measured, and its tails run if they fit; the v0.9.2 pull request is open with its 32³ cross-version check and a 512³ smoke; and the 512³ M = 64 step cost on v0.9.2 is measured and put to the PI with the 512³ control.
- Compute budget: the laptop, and up to $60 of Modal.
- Agent budget: two sessions of up to 3 hours.
- Report by: Monday 21 December 2026.

## Waiting for the PI

- Two judgment calls from the report `check-ins/2026-12-07-2.md`, not yet answered: route A′'s jackknife over blocks of one tail (journal, 7 December, 10:48), and T_ps over the controls' final 50 τ_A (journal, 7 December, logged late). Best reading: both stand; C2 gives the bounds for wider blocks too, and 75 τ_A moves T_ps by less than 0.5σ. Blocks: nothing.

## Runs in flight

None.
