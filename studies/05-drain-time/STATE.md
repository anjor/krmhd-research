# 05-drain-time

## Open threads

- Premise and question: re-posed at the check-in of 5 December (2), decision 1(a). QUESTION.md asks whether the cascade removes the Hermite free energy as it removes a passive scalar of the same age; since the check-in of 6 December (decision 4) it also says that in ideal KRMHD frozen flux makes the two sinks equal at each age, so the test probes the hyper-resistivity's breaking of frozen flux, the κ-weighting and the map from m to age. The test is the scalar's sink by age, from forcing-off tails, against the streaming moments' γ(ϑ) over 0–3 τ_A. Its pass rule since the check-in of 6 December (decision 1(a)): r with its 95% interval (t quantile) from 10 tails of 4 τ_A per control; "differ" when the interval excludes 1, otherwise the bound it sets (`acceptance.yaml`, term `age_sink_match`). The literature record is in the journal (5 December, entries headed 23:05 and 23:06, committed 22:15). The referee's round 1 on the age-resolved test is INCONCLUSIVE (`reviews/2026-12-05-referee-age-test-r1.md`); of its fixes, the pilot's scatter and the block error of the streaming side are done. Next: round 2, with r at 128³ and 256³.
- T(N) and m_*(N) series: done by two routes; critic SUPPORTED (`reviews/2026-12-05-critic-t-series-r1.md`). Its near misses are accepted.
- Passive-scalar controls (s ≈ 0, M = 2) at 128³ and 256³: done, on GANDALF v0.8.1, with snapshots every 5 τ_A on the volume as start states for tails. T_ps = 2.64 ± 0.09 τ_A at 128³ and 3.17 ± 0.09 τ_A at 256³ (two routes agree to 1.4%; journal, 6 December). Their near misses (steady state of W 0.169 and 0.185, block check at 256³ on W₀/ε 0.244) are accepted at the check-in of 6 December, and the block check is read on T_ps and E_A, so the runs are no longer provisional. Critic round 1 on T_ps(N): REFUTED on the gates only; the arithmetic and errors reproduce (`reviews/2026-12-06-critic-tps-controls-r1.md`). Next: critic round 2 on T_ps(N), with the accepted near misses.
- Driver overhead (check-in of 6 December, decision 3(a)): P1's driver times only the GANDALF step; at M = 2 the forcing, the energy accounting and the CFL maxima done every step outside that timer cost 2.1× the step at 128³ and 3.1× at 256³ (`derivations/cost-512-control.py`). Next: cut it on a branch (a PR the PI merges; the code reviewer before a run uses it), then measure the whole-run cost on a short 256³ run and a 512³ smoke.
- Forcing-off tails: at 64³, 20 tails give r = 0.956 ± 0.048 by route A′, 0.945 ± 0.089 by A and 0.950 ± 0.080 by B, jackknife over blocks of 4 (`runs/pilot-tails-n64-20/`; critic round 2 SUPPORTED, `reviews/2026-12-06-critic-pilot20-r2.md`). Route A′, the second pilot and the steady-state gate's exclusion of tails were accepted at the check-in of 6 December; the E_A near misses of t010 and t015 are accepted. Next: 10 tails of 4 τ_A per control at 128³ and 256³, from the controls' snapshots, after the driver fix (`derivations/tail-count.py`: σ_r ≈ 0.077 and 0.087).
- Age-resolved sink at each N: γ(ϑ) fitted to the β_i = 0.3 runs (`code/age_fit.py` → `runs/age_fit.json`; journal, 5 December, entry headed 00:05, committed 22:23). At 64³ the fit predicts T_ps = 2.03 against 2.04 ± 0.06 measured; past 96³ it does not constrain the plateau. The streaming ⟨γ⟩ over 0–3 τ_A has block errors of 2.4–4.4% at every N, 256³ included (`code/age_fit_blocks.py` → `runs/age_fit_blocks.json`). Next: the comparison with the scalar's S(ϑ) at each N.
- The limit of T: the 64³–256³ series sets no upper bound and does not show that T has a limit; any lower bound is about the 256³ value, 24.6, and depends on the form (two critic rounds, `reviews/2026-12-05-critic-crossover-r1.md`, `-r2.md`). Accepted at the check-in of 5 December (2) as what to report. Done.
- 512³ control: measured from rest at 0.41 s a step (timed) and 44.3 GiB on one B200; `configs/smoke_n512_s0_bound.yaml` is ready. Estimated at \$1,400–2,500 for 90 τ_A with the driver as it is. It comes back as a decision with a measured whole-run cost after the driver fix.
- GANDALF: anjor/gandalf#218 is closed by v0.9.1 (5 December), with measured multi-GPU steps at 512³ and a Modal launch path (`docs/multi_gpu_slices.md`). anjor/krmhd-research#16 is closed, superseded. The upgrade to v0.9.1 goes in a fresh PR with the 512³ decision.
- Exact slice-radius limit at 512³: the gotcha and `lab/checks/dt_rule.py` are on main (anjor/krmhd-research#17). Every config past 256³ uses `bound`.
- P1: [A5] is in ARGUMENT.md and the three INTEGRATE markers are filled (journal, 5 December, entry headed 22:40, committed 21:58). Next for P1, outside this assignment: the paper-referee before the PI's full read; the s = 0 run has no row in tab:runs or tab:checks.

## Assignment

- Goal: cut the driver's per-step overhead, then run 10 forcing-off tails of 4 τ_A per control at 128³ and 256³ and measure r at each N with its 95% interval.
- Done when: the driver fix is merged with its measured whole-run cost; the tails are gated; r at each N has a second route and the critic's verdict; the comparison at each N is a claim the referee has judged; and the 512³ control is put to the PI with a measured cost.
- Compute budget: up to $60 of Modal.
- Agent budget: two sessions of up to 3 hours.
- Report by: Monday 14 December 2026.

## Waiting for the PI

None.

## Runs in flight

None.
