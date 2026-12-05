# 05-drain-time

## Open threads

- Literature and premise: nothing done yet. The questions are what is known about how the drain time of a passive scalar's variance depends on the Reynolds number, and what the P1 setup forces (the dissipation scaled with the grid, the steep E_A(k⊥) slopes of −4.1, −3.46 and −2.90 at 64³, 128³ and 256³). Next: load `labstack:literature`, write the note, and ask the referee to judge the premise.
- T(N) and m_*(N) series: the four β_i = 0.3 values (64³, 96³, 128³, 256³) are in `paper/phase-velocity-slices/.loop/results/numbers-20261126.md`, from `paper/phase-velocity-slices/analysis/h1_mrange.py` and the runs in `docs/run_log.md`. Next: read how P1 defines and measures T and m_*, recompute both from the saved runs (the 256³ run is on the Modal volume `gandalf-results`, `p1-n256/beta0p3`), and get a second route.
- 512³ run plan: the 256³ run at M = 64 needed 81 GiB of GPU memory and cost about $641 for 60 τ_A on a B200. Scaling by 8 gives about 650 GiB for 512³ at M = 64, which no single GPU holds, and roughly sixteen times the cost per τ_A. Next: cost the options (full M = 64, smaller M, a passive-scalar run of the kind of P1's s = 0 control) with smoke tests, and bring them to the PI as a decision.

## Assignment

- Goal: get the question ready for compute: the literature and what the setup forces, the referee's verdict on the premise, the 64³–256³ series of T and of m_* recomputed with a second route, and a costed plan for 512³ that lets the PI decide on it.
- Done when: the literature note and the referee's record are in the study, T(N) and m_*(N) are recomputed from the saved runs with their second route and the critic's verdict, and the report puts the 512³ options to the PI as a decision with costs.
- Compute budget: up to $100 of Modal, for smoke tests and analysis next to the data. Any production run past 256³ goes to the PI first.
- Agent budget: one session of up to 3 hours.
- Check in: at the end of the stretch, and by Friday 11 December 2026 at the latest.

## Waiting for the PI

None.

## Runs in flight

None.
