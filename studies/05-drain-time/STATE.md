# 05-drain-time

## Open threads

- Literature and premise: nothing done yet. The questions are what is known about how the drain time of a passive scalar's variance depends on the Reynolds number, and what the P1 setup forces (the dissipation scaled with the grid, the steep E_A(k⊥) slopes of −4.1, −3.46 and −2.90 at 64³, 128³ and 256³). Next: load `labstack:literature`, write the note, and ask the referee to judge the premise.
- T(N) series: the four β_i = 0.3 values (64³, 96³, 128³, 256³) are in `paper/phase-velocity-slices/.loop/results/numbers-20261126.md`, from `paper/phase-velocity-slices/analysis/h1_mrange.py` and the runs in `docs/run_log.md`. Next: recompute them from the saved runs (the 256³ run is on the Modal volume `gandalf-results`, `p1-n256/beta0p3`) and get a second route.
- 512³ run plan: the 256³ run at M = 64 needed 81 GiB of GPU memory and cost about $641 for 60 τ_A on a B200. Scaling by 8 gives about 650 GiB for 512³ at M = 64, which no single GPU holds, and roughly sixteen times the cost per τ_A. Next: cost the options (full M = 64, smaller M, a passive-scalar run of the kind of P1's s = 0 control) with smoke tests, and bring them to the PI as a decision.

## Assignment

- Goal: get the question ready for compute: the literature and what the setup forces, the referee's verdict on the premise, the 64³–256³ T(N) series recomputed with a second route, and a costed plan for the first point past 256³.
- Done when: the literature note and the referee's record are in the study, the T(N) series is recomputed from the saved runs with its second route and the critic's verdict, and the report puts the 512³ options to the PI as a decision with costs.
- Compute budget: up to $100 of Modal, for smoke tests and analysis next to the data. Any production run past 256³ goes to the PI first.
- Agent budget: one session of up to 3 hours.
- Check in: at the end of the stretch, and by Friday 11 December 2026 at the latest.

## Waiting for the PI

- Which gate limits do this study's runs use? Best reading meanwhile: the terms you accepted for the β_i = 0.3 resolution series (`paper/phase-velocity-slices/configs/h1_acceptance.yaml`: steady state 0.15 to 0.16 with the block check at 0.20 to 0.24, and the Hermite-resolution limit at 2%), and `lab/checks/gates.py` defaults for everything else. Blocks: nothing until a production run is judged.
- What counts as T no longer depending on the dissipation? Best reading meanwhile: converged if T/τ_nl(512³) − T/τ_nl(256³) is consistent with zero within two combined block standard errors (about 1.6 τ_nl); still growing if the step is about the 128³-to-256³ step of 6.2 τ_nl; anything between is ambiguous and calls for a further point or a model of T(N). Blocks: nothing until the interpretation.

## Runs in flight

None.
