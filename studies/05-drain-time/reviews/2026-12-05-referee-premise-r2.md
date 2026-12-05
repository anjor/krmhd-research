# Referee: the premise, round 2 of 2

## Request

Round 2 of 2. Judge the premise of the study stated in `studies/05-drain-time/QUESTION.md`, and what the setup of its runs forces.

Changed since round 1 (`studies/05-drain-time/reviews/2026-12-05-referee-premise-r1.md`): the PI reframed the question at the check-in recorded in `studies/05-drain-time/check-ins/2026-12-11.md`. `QUESTION.md` now asks how T depends on the dissipation wavenumber past 256³ and whether its growth is slowing. The criterion in `studies/05-drain-time/acceptance.yaml` (term `T_next_point`) judges the next point against two forms fitted to the 64³–256³ series. A passive-scalar control (s ≈ 0, M = 2) is proposed as a stand-in for T past 256³. Also new: the k⊥ spectra and dissipation spectra of the four runs, from `studies/05-drain-time/analysis/resolution_vs_n.py` (output `resolution_vs_n.json`), and the recomputation of T and m_* in `studies/05-drain-time/derivations/` (steps in `t-series.md`).

The runs are forced KRMHD runs at β_i = 0.3 with M = 64 Hermite moments, at 64³, 96³, 128³ and 256³ grid points.

- Configs: `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`, `forced_beta0p3_n96.yaml`, `forced_beta0p3_n128.yaml`, `forced_beta0p3_n256.yaml`. The passive-scalar control at 64³: `paper/phase-velocity-slices/configs/forced_s0dt.yaml`, analysed by `paper/phase-velocity-slices/analysis/h1_s0.py` (output `paper/phase-velocity-slices/data/h1_s0.json`).
- Driver: `paper/phase-velocity-slices/scripts/run_forced_turbulence.py`.
- Measurement of T: `paper/phase-velocity-slices/analysis/h1_pilot.py` (the block that computes `P_a`, around lines 180–235). Measurement of m_*: `paper/phase-velocity-slices/analysis/h1_mstar_scan.py` and `h1lib.fit_decay_window` in `paper/phase-velocity-slices/scripts/h1lib.py`.
- Raw time series: `paper/phase-velocity-slices/data/<run ID>/<run ID>.npz` for the four run IDs listed in `studies/05-drain-time/derivations/t-series.md`.
- The paper's account: `paper/phase-velocity-slices/sections/06-twochannel.tex` and `07-simulations.tex`.
- The dissipation operator: `.venv/lib/python3.13/site-packages/krmhd/timestepping.py`, around lines 420–430 and 595–610.
- References: `lab/known-results.md`, `paper/phase-velocity-slices/refs.bib`.

Questions:

1. Is the reframed question well posed? Can the next point past 256³, judged as `T_next_point` says, tell the two forms apart given the block errors the runs reach?
2. Does any part of the setup fix T, or its trend with N, regardless of the physics? Consider the forcing at fixed power, the hyperdissipation normalised to the grid, the measurement of T as the median of D⊥(m)/W(m) over 2 ≤ m ≤ 16, the averaging window, and the initial state of each run.
3. Is the regime of these runs one in which the answer bears on P1's statements about T and m_*?
4. Does a known result already answer the reframed question?
5. Can the passive-scalar control stand in for T past 256³ if its residence time tracks T at 128³ and 256³? What would it miss?

Return VERDICT SUPPORTED, REFUTED or INCONCLUSIVE on the premise, with your reasons.
