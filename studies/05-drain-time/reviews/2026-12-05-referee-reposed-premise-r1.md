# Referee: the re-posed premise, round 1

## Request

Round 1 of 2. Judge the premise of study 05-drain-time as it is now posed, before its first runs on this question: passive-scalar (s ≈ 0) controls at 128³ and 256³.

Questions:
1. Is the question in `QUESTION.md` well posed? Can the comparison that the term `T_tracks_Tps` in `acceptance.yaml` encodes tell apart the outcomes that `QUESTION.md` names, and support the inference it draws from each?
2. Does any part of the setup fix T_ps, T, their ratio, or the trend of the ratio with N, regardless of the physics? Consider the forcing at fixed power, the hyperdiffusion normalised to the grid, the start of each control from the end state of the paired β_i = 0.3 run with g from zero, the measurements (T as the median of D⊥(m)/W(m) over 2 ≤ m ≤ 16 in the streaming run; T_ps as W(0)/D⊥(0) in the control) and the windows.
3. Does a known result already answer the question?
4. Is the regime of these runs one in which the answer bears on what P1 says about T and its limit?

Material:
- The question and its criterion: `studies/05-drain-time/QUESTION.md`, `studies/05-drain-time/acceptance.yaml` (term `T_tracks_Tps`).
- Control configs: `studies/05-drain-time/configs/control_s0_n128.yaml`, `control_s0_n256.yaml`. The 64³ control: `paper/phase-velocity-slices/configs/forced_s0dt.yaml` (header) and `forced_s0.yaml`, its analysis `paper/phase-velocity-slices/analysis/h1_s0.py` and output `paper/phase-velocity-slices/data/h1_s0.json`.
- Streaming runs at β_i = 0.3, M = 64: `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`, `forced_beta0p3_n96.yaml`, `forced_beta0p3_n128.yaml`, `forced_beta0p3_n256.yaml`. Raw time series: `paper/phase-velocity-slices/data/<run ID>/<run ID>.npz` for the run IDs in `studies/05-drain-time/derivations/t-series.md`.
- Driver: `paper/phase-velocity-slices/scripts/run_forced_turbulence.py`. The measurement of T: `paper/phase-velocity-slices/analysis/h1_pilot.py`. The measurement of T_ps: `studies/05-drain-time/derivations/t-ps.md`.
- P1's account of the sink, including its dependence on the age of the free energy and the s = 0 run: `paper/phase-velocity-slices/sections/06-twochannel.tex`, `07-simulations.tex` (§5.5 "The age of the free energy" and §5.6 "Dependence on resolution"), `08-discussion.tex`.
- References: `lab/known-results.md`, `paper/phase-velocity-slices/refs.bib`.

Return VERDICT SUPPORTED, REFUTED or INCONCLUSIVE on the premise, with your reasons. You have 15 minutes.
