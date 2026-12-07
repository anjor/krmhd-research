# Referee: claim C1, the passive scalar's residence time at each N (round 1 of 2)

## Request

Round 1 of 2. Judge claim C1 of the study `studies/05-drain-time/` as a journal referee would, before it can be called a result. The claim, as written in `studies/05-drain-time/claims.md`:

"In the β_i = 0.3 flows, the residence time of a passive scalar (s ≈ 0, Sc = 1) grows with the grid: T_ps = 2.04 ± 0.06, 2.64 ± 0.11 and 3.17 ± 0.15 τ_A at 64³, 128³ and 256³."

Questions:
1. Does the claim hold as stated, given the runs, the window and the errors?
2. What does the setup force? For each part of the setup (the model and its equations, the forcing of the scalar and of the flow, the hyper-resistivity and hypercollisions and how they scale with N, the normalisation, the initial state, the diagnostic T_ps = ⟨W₀⟩/⟨D⊥,₀⟩ and its window), say whether it fixes T_ps or its trend with N whatever the turbulence does.
3. Is the regime the one the claim is about (developed turbulence of the β_i = 0.3 flows at each N)?
4. What is known about how a passive scalar's variance, or its residence time, depends on the dissipation scale in MHD or KRMHD turbulence, and is the claim new against it?

Material (read what you need; the study's journal is not part of the request):
- The question: `studies/05-drain-time/QUESTION.md`; the gates: `studies/05-drain-time/acceptance.yaml`.
- Configs: `studies/05-drain-time/configs/control_s0_n128.yaml`, `control_s0_n256.yaml`; the 64³ run's config `paper/phase-velocity-slices/configs/forced_s0dt.yaml`.
- Raw output (time series and run records): `studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703/`, `studies/05-drain-time/data/controls/P1_control-s0-n256_20261206_005701/` (git-ignored, on this laptop); the 64³ run `P1_forced-s0dt_20261126_195653` (find it under `paper/phase-velocity-slices/data/` or the study's `data/`).
- Scripts: `studies/05-drain-time/derivations/t-ps-check.py`, `t-ps-route2.py`, `t-ps.md`; the run driver `paper/phase-velocity-slices/scripts/run_forced_turbulence.py` and `h1lib.py`; the gates `lab/checks/gates.py`.
- The lab's known results: `lab/known-results.md`.
- The run log: `studies/05-drain-time/runs.md`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.
