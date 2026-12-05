# Referee: the age-resolved test, round 1

## Request

Round 1 of 2. Judge the premise and the setup of study 05-drain-time's test, before its first runs on it: a 64³ pilot on the laptop, then passive-scalar controls at 128³ and 256³ on Modal.

The setup of the runs, not yet in configs: each tail restarts from a state of a passive-scalar control (s ≈ 0, M = 2), keeps g, sets the density forcing to zero and keeps the Alfvénic forcing (with its own seed), and runs 15 τ_A. At 64³ the states are snapshots of P1's s = 0 run at t = 20, 40, 60 and 80 τ_A and its final state; at 128³ and 256³ they are states of the new controls, which start from the end states of the β_i = 0.3 streaming runs. The scalar's sink by age is to be compared, over ages 0–3 τ_A, with the γ(ϑ) fitted to each N's streaming run.

Questions:
1. Is the question in `QUESTION.md` well posed, and can the comparison that the term `age_sink_match` in `acceptance.yaml` encodes tell apart the outcomes it names?
2. Does any part of the setup fix the scalar's measured sink by age, the streaming γ(ϑ), or their ratio, regardless of the physics? Consider the switch-off, the start states, the normalisation of the decay, the fit of γ(ϑ) to the streaming runs, and the ages compared.
3. Does a known result already answer the question?
4. Is the regime of these runs one in which the answer bears on what P1 says about the sink?

Material:
- The question and its criterion: `studies/05-drain-time/QUESTION.md`, `studies/05-drain-time/acceptance.yaml` (term `age_sink_match`).
- The streaming γ(ϑ) at each N: `studies/05-drain-time/code/age_fit.py`, `studies/05-drain-time/runs/age_fit.json`, and P1's age model `paper/phase-velocity-slices/analysis/h1_age_model.py`.
- Configs: the 64³ s = 0 run `paper/phase-velocity-slices/configs/forced_s0dt.yaml` (header) and `forced_s0.yaml`; the controls `studies/05-drain-time/configs/control_s0_n128.yaml`, `control_s0_n256.yaml`; the streaming runs `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`, `forced_beta0p3_n96.yaml`, `forced_beta0p3_n128.yaml`, `forced_beta0p3_n256.yaml`.
- Driver: `paper/phase-velocity-slices/scripts/run_forced_turbulence.py` (the restart loader, `initial_state`) and the forcing in `paper/phase-velocity-slices/scripts/h1lib.py`.
- P1's account of the sink and its age dependence: `paper/phase-velocity-slices/sections/06-twochannel.tex`, `07-simulations.tex` (§5.5, §5.6).
- References: `lab/known-results.md`, `paper/phase-velocity-slices/refs.bib`.

Return VERDICT SUPPORTED, REFUTED or INCONCLUSIVE on the premise, with your reasons. You have 15 minutes.
