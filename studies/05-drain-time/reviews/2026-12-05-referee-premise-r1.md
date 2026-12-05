# Referee: the premise of 05-drain-time, round 1 of 2

## Request

Round 1 of 2. Judge the premise of the study stated in `studies/05-drain-time/QUESTION.md`, and what the setup of its runs forces.

The runs are forced KRMHD runs at β_i = 0.3 with M = 64 Hermite moments, at 64³, 96³, 128³ and 256³ grid points. The study would add a point past 256³.

- Configs: `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`, `forced_beta0p3_n96.yaml`, `forced_beta0p3_n128.yaml`, `forced_beta0p3_n256.yaml`.
- Driver: `paper/phase-velocity-slices/scripts/run_forced_turbulence.py`.
- Measurement of T: `paper/phase-velocity-slices/analysis/h1_pilot.py` (the block that computes `P_a`, around lines 180–235). Measurement of m_*: `paper/phase-velocity-slices/analysis/h1_mstar_scan.py` and `h1lib.fit_decay_window` in `paper/phase-velocity-slices/scripts/h1lib.py`.
- The paper's account: `paper/phase-velocity-slices/sections/06-twochannel.tex` and `07-simulations.tex` (table `tab:runs` and the subsection "Dependence on resolution").
- The dissipation operator: `.venv/lib/python3.13/site-packages/krmhd/timestepping.py`, around lines 420–430 and 595–610.
- References: `lab/known-results.md`, `paper/phase-velocity-slices/refs.bib`.

Questions:

1. Is the question well posed? Can a further doubling of the resolution with this setup tell "T has converged" from "T keeps growing", given the block errors the runs reach?
2. Does any part of the setup fix T, or its trend with N, regardless of the physics? Consider the forcing at fixed power, the hyperdissipation normalised to the grid, the measurement of T as the median of D⊥(m)/W(m) over 2 ≤ m ≤ 16, the averaging window, and the initial state of each run, padded from the run at the next lower resolution.
3. Is the regime of these runs (χ ≈ 1, their Alfvénic spectra, the order of the hyperdissipation) one in which the answer bears on P1's statements about T and m_*?
4. Does a known result already answer whether a drain time of this kind converges with the Reynolds number in this regime?

Return VERDICT SUPPORTED, REFUTED or INCONCLUSIVE on the premise, with your reasons.
