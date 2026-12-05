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

## Report

VERDICT: REFUTED
Round: 2
Judged: Whether the reframed question in studies/05-drain-time/QUESTION.md is well posed and open. It asks whether T/τ_nl keeps a fixed step per doubling of k_d past 256³ or slows toward a limit, and it is judged by one 512³ point against the log form and the levelling form in the T_next_point term. I also judged what the setup forces, and whether a passive-scalar run with s ≈ 0 can stand in for T.

Premise: Largely answered, and the test cannot tell the two cases apart as encoded.
(a) A known result answers the qualitative question. The study's own control gives T_ps = 2.04 τ_A at 64³ (paper/phase-velocity-slices/data/h1_s0.json). The streaming run gives T = 13.15 × 0.150 = 1.97 τ_A (h1_resolution_n.json). So at 64³ T is the residence time of a passive scalar at Pr = 1, because the same η acts on z± and on g (timestepping.py lines 595–610). The flow is rough: the E_A slope is −2.0 to −1.69 (resolution_vs_n.json), well above k⁻³. For a Sc = 1 scalar in such a flow, ⟨χ⟩L/(⟨θ²⟩u′), which is 1/T in outer units, tends to a constant. Donzis, Sreenivasan & Yeung (2005, JFM 532, 199) showed this, and Buaria et al. (2021, PRL 126, 074501, Fig. 1) confirm it with the fit c₁[1 + √(1 + (c₂/Pe_λ)²)], c₁ = 0.36, c₂ = 31. A fixed step per doubling of k_d is the smooth-flow (Batchelor) result. QUESTION.md invokes it, but it does not apply here.
(b) The known crossover form fits the series as well as the log form. I fitted T = A/[1 + √(1 + (1/(x₀P))²)] with P ∝ k_d^{2/3}, using k_d from resolution_vs_n.json (10.4, 16.8, 24.1, 55.4 k₁) and P1's block errors (0.28, 0.60, 0.64, 0.62). The result is χ² = 0.74 on 2 dof, against 0.41 for the log form and 7.3 for the level form. It predicts T/τ_nl = 28.3 ± 1.1 at 512³ and T_∞ ≈ 31. A point at 28.3 falls in the ambiguous band of T_next_point: about 1.7 combined σ from 30.1 and 1.5σ from 26.3, if a 512³ point has σ ≈ 0.6. So the outcome the known physics predicts is "ambiguous", and a point near 30 would not show "no limit" either. Over 64³–256³ the crossover form is indistinguishable from the log form.
(c) The level form with exponent −2/3 is already ruled out. Its weighted χ² is 7.3 on 2 dof. Fitted to 64³–128³ it predicted 21.7 ± 0.9 at 256³, against 24.6 ± 0.6 measured (z = 2.65; h1_resolution_n.json, T_of_N.level.holdout). Only scaling its error by √(χ²/dof) keeps it in play. Nothing known fixes the exponent: lab/known-results.md says no rate of approach is known, and ln x is the p → 0 limit of x^(−p). One point therefore tests only p = 2/3 against p ≈ 0, not slowing against a fixed step. The steps per doubling so far are +5.3 ± 0.7 (64→128) and +6.2 ± 0.9 (128→256). Seeing slowing at 2σ needs the 256→512 step to fall below about 3.7.
(d) Minor: the student's encoding calls a point "ambiguous" when it lies below about 24.7 or above about 31.5. QUESTION.md says "near 26 or below shows the growth slowing".

What the setup forces: Nothing found that forces T or its trend. The checks:
- Forcing at fixed power (ε = 0.3, white in time) fixes the flux, not W/flux.
- Grid-normalised η = 300 with r = 2 makes k_d/k_edge rise by about 2^0.2 per doubling (0.50, 0.54, 0.57, 0.65). That matches K41 balance, η(k_d/k_max)⁴ ~ k_d^{2/3}, so k_d is real and moves 2.3× per doubling. The resolution is worse at each N: the compensated spectrum at 0.9 k_edge goes 0.013 → 0.12, and the share of E_A within 10% of k_edge goes 1.2e-4 → 4.4e-4. At 512³ it extrapolates to about 7–8e-4, near the 1e-3 gate.
- Initial state: the 256³ run restarts from the 128³ end state with g kept. Any leftover relaxation would bias T(256) low, not high, so it cannot make the growth.
- The median over 2 ≤ m ≤ 16 is not forcing but it is a choice. The forcing at k_z = ±1 fixes κ ≈ 1.1 k₁, so the window covers ages √(2m)/(sκ) ≈ 0.5–1.5 τ_A at every N. D⊥/W is not flat in m. From m = 2 to 16 it goes 0.40 → 0.55 at 64³ and 0.195 → 0.31 at 256³. The growth of T from 64³ to 256³ is ×2.07 at m = 2, ×1.98 at m = 9 and ×1.78 at m = 16. The trend in N depends on which m is chosen by up to about 15%, and the two-channel model's uniform drain fails more as N grows.

Regime: At the outer scale the turbulence is strong. τ_nl = 0.150–0.158 against 1/(k₁v_A) = 0.159, so χ ≈ 1. The inertial range does not exist at 64³: the slope is −2.0, fitted over k = 3–6 k₁. At 256³ the slope is −1.69. The crossover fit puts the runs at Pe_λ/c₂ ≈ 0.27 (64³) to 0.85 (256³), that is below or at the crossover to the dissipation anomaly. The series is pre-asymptotic. P1's c_T = 11–16 is about 40% of the extrapolated limit and is not a property of the turbulence.
On m_*: with sκ = 0.548 × 7.04 = 3.86, the model m_* = (sκT)²/2 is about 29 at 64³ and 112 at 256³. At 256³ that is beyond M = 64 and beyond m ≈ 32, where the hypercollision rate 2ν(m/M)⁶ ≈ 0.36 equals D⊥/W. The collisional share of the g injection grows from 0.27 to 0.46. The answer bears on P1's T. It bears on m_* only through the model, since at β_i = 0.3 the break cannot be seen in the fit window 2–32.

Control and null: The s ≈ 0 control matches T at 64³ to 4%, which supports the scalar reading. As a stand-in past 256³, tracking at 128³ and 256³ only calibrates a ratio, and no identity protects that ratio. The control would miss:
- the m-dependence of D⊥/W, which grows with N (T_ps is an all-age W₀/ε, while T is a drain rate at ages 0.5–1.5 τ_A);
- the advection of slices with u ≠ 0 by s·u·δb⊥ and their streaming;
- the (1 − 1/Λ) coupling;
- echo return;
- the collisional channel, whose share rises from 27% to 46%.
It is also costly. W₀ has a correlation time of about 4.8 τ_A and std/mean 0.23, which needs about 100 τ_A windows. The useful null is the control itself: run T_ps(N) and test it against the DSY form.

Other explanations: The fixed step over 64³–256³ is what a converging Sc = 1 scalar does below its crossover, so it does not show unbounded growth. The block errors come from 4 blocks of about 12.5 τ_A, against a W correlation time of about 5 τ_A. Each σ is therefore itself uncertain by about 40%, which matters for 1σ/2σ thresholds. Three of the four runs are near-misses on the steady-state gate (0.153–0.158). All runs share forcing seeds, so their fluctuations may be correlated across N. Mapping Pe_λ ∝ k_d^{2/3} for hyperdiffusion is my assumption, not a measurement.

Novelty: The numbers are new: T_∞/τ_nl, and whether the Hermite drain time follows a Sc = 1 scalar's approach to the dissipation anomaly in KRMHD. "Slowing or fixed step", judged on one point against these two forms, is not a new or decidable question. The open, narrower question is whether T(N)/T_ps(N) stays constant and what T_∞ is.

References checked:
- lab/known-results.md, passive-scalar entry (FGV 2001; Balkovsky & Fouxon 1999; DSY 2005): read.
- DSY 2005: confirmed through Buaria, Clay, Sreenivasan & Yeung, PRL 126, 074501 (2021). I read its text, extracted from the APS accepted manuscript. Fig. 1 and its text say the normalised scalar dissipation at Sc = 1 "asymptotes to a constant for large Taylor-scale Péclet number", with a fit to the DSY data using c₁ = 0.36 and c₂ = 31. I did not see DSY's eq. (1.1) or the legend text, so the form A[1 + √(1 + (B/Pe_λ)²)] is recalled, not read. A search snippet gives the energy fit as A ≈ 0.2, B ≈ 92.
- The known-results line "No rate of approach to the limit is known for real flows" should be qualified by this empirical crossover form.
- I did not read STATE.md, journal/, check-ins/ or reviews/.

For the PI: As posed, the next point cannot answer the question. The level form is already out at 2.6σ, and the known Sc = 1 scalar crossover form fits as well as the log form and lands at 28.3 ± 1.1, in the ambiguous band. Re-pose the study around the scalar dissipation anomaly: fit a crossover form in k_d, run the s ≈ 0 control across N against the DSY form, and test whether T/T_ps stays constant. Separately, make P1 state that c_T at 64³ is pre-asymptotic and that m_* at β_i = 0.3 is a model value beyond M.

Files: /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/QUESTION.md, /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/acceptance.yaml, /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/analysis/resolution_vs_n.json, /Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/h1_resolution_n.json, /Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/h1_s0.json. Crossover-form fit script: /private/tmp/claude-501/s/698204908885/scratchpad/dsy.py.

Sources:
- [Donzis, Sreenivasan & Yeung 2005, JFM 532, 199](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/scalar-dissipation-rate-and-dissipative-anomaly-in-isotropic-turbulence/2FC9517049F48CD93833B48A2D176E77)
- [Buaria, Clay, Sreenivasan & Yeung 2021, PRL 126, 074501 (accepted manuscript)](https://link.aps.org/accepted/10.1103/PhysRevLett.126.074501)
