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

## Report

VERDICT: INCONCLUSIVE
Round: 1
Judged: Whether the premise of studies/05-drain-time/QUESTION.md holds. The question is whether T, the median of D⊥(m)/W(m) over 2 ≤ m ≤ 16, stops depending on the dissipation past 256³ at β_i = 0.3, M = 64, or keeps growing. I also judged what the setup of the four forced runs forces, and whether one more doubling of N can settle the question.

Premise: The question is open, and its framing is wrong. It is open because no known result gives this drain time's Reynolds-number dependence in KRMHD. The nearest known result is the dissipation anomaly for a passive scalar. Donzis, Sreenivasan & Yeung (2005, JFM 532, 199) find that the mean scalar dissipation becomes independent of the diffusivity once R_λ Sc^(1/2) ≫ 1 when Sc < 1, and once ln Sc / R_λ ≪ 1 when Sc > 1. Here g_m and z± get the same hyperdissipation, so Sc ≈ 1. By the slice decomposition the perpendicular sink acts on passive scalars, so by analogy T should converge in the limit. That result does not say at what N, and it covers a stationary scalar, not the young free energy at m ≤ 16. The framing is wrong because the question offers two outcomes, "has converged" or "keeps growing like ln N". The likeliest outcome is neither: growth that slows but has not stopped. The convergence test in QUESTION.md, a rise "consistent with zero within ~0.6 τ_nl", could only pass if T stopped abruptly. Nothing in the series points that way. The steps per doubling are 5.3 (64³ to 128³) and 6.2 (128³ to 256³). They are not shrinking. The 256³ value, 24.6, sits above both the saturating fit made before that run (about 21.7) and the ln N fit (about 23.7).

What the setup forces: I found nothing that fixes T's value. The fixed-power forcing fixes the injection only, so W ≈ εT ties W to T but does not set T. Two parts of the setup do shape the trend with N.

(a) The hyperdissipation is normalised to the grid, η(k⊥²/k⊥,max²)² with η = 300 fixed (timestepping.py ~l.420 and ~l.600). The damping rate at the cutoff therefore stays fixed while the nonlinear rate there grows roughly as N^(2/3). My rough estimate takes u_out ≈ 0.7 and k_out ≈ 1.5 k₁ from the table, and uses the damping rate at the axis edge, η/4 = 75. The nonlinear rate at that edge comes out about 40 at 64³, about 60 at 128³, about 100 at 256³ and about 160 at 512³. Each doubling then sits closer to under-resolution, and the 512³ run would be under-resolved by about 2×. Energy piling up at the grid scale raises W at fixed D⊥, which raises T. So part of the growth with N could come from the grid itself, and a 512³ run with this η makes that worse. Check the spectra at k ≳ 30 k₁ at 256³ before trusting any 512³ number.

(b) The fixed range 2 ≤ m ≤ 16 samples young free energy. With sκ ≈ 3.8, its age is about 0.4–1.5 τ_A, comparable to the time a scalar takes to cascade to k_d. D⊥/W there measures the leading edge of the cascade, and the farther away k_d sits, the less of that young free energy has reached it. This is physics, not an artefact. It does mean T over this range need not track E_A/ε_A. It does not: T/(E_A/ε_A) goes from 0.88 to 1.59, while E_A/ε_A itself changes by only 10%. The spread of the sink over 2 ≤ m ≤ m_c also grows, from 1.44 to 1.72, so "one T" fits the data less well as N grows.

(c) The initial state does not produce the growth. The 256³ run starts from the 128³ end state, which has the smaller W, with g kept. The window starts at t = 10 ≈ 2.6 T, so the bias left is a few per cent, and if anything it pulls T at 256³ down.

Regime: χ = 0.92–0.97 in every run, so the turbulence is strong and critically balanced. τ_nl = 0.150–0.158. k⊥^(5/3)E_A stays flat within 20% up to 5, 8, 12 and 32 k₁ at 64³, 96³, 128³ and 256³. So 64³ has no inertial range, which the paper says. The hyperdissipation is of low order (k⊥⁴), and the hypercollisions are ν(m/M)⁶. The answer bears on c_T. It cannot bear on a measured m_*. At β_i = 0.3, m_* is "unres." at every N: fewer than one decay length fits below M/2 = 32. At 256³, m_* = 86 is an extrapolation, and the m_* model/fit ratio is already 1.30 at 64³. At M = 64, a 512³ run gives a model m_* ∝ c_T², not a measurement. Measuring m_* ≈ 130 over 1.5 e-folds, as in h1lib.fit_decay_window, needs M of several hundred.

Control and null: There is no control that separates the dissipation from the grid. Every point changes N and k_d together. The study needs a dissipation scan at fixed N, for example 256³ with η = 600, 1200 and 2400, which lowers the effective Re and needs no new grid. Combined with the existing N series, that gives T against k_d without the confound in (a), at a small fraction of the cost of a 512³ run. On the statistics: the paper uses four blocks per window, so each standard error has about 3 degrees of freedom. A difference between two runs then has a 95% interval of roughly ±2.5–3 τ_nl. A rise of about 5 is distinguishable from zero. A rise of 2–4 is the convergence the data would show at, for example, an (N/64)^(-2/3) approach to a T_∞ of order 35, and it is not separable from either outcome. One further point cannot tell slow convergence from ln N growth.

Other explanations: The evidence does not exclude a hyperdiffusive bottleneck or pile-up that grows with N (see (a)). It does not exclude growth of the age-dependent part of the sink rather than of the uniform T. It does not exclude that the four-block standard errors understate the spread. A small start-up transient at 256³ is possible, though it biases T down.

Novelty: Measuring how the compressive (Hermite) free-energy drain time in KRMHD scales with the dissipation would be new. The gap between T and E_A/ε_A, which nearly converges while T does not, is the interesting finding. The study as framed is not set up to explain it.

References checked:
- Donzis, Sreenivasan & Yeung 2005, JFM 532, 199: abstract read on the Cambridge page. It gives conditions for the asymptotic, diffusivity-independent state. It gives neither a rate of approach nor a threshold value of R_λ.
- Buaria et al. 2021, PRL 126, 034504: seen in search results only. It concerns Sc ≫ 1 and is not relevant at Sc ≈ 1.
- lab/known-results.md: read. It has no entry on how the drain time converges.
- refs.bib (Meyrand 2019, Adkins & Schekochihin 2018, Adkins et al. 2025, Nastac 2024): entries read, papers not read. No cited paper claims T converges.
- From the repository: the numbers file .loop/results/numbers-20261126.md §2–3, and sections 06 (T = c_T τ_nl, m_* = (c_T²/2)β/χ²) and 07 (tab:runs, sim:resolution).

For the PI: Whether T depends on the dissipation is a real and open question for P1, but one more doubling of N with η = 300 normalised to the grid cannot settle it, and it adds an under-resolution confound in the same direction as the trend. Reframe the study as T against k_d, using an η scan at fixed 256³ with the N series, and fit a form that allows slow convergence. Separately, P1 should say that m_* at β_i = 0.3 is a model value at every resolution and has not been measured.

Files: /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/QUESTION.md; /Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/configs/forced_beta0p3_n256.yaml; /Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/analysis/h1_pilot.py (P_a block, T_RANGE = (2, 16)); /Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/sections/07-simulations.tex (l.31–58, 195–208); /Users/anjor/repos/anjor/krmhd-research/.venv/lib/python3.13/site-packages/krmhd/timestepping.py (k⊥,max normalisation ~l.420, dissipation factor ~l.600).

Sources:
- [Donzis, Sreenivasan & Yeung 2005, JFM](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/scalar-dissipation-rate-and-dissipative-anomaly-in-isotropic-turbulence/2FC9517049F48CD93833B48A2D176E77)
- [Buaria et al. 2021, PRL (accepted version)](https://link.aps.org/accepted/10.1103/PhysRevLett.126.034504)
