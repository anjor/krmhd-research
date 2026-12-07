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

## Report

VERDICT: REFUTED
Round: 1
Judged: Whether C1 ("T_ps = 2.04 ± 0.06, 2.64 ± 0.11, 3.17 ± 0.15 τ_A at 64³, 128³, 256³; the passive scalar's residence time grows with the grid") can be called a result. The numbers are correct and the rise with N is robust. What is refuted is the rise as a finding. The setup fixes its sign, and its size where the grid is newly resolved matches the trivial range-filling prediction. C1 should be recorded as a measurement, not as a result about the scalar sink.

Premise: Answered by known results. A passive scalar at Sc = 1, forced at large scales in a rough flow, has a k^(-5/3) spectrum (Obukhov–Corrsin). Its variance at fixed injection rises as the dissipation scale shrinks and levels off at the dissipation-anomaly limit. In MHD the density and entropy fluctuations are mixed passively by the Alfvénic cascade and take on its k⊥^(-5/3) spectrum (Lithwick & Goldreich 2001, abstract and §1). The lab already records the anomaly and its slow approach (`lab/known-results.md`, "The residence time of a forced passive scalar": Donzis, Sreenivasan & Yeung 2005, eq. 3.1, in which the residence time still rises roughly ∝ R_λ below R_λ ~ 31). A rise of T_ps at k_d/k_f ≈ 3–20 is what these results predict.

What the setup forces:
- Scalar forcing: white noise at n = 1–2, ε = 0.3. The measured ε_g is 0.33, 0.305 and 0.297 over the windows, so T_ps = W₀/D⊥ ≈ W₀/ε_g measures the scalar variance at fixed injection.
- Hyper-diffusion normalised to the grid, η(k⊥/k_max)^4 with η = 300. At a fixed k⊥ the diffusivity falls 16-fold for each doubling of N. At n = 8 the damping rate is 6.3, 0.39 and 0.024 τ_A⁻¹ at 64³, 128³ and 256³, against a nonlinear rate of about 15. A forced scalar holds more variance when its diffusivity drops, unless it has already reached its anomaly limit. So the sign of the trend is set by the normalisation for any flow in which the runs are not yet converged. The turbulence sets only the size of the rise and whether it levels off.
- Size of the rise (`reviews/2026-12-07-referee-c1-tps-r1/spectra.py`, final 50 τ_A):
  - Shells n ≤ 4 hold W₀ = 0.592, 0.584 and 0.641 at the three grids. Shells n ≥ 5 hold 0.100, 0.209 and 0.288.
  - Compensated n^(5/3)W₀(n) is flat at about 0.5–0.8 out to n ≈ 4 at 64³, n ≈ 12 at 128³ and n ≈ 32 at 256³, then drops.
  - Filling a k^(-5/3) range with C ≈ 0.65 from n_d ≈ 14 to 35 predicts ΔW₀ ≈ 0.65·1.5·(14^(-2/3) − 35^(-2/3)) ≈ 0.076 at n ≥ 9. The measured rise from 128³ to 256³ at n ≥ 9 is 0.072.
- Hypercollisions do not act. D_ν,0 is exactly 0 in all three runs, and g₁ and g₂ hold less than 1e-5 of the free energy.
- Initial state: g starts from zero at 128³ and 256³, and the window starts 40 τ_A later, about 13 T_ps. The 10 τ_A block means show only the first block low, so there is no start-up transient in the window.
- Normalisation: the flow does not change with N. E_A = 0.700, 0.688, 0.738; u_rms = 0.84, 0.84, 0.86. So the trend survives in flow units: T_ps·ε_A/E_A = 0.96, 1.11, 1.31.

Regime: The Alfvénic flow is strong at every N: χ_out = 0.97, 0.94, 0.93. The scalar is not in developed turbulence at every N.
- At 64³ it has no inertial-convective range: dissipation starts at n ≈ 5, against forcing at n = 1–2. At 128³ the range spans about n = 3–12, and at 256³ about n = 3–30.
- k_d/k_f ≈ 3, 8 and 20. By a rough Kolmogorov mapping (my estimate) this puts all three runs in the pre-asymptotic range where known Sc = 1 data still rise.
- The claim's phrase "developed turbulence at each N" fails at 64³.

Control and null:
- Against "no change with N", the result differs clearly. I reproduced 2.0434 (64³, t = 3–103), 2.6363 and 3.1740 (t = 40–90). T_ps in 25 τ_A blocks is 1.92–2.15 at 64³, 2.55–2.71 at 128³ and 3.01–3.27 at 256³, with no overlap between grids.
- Against the trivial prediction (range filling at fixed ε_g), the result does not differ where it can be tested: the n ≥ 9 rise matches it.
- My ACF error estimates on W₀ are larger than the claim's at 256³ (0.10, 0.15, 0.22), but the separate blocks settle the sign.

Other explanations:
- About half of the 128³→256³ rise lies at n ≤ 8, mostly in the forcing shells n ≤ 2, which both grids resolve. Split into contributions to T_ps:
  - n ≤ 8 gives about 2.31 at 128³ and 2.57 at 256³.
  - n ≥ 9 gives about 0.30 and 0.55.
  - Range filling does not predict the n ≤ 8 part. It is 1–3σ on three blocks. It may be slow fluctuation at the forcing scale: at 64³, W₀ in 10 τ_A blocks sat at 0.52–0.54 for 50 τ_A, then at 0.63–0.74.
- Each N is one realisation, so a second seed is needed. If the n ≤ 8 part is noise, the range-filling rise from 128³ to 256³ is about 0.25 τ_A rather than 0.53.
- The windows differ: 64³ uses 100 τ_A, and its final 50 give 2.13. The claim gives 50 τ_A for the controls, while `derivations/t-ps.md` says 75, which gives 2.60 and 3.12.
- Three points cannot tell k_d^(-2/3) convergence from logarithmic growth. The steps are +0.60 and +0.53 ± 0.19 τ_A, against a ratio of 0.63 for convergence and 1 for log growth. So C1 says nothing about the limit.

Novelty: None in the physics. The values of T_ps at 128³ and 256³ are new as inputs for comparing with T in P1. The question to answer is whether T rises by more than this range filling, age by age.

References checked:
- `lab/known-results.md`: read in full.
- Donzis, Sreenivasan & Yeung 2005 (JFM 532, 199): web search confirms the paper and its subject, the scalar dissipation anomaly at Sc = 1, and the energy fit with B ≈ 92. I did not check eq. 3.1 or the scalar values A ≈ 0.4, B ≈ 31 against the full text.
- Lithwick & Goldreich 2001 (ApJ 562, 279): web search, abstract level. The slow and entropy modes are passively mixed by the Alfvénic cascade and share its Kolmogorov spectrum. I did not check §2.4.
- Obukhov 1949, Corrsin 1951, Schekochihin et al. 2009: textbook results, not fetched.
- Configs, `t-ps-check.py`, `t-ps-route2.py`, `t-ps.md`: read. I ran route 1 on all three runs; its budget checks pass.

For the PI:
- Keep the numbers, but restate C1 as a measurement. The rise of T_ps from 64³ to 256³ is what grid-normalised hyper-diffusion does to a forced scalar before convergence. Its small-scale part matches k⊥^(-5/3) range filling, and it does not show whether T_ps has a limit.
- Before treating the 128³→256³ step as more than range filling, the share of that rise at the forcing scales needs a second seed or a longer window.

Files: /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-referee-c1-tps-r1/spectra.py (spectra, flow state, ACF errors). I ran the block splits inline and did not save them.

Sources:
- [Donzis, Sreenivasan & Yeung 2005, JFM 532](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/scalar-dissipation-rate-and-dissipative-anomaly-in-isotropic-turbulence/2FC9517049F48CD93833B48A2D176E77)
- [Lithwick & Goldreich 2001, arXiv astro-ph/0106425](https://arxiv.org/abs/astro-ph/0106425)
