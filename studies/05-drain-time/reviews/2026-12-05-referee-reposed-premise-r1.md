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

## Report

VERDICT: REFUTED
Round: 1
Judged: Whether the premise of 05-drain-time, as posed, is sound. The premise is that comparing T/T_ps at β_i = 0.3, M = 64 across 64³, 128³ and 256³ (term `T_tracks_Tps`, 2σ band about 0.970 ± 0.052) can show whether the cascade drains the Hermite free energy as it drains a passive scalar. The question then infers P1's first branch (T levels off) if the ratio holds, and "what the scalar lacks" if it drifts.

Premise: Partly open and partly answered. Whether T/T_ps stays fixed with N has not been answered by any paper I know. The limit T_ps approaches is answered in kind but not in value. In a rough flow a forced passive scalar has a dissipative anomaly, so T_ps/τ_nl converges (Shraiman & Siggia 2000; Falkovich, Gawędzki & Vergassola 2001, eqs. 139 and 151, as `lab/known-results.md` cites them; Donzis, Sreenivasan & Yeung 2005, eq. 3.1). No theory gives the rate of approach. DSY's constants come from isotropic Navier–Stokes with mean-gradient forcing and ordinary diffusion, so they do not carry over to a white-forced scalar in RMHD with k⊥⁴ hyperdiffusion. The open part is real. The flaw is that the chosen comparison cannot answer it (next item).

What the setup forces: The two measurement definitions make T/T_ps change with N even when the streaming moments are cascaded exactly as the scalar is.
- T is 1/median of D⊥(m)/W(m) over 2 ≤ m ≤ 16. Those moments hold free energy of age ϑ_m = √(2m)/(sκ₁) ≈ 0.51–1.44 τ_A. That window is fixed by s and κ₁ and does not depend on N.
- T_ps = W(0)/D⊥(0) is the scalar's mean residence time, ∫S(ϑ)dϑ, an average over all ages.
- Under P1's own common age-dependent sink γ(ϑ), the ratio therefore depends on where the fixed window sits on γ's profile. That profile changes with N: T doubles from 1.97 to 3.89 τ_A, and the max/min of D⊥/W over 2 ≤ m ≤ m_c grows from 1.44 to 1.72 (07-simulations.tex §5.6).
- The study's own `studies/05-drain-time/derivations/age-window.py` (I ran it) shows this. If the 64³ sink is stretched in age by λ = 2, T/T_ps moves by +45%. If only the plateau γ₁ is halved, it moves by +14%.
- The lab's 64³ data show the same effect at fixed N. The sinks fall on one curve in age (§5.5), yet T/T_ps is 1.16, 0.96 and 0.81 at β_i = 1, 0.3 and 0.1, a 40% spread from the age window alone.
- With σ ≈ 5% at 64³ and similar errors at higher N, the 2σ band is about ±15%. Whether the term reports "tracks" or "drift" is therefore decided by how γ(ϑ) changes shape with N, which neither T nor T_ps measures.
- So a drift does not show that the growth "lies in what the scalar lacks". A hold does not show that the growth is the scalar's approach to its anomaly. Even an exact hold over 64³–256³ says nothing about the ratio beyond 256³, so it cannot settle P1's first branch.

The other parts of the setup force nothing harmful:
- Forcing at fixed power fixes T_ps = W₀/ε_g in a steady state, which is benign.
- The grid-normalised η moves k_d out alike in both runs. Since P1 attributes γ(ϑ) to the dissipation range of these runs (§5.5), T and T_ps growing together is expected from the shared dissipation, whatever the streaming does.
- Starting each control from the paired run's end state is not a forcing, but it is a protocol mismatch. The 64³ anchor control started from the spin-up and shares its flow window with the streaming run. At 128³ and 256³ the control samples a later stretch of the flow (t ≈ 66–156), so the ratio's flow noise differs between the anchor and the new points.
- The scalar's slow fluctuations (std/mean 0.25, correlation time 4.8 τ_A) leave 10–12 τ_A blocks only about two correlation times long, so the 4- and 5-block errors may underestimate σ.

Regime:
- χ = 0.92–0.97 and τ_nl = 0.150–0.158 at every N.
- k_d ≈ 10 k₁ at 64³ and 55 k₁ at 256³ against k⊥,out ≈ 1.55 k₁, so k_d/k_out ≈ 7–40.
- The compensated spectrum is flat to k⊥/k₁ = 5, 8, 12 and 32 at 64³, 96³, 128³ and 256³.
- By the K41 map (R_λ ∝ (k_d L)^{2/3}) the equivalent R_λ is roughly 10–70, depending on how L is defined. That straddles DSY's B ≈ 31, so the runs are pre-asymptotic.
- The ages that set T (3–10 τ_nl) are a shrinking fraction of T itself, about 0.13–0.37 T at 256³. T at high N is therefore set by young free energy.
- Three points over a factor 4 in N cannot separate a log form from T_∞ − B(N/64)^{−2/3}; the study's own 512³ planning concedes this.
- The runs bear on P1's statement only as a longer series of dissipation-range properties, not on the limit.

Control and null: The ratio criterion has no correct null. Under the hypothesis being tested (one sink for scalar and streaming moments), the expected T/T_ps at 256³ is not 0.970. It is 0.97 shifted by +14% to +45%, depending on how γ(ϑ) changes, per the study's own model. The right null is P1's 64³ test, done at each N: fit γ(ϑ) to the streaming run's D⊥(m)/W(m) against age, predict T_ps = ∫S dϑ, and compare with the measured T_ps (2.09 predicted against 2.04 ± 0.06 measured at 64³). If 1/T_ps at 256³ (about 4 τ_A) lies beyond the ages that 2 ≤ m ≤ 16 sample at β_i = 0.3, older free energy is needed for the plateau. That means lower β_i at the same N, or a control that measures the scalar's sink as a function of age directly, for example a scalar whose forcing is switched off.

Other explanations: The comparison does not exclude:
- Drift from the age window alone, as above.
- Cancelling effects that leave the ratio flat while the physics differs. For example, a stretching γ (which raises the ratio) could be offset by refinement from streaming along separating field lines (Rechester & Rosenbluth 1978), which may grow with N because the field-line separation rate at k_d does.
- Flow-segment differences between the anchor and the higher-N controls.
- A residual transient in the 256³ streaming run, which began from the padded 128³ state with its window at 10–60 τ_A.
- Block errors that are too small for the scalar's slow fluctuations.

Novelty: T_ps(N) for a white-forced passive scalar in hyperdiffusive KRMHD/RMHD turbulence at 128³ and 256³ would be a new measurement. It would also be a useful check on whether DSY-type convergence appears in these runs. If T_ps doubles like T over 64³–256³, it already contradicts DSY's form with B ≈ 31 at R_λ ≳ 30. The cross-N ratio as posed adds nothing that can be interpreted.

References checked:
- Donzis, Sreenivasan & Yeung 2005 (JFM 532, 199). Existence, title and abstract confirmed via Cambridge. The energy-dissipation fit (A ≈ 0.2, B ≈ 92, their eq. 1.1) is confirmed second-hand via McComb et al. (arXiv:1406.6317). I could not retrieve the text of eq. 3.1, so A ≈ 0.4 and B ≈ 31 for the scalar are as `lab/known-results.md` states them and not independently verified.
- Shraiman & Siggia 2000, Falkovich–Gawędzki–Vergassola 2001, Drivas & Eyink 2017 and Rechester & Rosenbluth 1978: checked only that P1 and known-results cite them for what the question uses (anomaly; streaming-induced cross-field refinement). Their texts were not opened.
- P1 sections 06, 07 (§§5.1, 5.5, 5.6) and 08, `h1_s0.json`, the configs, `acceptance.yaml`, and `derivations/t-ps.md`, `t-series.md`, `age-window.py` (run) and `ratio-64.py`: read.

For the PI: The term `T_tracks_Tps` cannot tell "cascaded as a passive scalar" from its alternatives. The study's own age-window model predicts a 14–45% drift of T/T_ps under the common-sink hypothesis, against a ±15% band. Run the controls if T_ps(N) is wanted for its own sake, but re-pose the test as an age-resolved one: at each N, predict T_ps from the γ(ϑ) fitted to that N's streaming run and compare. Drop the inferences to P1's branches from a ratio that holds or drifts.

Files: studies/05-drain-time/QUESTION.md, studies/05-drain-time/acceptance.yaml, studies/05-drain-time/derivations/age-window.py, paper/phase-velocity-slices/sections/07-simulations.tex, paper/phase-velocity-slices/data/h1_s0.json

Sources:
- [Donzis, Sreenivasan & Yeung 2005, JFM (Cambridge)](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/scalar-dissipation-rate-and-dissipative-anomaly-in-isotropic-turbulence/2FC9517049F48CD93833B48A2D176E77)
- [McComb et al., Energy transfer and dissipation in forced isotropic turbulence (arXiv:1406.6317)](https://arxiv.org/pdf/1406.6317)
