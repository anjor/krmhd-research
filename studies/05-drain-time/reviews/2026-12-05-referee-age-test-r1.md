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

## Report

VERDICT: INCONCLUSIVE
Round: 1
Judged: The premise and setup of 05-drain-time's age-resolved test, before any runs. The test switches off the density forcing on passive-scalar controls (s ≈ 0, M = 2), measures the scalar's survival S(ϑ) from the decay, and compares r = ⟨γ_scalar⟩/⟨γ_streaming⟩ over ages 0–3 τ_A with the γ(ϑ) fitted to each N's β_i = 0.3, M = 64 run. The term is `age_sink_match`: match if the 2σ interval of r lies inside [0.9, 1.1], differ if it excludes 1.

Premise: Open, but narrower than it reads.
- No paper gives the age-resolved perpendicular sink of streaming Hermite moments against a scalar at a finite dissipation wavenumber tied to the grid.
- Two known results bear on it.
  - Lithwick & Goldreich (2001, ApJ 562, 279, §2.4): fields that travel along the field lines, like slow waves, are mixed across the field by the Alfvén waves as a passive scalar is ("travelling eddies").
  - The slice decomposition in lab/known-results.md: each slice is exactly a passive scalar that streams along the perturbed field at s·u·v_A.
- In ideal RMHD, d/dt = ∂_t + u⊥·∇ commutes with ∇∥ = ∂_z + b⊥·∇, because frozen flux gives d b⊥/dt = ∇∥u⊥. In Lagrangian labels the streaming operator is therefore fixed in time. Streaming only changes the phase of each eigencomponent (field-aligned wavenumber κ) of the injected pattern. A κ-component's perpendicular structure at age ϑ, and hence its perpendicular dissipation, is the same at every streaming speed.
- So at every age the summed streaming free energy carries the scalar's κ weights. Without hypercollisions and κ-cross terms, it is removed as the scalar of the same age. r ≈ 1 is what the equations lead one to expect.
- What the test actually probes:
  1. The breaking of frozen flux by the hyper-resistivity, which acts in the same k-range as the sink.
  2. A κ-dependent sink combined with the m–age–κ weighting of the fit over 1 ≤ m ≤ 32. P1 already reports that D⊥/W rises above M/2 because the free energy that survives has larger κ.
  3. The model's mapping from m to age.
- The question should say this.

What the setup forces:
- Nothing numerically forces r.
- The switch-off is clean.
  - g is passive in KRMHD, so the flow is unchanged.
  - The forcing is white in time (h1lib.py WhiteForcing). In the ensemble mean, W(τ) = ε∫_τ^∞ S, so −dW/dτ = D⊥,0(τ) = ε S(τ) holds exactly.
  - Normalisation sets S(0) = 1 on both sides. ⟨γ⟩ over 0–3 is −ln S(3)/3, so r compares survival at age 3. It does not compare the age profile.
  - Recommendation: take S(τ) = D⊥,0(τ)/ε from the dissipation diagnostic, not W(τ)/W(0) of one realisation. A single tail's W(0) is not ε·T_ps.
- The age window is set by the fit's support. age90_top is 2.93–3.00 τ_A at every N (age_fit.json), fixed by linear phase mixing at κ₁ ≈ 1.14 k₁. That is appropriate.
- The streaming side of r is almost 1/T. I computed ⟨γ_stream⟩ over 0–3 from age_fit.json: 0.511, 0.414, 0.372, 0.280 at 64³, 96³, 128³, 256³. Against 1/T = 0.508, 0.403, 0.352, 0.257, that is 1.01–1.09/T.
- The mean is what the streaming data constrain; the shape is not. At 64³, P1's β_i = 0.1 fit (γ₀ = 0.03, ϑ_c = 0.76) and the study's β_i = 0.3 fit (γ₀ = 0.19, ϑ_c = 1.24) give the same mean, 0.511. The single-number statistic is the right choice.
- At 256³ the fit sits on two bounds: t_c = 20.0 (bound 20) and g1 = 2.99 (bound 3.0), with σ(g1) = 11.5 and σ(t_c) = 84. Over 0–3 its γ is effectively 0.071 + 0.146ϑ. The J^TJ covariance in age_fit.py is not valid at a bound, so the σ of the streaming side that enters r is not yet defined at 256³. rms_ln also rises tenfold, from 0.005 at 64³ to 0.048 at 256³.
- At 64³ the outcome is close to predetermined. P1 §5.5 measures T_ps = 2.04 ± 0.06 τ_A against 2.09 predicted, and the study's fit predicts 2.03. Ages 0–3 hold about 85% of ∫S, so r ≈ 1 there is not independent of that match. The pilot is a check of the method; it should be labelled as one.

Regime:
- β_i = 0.3, so s = 0.55, at χ ≈ 1.
- k_d grows from 10 k₁ to 55 k₁ with η normalised to the grid. The hyper-Schmidt number is 1 (same η, r = 2 for the scalar and the flow).
- T/τ_nl runs from 13.2 to 24.6, with T = 1.97–3.89 τ_A. T_ps is about 2–3 τ_A, roughly 14–20 τ_nl.
- These are the runs and the dissipation range on which P1 makes its claim. P1 itself calls γ(ϑ) "a property of the dissipation range of our 64³ runs". So the test bears on P1's sink claim at these N.
- It does not reach the asymptotic regime. The fitted S(3) grows from 0.22 to 0.43 from 64³ to 256³, so a growing share of the residence lies past the compared window. lab/known-results.md (Donzis et al. 2005) puts the scalar's residence time levelling off only past R_λ ~ 30, which these runs may not reach.

Control and null:
- The null is r = 1. The match rule needs σ_r ≤ 0.05.
- On the scalar side there are 2–3 single-realisation tails. At 64³ the scalar's W varies by 23–25% about its mean, with a correlation time of 4.8 τ_A, longer than the 3 τ_A window. My rough estimate is σ(⟨γ⟩) of 15–30% per tail, so about 10–20% with three tails. This is not measured.
- If that holds, "match" cannot be reached, and only a large difference (> ~30–40%) can return "differ". The test then returns INCONCLUSIVE by default.
- Measure the scatter between tails in the 64³ pilot (five states are available) before buying tails at 128³ and 256³.

Other explanations: A "differ" at 128³ or 256³ would not show by itself that the streaming moments are not removed as a scalar. The evidence would not exclude:
- The linear age map failing at larger N. P1 §5.6 finds that the κ tail along the lines and the u⊥ share along the lines grow with N, and names relabelling of the field lines by the hyperdissipation as a candidate.
- The κ-weighting of the fit range.
- A γ(ϑ) on the bounds whose fitted form does not suit the data at that N.

A "match" could equally be a three-parameter fit absorbing these.

A model-free comparator removes the model's age altogether. Switch off the density forcing in the streaming run itself and measure the summed perpendicular dissipation D⊥,tot(τ)/ε, keeping track of the hypercollisional loss. In ideal KRMHD this equals the scalar's S(τ). Only the 0–3 τ_A window is needed, so about 5 τ_A per tail; scaling from P1's 330 h for 60 τ_A, that is roughly 27 A100-h per tail at 256³.

Novelty:
- If the test can be decided: a direct, age-resolved measurement of a passive scalar's sink at 128³ and 256³ in KRMHD with grid-tied hyper-dissipation, set against the streaming free energy.
- The expectation that they agree is not new. It follows from frozen flux and from the slice result, and it is LG01's picture.
- A measured departure that grows with N and is traced to non-ideal relabelling would be new.

References checked:
- Lithwick & Goldreich 2001: fetched the arXiv full text (ar5iv). §2.4 says the transverse mixing of slow waves by Alfvén waves "is analogous to the mixing of a passive scalar" ("travelling eddies"). §3 says the entropy mode mixes "identical to ... a passive scalar". It is in refs.bib.
- lab/known-results.md: read the slice decomposition (exact passive scalars streaming at s·u·v_A) and the residence-time entry (Falkovich, Gawędzki & Vergassola 2001; Donzis et al. 2005). I did not re-fetch those papers.
- P1 07-simulations.tex §5.5: read. T_ps = 2.04 ± 0.06 against 2.09 predicted; γ₀ = 0.03, γ₁ = 0.67, ϑ_c = 0.76 at β_i = 0.1; and the claim that γ(ϑ) is a property of the dissipation range.
- P1 §5.6: read the κ-tail passage only.
- The frozen-flux commutation is a standard RMHD identity, which I derived. I did not check it against a specific paper.
- I did not check Chandran, Mallet & Meyrand (2026), Adkins & Schekochihin (2018) or Schekochihin et al. (2016) for an age-resolved result.

For the PI:
- The premise is open and the setup does not rig r, but as encoded the test probably cannot return "match". The 256³ streaming side has no valid error, and a "differ" would not say whether the sink or the model's age map is at fault.
- Before round 2:
  1. Get the scatter between tails from the 64³ pilot, computing S from D⊥,0(τ)/ε.
  2. Replace the J^TJ errors at 128³ and 256³ with a profile-likelihood or block-bootstrap error on ⟨γ⟩ over 0–3.
  3. Consider forcing-off tails of the streaming runs as the model-free comparator.

Files I used:
- studies/05-drain-time/QUESTION.md
- studies/05-drain-time/acceptance.yaml
- studies/05-drain-time/runs/age_fit.json
- studies/05-drain-time/code/age_fit.py
- paper/phase-velocity-slices/sections/07-simulations.tex

Sources:
- [Lithwick & Goldreich 2001, arXiv astro-ph/0106425](https://arxiv.org/abs/astro-ph/0106425)
- [ar5iv full text](https://ar5iv.labs.arxiv.org/html/astro-ph/0106425)
