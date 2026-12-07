# Referee: the setup of the forcing-off tails of the streaming runs (round 1 of 2)

## Request

Round 1 of 2. Before any run, judge the premise and the setup of a measurement in the study `studies/05-drain-time/`: forcing-off tails of P1's β_i = 0.3, M = 64 streaming runs at 64³ and 128³, meant to measure the perpendicular sink of the streaming free energy by age (time since injection) and compare it with the s ≈ 0 passive scalar's at the same N, with no map from Hermite moment m to age.

Questions:
1. `QUESTION.md` says that in ideal KRMHD the perpendicular sink of the streaming free energy equals the non-streaming scalar's at each age. Does it? Consider the slice decomposition in `lab/known-results.md` (each slice carried by the E×B flow and streaming along the perturbed field at s·u·v_A), and Schekochihin et al. (2009, ApJS 182, 310), §6.3.
2. What does the setup force? For each part (the model; the white-in-time density forcing; the two sinks, the hyper-resistivity and the hypercollisions, and the share of the loss each takes; the start states; the comparison with the scalar tails; the estimator), say whether it fixes the perpendicular survival S⊥(a), or its ratio to the scalar's survival S_sc(a), whatever the turbulence does.
3. Does the estimator in `derivations/streaming-tails.md` measure what it says it measures, in the real runs as well as in its toy checks?
4. What do known results say the ratio r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ over ages 0–3 τ_A should be, and would a measurement of it be new?

Material (read what you need):
- `studies/05-drain-time/QUESTION.md`; `lab/known-results.md`.
- Configs: `studies/05-drain-time/configs/stail_n64_t*.yaml`, `stail_n128_t*.yaml`, written by `code/make_streaming_tail_configs.py` from `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml` and `forced_beta0p3_n128.yaml`. The parent runs' time series: `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/`, `P1_forced-beta0p3-n128_20261018_184515/`.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`, `streaming-tails-check.py`, `streaming-tails-route2.py`.
- The scalar side: `studies/05-drain-time/configs/pilot2_tail_n64_t*.yaml`, `tail_n128_t*.yaml`; `code/tail_sink.py`; claim C2 in `studies/05-drain-time/claims.md`; `reviews/2026-12-07-referee-c2-age-sink-r1.md`.
- P1's age model: `paper/phase-velocity-slices/analysis/h1_age_model.py`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r1/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.

## Report

VERDICT: REFUTED
Round: 1
Judged: The premise and setup of the planned forcing-off tails of P1's β_i = 0.3, M = 64 streaming runs at 64³ and 128³. The tails are meant to measure the perpendicular survival S⊥(a) of the streaming free energy, and r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ over 0–3 τ_A, against the s ≈ 0 scalar tails. The point was to test QUESTION.md's claim that the two sinks are equal at each age in ideal KRMHD, and to read any difference as frozen-flux breaking, κ-weighting or the m-to-age map.

Premise: Wrong as stated. It is not a known result, and in general it is false.
- S09 §6.3 (eqs 214–216) shows only that b̂·∇ = ∂/∂s₀ is fixed in the Lagrangian labels of u⊥. Its conclusion is that there is no parallel cascade (b̂·∇δn does not grow). It says nothing about the perpendicular sink being independent of streaming.
- In those labels the streaming solution is g(r₀,a) = g_init moved along the field lines of B(t′) by w·a, with w = s·u·v_A. Its perpendicular gradient is therefore (∇Φ_{−wa})ᵀ∇g_init, where Φ is the field-line map. That gradient grows as the field lines separate. The non-streaming scalar has no such factor.
- An exact ideal counterexample: a static sheared field Ψ(x) is an RMHD equilibrium. In it, g = g_init(x, y − w b_y(x)t, z − wt), so ∂ₓg grows ∝ t, while the w = 0 scalar does not change. This is classical shear phase mixing (Heyvaerts & Priest 1983).
- "Streaming only changes the phase of each field-aligned component" holds only if the injected g is aligned with B. Here it is not: the forcing is at |k_z| = 2π and k⊥ = 2π–4π, with b_rms ≈ 0.81 and χ ≈ 1.6–2.5, so δb·∇⊥g_init is comparable to ∂_z g_init.
- S09 §2.5, eq. (30), says the same thing in another form: a slow mode moving at speed w along the field is advected by a different mix of Z± than the entropy mode. Each slice is advected by ½(1+w̃)Z⁺ + ½(1−w̃)Z⁻, which is a different flow for each w. S09 §2.6 and LG01 give only the same scalings, not equal rates.
- So the null the test is built against does not hold. A measured r_dir ≠ 1 could come from ideal streaming along tangled field lines, a cause QUESTION.md does not list.
- QUESTION.md cites "Lithwick & Goldreich (2001, §2.4)". S09's text refers to "Lithwick & Goldreich 2001, and §§ 2.4–2.6", which are S09's own sections. The citation is probably mixed up; check it.

What the setup forces:
- The model (linear and passive in g): fixes neither S⊥ nor S⊥/S_sc.
- The white-in-time density forcing, independent of the flow: it makes the cohort sum in step 4 valid. The streaming and scalar runs use the same generator (perp_lowkz, |n_z| = 1, shells 1–2), so the injection is matched. It forces no ratio.
- The two sinks: this is the main problem. Hypercollisions take a large and N-dependent share of the loss. My script `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r1/share.py` gives, over t ≥ 16:
  - 64³: ε = 0.301, D⊥ = 0.219, D_ν = 0.082, so D_ν/(D⊥+D_ν) = 0.27.
  - 128³: ε = 0.303, D⊥ = 0.186, D_ν = 0.113, so the share is 0.38.
  Hypercollisions remove high-κ free energy at ages of about 2–3 τ_A, inside the window. Near k_d, dissipation decorrelates g along the field at k∥A (the LG01 argument quoted in S09 §6.3), so high κ goes with high k⊥. The two sinks then compete for the same free energy. The survivor-weighted γ⊥ is pulled toward low-k⊥ free energy, and r_dir is biased upward by an amount set by ν, M and N, none of them physics. Step 9 removes D_ν from the budget but not this selection. The derivation calls the κ-weighting "probed physics", but here it is a closure artefact.
- Start states: fine. They sit at t = 20–65 (64³) and 20–60 (128³), inside the steady window, 5 τ_A apart, with W/ε = 1.70 and 1.94 τ_A. The Alfvénic forcing stays on with fresh seeds. At 128³, (D⊥+D_ν)/ε = 0.986, so S(0) is off by 1.4%. That is minor.
- Comparison with the scalar tails: the scalar comes from a different flow realisation (forced_s0dt, M = 2). The 64³ Alfvénic statistics match (E± = 0.334/0.355 against 0.346/0.331, χ_u 1.59 against 1.60). The 128³ streaming parent is imbalanced (E⁻/E⁺ = 1.28), so check the 128³ scalar parent's flow before comparing.
- Estimator: forces nothing (see below).

Estimator: Steps 1–9 are exact for a linear, stationary system with white forcing, and the toy checks confirm that algebra. In the real runs the assumptions also hold: white forcing, Alfvénic forcing on, stationary starts. So it does measure the survivor-weighted γ⊥ = ℓ⊥/S. What it does not measure is a perpendicular sink comparable to the scalar's: with 27–38% competing loss, the survivors are filtered. The toys use a fixed or telegraph flow, so they cannot test that interpretation. Another limit is noise: 10 tails at 64³ and 5 at 128³, with S(3) ≈ 0.15–0.2 in the denominator of ∫C′/S.

Regime: Strong, balanced turbulence at 64³ (χ_u = 1.60, E⁺/E⁻ = 1.05); χ_u = 1.81 and E⁻/E⁺ = 1.28 at 128³. Typical slice speeds are s·u ≈ 0.55 u v_A. The runs are not in the collisionless regime the "ideal KRMHD" claim refers to: 27–38% of the loss goes through the ν(m/M)⁶ closure, and 7–8.5% of W sits at m ≥ 32.

Control and null: The stated null (equal sinks) is not a valid null. The existing parents already hint against it. The streaming run's perpendicular loss per unit free energy is D⊥/W = 0.43 per τ_A. For the scalar it is ε/W = 1/T_ps = 1/3.73 = 0.27 per τ_A. The streaming survivors are younger, which in a cascade should lower that rate, not raise it. This crude estimate suggests γ⊥ > γ_sc (r_dir < 1). It is not conclusive, because the scalar's long-lived survivors also lower its mean. No control separates the closure from the physics.

Other explanations not excluded:
- Hypercollisional selection, whose size changes with N.
- A different flow realisation or imbalance between the scalar and streaming parents.
- Ideal field-line-separation phase mixing.
- Hyper-resistive breaking of frozen flux.
- Tail-count noise.

Needed:
1. A ν/M control: M = 128 with ν rescaled, or a ν scan, on a few 64³ tails.
2. A check that the Alfvénic statistics of the paired parents match at each N.
3. A restated null in which r_dir is an open quantity, not an equality.

Novelty: An age-resolved, map-free comparison of the perpendicular sink with and without streaming would be new; I know of no published measurement. Known results give only a twiddle expectation. An Elsasser crossing-time estimate gives a mixing rate roughly independent of w for |w| < v_A in balanced turbulence, rising ∝ |w|/v_A above that. That suggests r_dir = 1 to within some tens of percent, with no known sign. Meyrand et al. (2019) "fluidisation" points the same way. As set up, though, the result cannot be read cleanly.

References checked:
- Schekochihin et al. (2009, ApJS 182, 310): fetched the arXiv PDF (0704.0044v3) and read §6.3 (eqs 214–219, fig. 7, footnote 26), §2.4–2.5 (eqs 28–30) and the LG01 citation at §1.
- Lithwick & Goldreich (2001), Heyvaerts & Priest (1983), Meyrand et al. (2019): cited from memory, not fetched.
- Lab results: `lab/known-results.md` (slice decomposition) and the parent time series, which I computed from.

For the PI: QUESTION.md's equality claim misreads S09 §6.3. Frozen flux stops a parallel cascade, but it does not stop streaming along tangled field lines from creating perpendicular structure (exact counterexample: a sheared field). On top of that, hypercollisions take 27–38% of the loss, so the survivor-weighted γ⊥ is filtered. Before running, restate r_dir as an open quantity and add a ν/M control and a flow-match check.
