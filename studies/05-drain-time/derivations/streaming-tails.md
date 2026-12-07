# The streaming moments' perpendicular sink by age, from forcing-off tails

What this gives: the perpendicular sink rate γ⊥(a) of the β_i = 0.3, M = 64 free energy at age a (time since injection), and its survival S⊥(a) = exp(−∫₀ᵃ γ⊥), measured from forcing-off tails of the streaming runs. P1's map from Hermite moment m to age is not used. The result compares directly with the scalar's survival S_sc(a), which the scalar tails measure (claim C2, route A).

Notation: g = (g₀, …, g_M) is the compressive distribution function in Hermite moments. W[g] is its free energy, Σ_m W(m), in the norm the driver uses. D⊥[g] is the loss of W to the hyper-resistivity η(k⊥/k_max)⁴, summed over m (the driver's `acc_loss_eta`). D_ν[g] is the loss to the hypercollisions ν(m/M)⁶ (`acc_loss_nu`). ε is the mean injection rate into W (`acc_inj_g`, into g₀ only). A bar denotes the ensemble mean over tails.

1. **The model is linear in g.** In KRMHD the Alfvénic fields evolve independently of g, and g obeys ∂g/∂t = L(t) g + f(t) e₀. L(t) holds the advection by the Alfvénic flow, the streaming along the perturbed field lines that couples m to m ± 1, and the two sinks. f is the density forcing, white in time, Gaussian, and independent of the flow (Schekochihin et al. 2009, §6). So g(t) = ∫_{−∞}^{t} U(t, t′) f(t′) e₀ dt′, where U is the propagator of L in one realisation of the flow.

2. **What conserves W and what removes it.** In W's norm the advection and the streaming conserve W, and the sinks remove it at D⊥ ≥ 0 and D_ν ≥ 0. So for f = 0, dW/dt = −D⊥ − D_ν. The runs check this budget each step: `acc_err_W` is below 10⁻⁶ of the loss.

3. **A cohort.** Inject unit free energy at time t′ in the forced direction, and follow it with U in the same flow. Its mean free energy at age a, averaged over t′ and the flow, is the survival S(a), with S(0) = 1. Its mean loss rates through the two sinks are ℓ⊥(a) and ℓ_ν(a). By step 2, dS/da = −ℓ⊥(a) − ℓ_ν(a).

4. **The forced state is a sum of independent cohorts.** The forcing is white in time and independent of U. So in the mean of any quadratic form of g, the cross terms between injections at different times vanish. The mean of the form is ε times the integral over ages of the cohort's mean form. In the forced steady state, W̄ = ε∫₀^∞ S(a) da, and D̄_x = ε∫₀^∞ ℓ_x(a) da for x = ⊥, ν.

5. **A tail.** Switch f off at t₀. At t₀ + τ only the cohorts injected before t₀, whose ages are now at least τ, remain. So W̄(τ) = ε∫_τ^∞ S(a) da, and D̄_x(τ) = ε∫_τ^∞ ℓ_x(a) da.

6. **The survival from the losses.** Add D̄⊥ and D̄_ν from step 5 and use step 3: D̄⊥(τ) + D̄_ν(τ) = ε∫_τ^∞ (−dS/da) da = ε S(τ). So S(τ) = [D̄⊥(τ) + D̄_ν(τ)]/ε. At τ = 0 this gives D̄⊥ + D̄_ν = ε, the forced run's balance. For the scalar, D_ν = 0 and this is route A of `code/tail_sink.py`.

7. **The free energy decays at the total loss.** Differentiate step 5: dW̄/dτ = −ε S(τ) = −[D̄⊥(τ) + D̄_ν(τ)]. This is step 2 averaged, and the second data route checks it.

8. **The perpendicular rate at age τ.** Define γ⊥(τ) = ℓ⊥(τ)/S(τ): the cohort's perpendicular loss per unit of its surviving free energy. Differentiate step 5 for x = ⊥: ℓ⊥(τ) = −(1/ε) dD̄⊥/dτ. With step 6:
   γ⊥(τ) = −(dD̄⊥/dτ) / [D̄⊥(τ) + D̄_ν(τ)].
   The collisional rate γ_ν(τ) = −(dD̄_ν/dτ)/[D̄⊥ + D̄_ν] follows in the same way, and γ⊥ + γ_ν = −d ln S/dτ.

9. **The perpendicular survival over ages 0–3 τ_A**, in a form with one derivative, of the smaller loss only. Write C(τ) = D̄_ν(τ)/ε. Then γ⊥ = −d ln S/dτ − γ_ν, and γ_ν = −C′/S, so
   −ln S⊥(3) = ∫₀³ γ⊥ dτ = −ln S(3) + ∫₀³ C′(τ)/S(τ) dτ, with S(0) = 1.
   The mean perpendicular rate over these ages is ⟨γ⊥⟩ = −ln S⊥(3)/3.

10. **The comparison.** The scalar's mean rate over the same ages is ⟨γ_sc⟩ = −ln S_sc(3)/3, from the scalar tails (claim C2). The direct ratio is r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ at the same N, and S⊥(a)/S_sc(a) compares the two age by age. Neither uses P1's map from m to age.

What it measures: γ⊥(a) is the perpendicular rate averaged over the free energy that survives to age a. The hypercollisions remove free energy that has streamed to large m first, and that is the free energy with large field-aligned wavenumber κ. So the survivors at age a are weighted toward small κ. If the perpendicular sink depends on κ, γ⊥ carries that weighting. This is one of the effects `QUESTION.md` says the test probes. In P1's model γ(θ) does not depend on κ, so there the weighting changes nothing.

Data routes, once the tails exist:
- Route 1, the losses: S(τ) and C(τ) from the tails' per-step loss accumulators, summed over m and averaged over a window of ±0.05 τ_A at each age, with ε the forced run's injection rate over its window; then steps 6 and 9.
- Route 2, the free energy: S(τ) = −(1/ε) dW̄/dτ (step 7) from the tails' W(m) summed over m; and, as route A′ of the scalar, S(3) = T_st Σ_i D_tot,i(3)/Σ_i W_i(0), with T_st = W̄/ε of the forced run.

Checks: `derivations/streaming-tails-check.py` checks each step on a linear system with a fixed L, computed exactly. `derivations/streaming-tails-route2.py` simulates the forced system and its tails by Monte Carlo, with a fixed flow and with a flow that switches at random, and compares the estimator of step 9 with the cohort's own perpendicular survival.
