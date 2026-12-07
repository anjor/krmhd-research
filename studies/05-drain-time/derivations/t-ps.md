# T_ps: the residence time of the passive-scalar control

The control runs (s ≈ 10⁻⁴, M = 2) are described in `configs/control_s0_n128.yaml` and `control_s0_n256.yaml`. P1's 64³ control is `P1_forced-s0dt_20261126_195653`. Units v_A = L = 1, τ_A = 1.

1. **Window.** The final W τ_A of the run: W = 50 for this study's controls (t = 40–90), the steady-state gate's window, as first used on 6 December; the controls' config headers name the final 75 τ_A, which give 2.60 and 3.12, within 0.5σ, and W = 100 for P1's 64³ control, which this check reproduces. Averages are time-weighted over the samples in the window.
2. **The scalar's free energy.** W₀ is the time average of p₀⟨g₀²⟩. With s ≈ 0, g₁ and g₂ hold less than 10⁻⁵ of the free energy, so W₀ is all of it.
3. **The sink.** D⊥,₀ is the free energy of g₀ removed by the hyper-diffusion per unit time over the window, from the exact per-step loss that the run accumulates.
4. **The residence time.** T_ps = W₀/D⊥,₀, as in P1 (`paper/phase-velocity-slices/analysis/h1_s0.py`).
5. **The budget.** In a steady state with one sink, D⊥,₀ = ε_g − dW₀/dt, so T_ps ≈ W₀/ε_g, with ε_g the injection rate into g₀ averaged over the window. The difference is the change of W₀ across the window divided by its length, a fraction of ε_g that is small for a long window.
6. **Errors.** T_ps on each of four equal blocks of the window; the standard error is their standard deviation over √4.
7. **Against T.** The ratio T_ps/T, with T from `t-series-check.py` for the paired β_i = 0.3, M = 64 run at the same N.

Route 1 (`t-ps-check.py`) follows steps 1–4 and 6 with P1's helpers and checks step 5. Route 2 (`t-ps-route2.py`) computes W₀ from the sampled k⊥-shell spectrum with trapezoidal time weights, and divides by ε_g from the accumulated injection (step 5), with no P1 code.
