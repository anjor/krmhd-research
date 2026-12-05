# Gotchas

## Λ = 1 from a default or a checkpoint

GANDALF's default Λ is 1.0 (in v0.8.1: `krmhd.config`, `krmhd.physics`, `krmhd.hermite`), and Alfvénic checkpoints store Λ = 1. At Λ = 1 the factor (1 − 1/Λ) in the g₁ equation is zero, so g₀ never drives g₁. The run ends without an error, and W(m > 0) stays at zero. Study 02 lost a 100 τ_A A100 run this way. Set Λ in the config, and never take it from a checkpoint.
Check: `lab/checks/lambda_branch.py` fails a config that leaves Λ unset, sets it to 1, or sets it off both branches of its β_i.

## A diagnostic blind to the Hermite sector

GANDALF's `energy()` and the `E_total` of its `EnergyHistory` hold only the Alfvénic energy. They leave out the free energy of the Hermite moments, as the docstring of `krmhd.physics.energy` says. The gates in `shared/validation.py` use `E_total`, so they pass runs whose Hermite sector is not conserved, not balanced or not steady.
Check: `lab/checks/gates.py` judges the Alfvénic energy and the free energy W separately.

## A forcing that fixes the answer

White-noise forcing of g₀ fixes the injected power, so in a steady state ε_ν equals it at any ν. A ν-independent ε_ν then says nothing about a dissipative anomaly. Study 02 found this only after its production runs. Before reading a plateau or a scaling, work out what the forcing and the normalisation force.
Check: none in code. The literature step asks what the setup forces before significant compute.

## Weak turbulence passes every numerics gate

Study 02's base state was weakly turbulent, so its Hermite sector was almost linear, and its W(m) was the linear phase-mixing spectrum (`lab/known-results.md`). Conservation, balance and steady state all passed. It shows only as χ ≪ 1 in the forcing band.
Check: `lab/checks/gates.py` prints the window means of χ_u and χ_out without gating them.

## A numerical instability that looks like pile-up at m = M

In Study 02, GANDALF's Lawson-RK4 Hermite integrator blew up at high M·k_z, and the first reading was a physical pile-up of free energy at m = M. The signs of the numerical instability were these: no pile-up at m = M before the blow-up, all m growing at once, and a growth rate that did not depend on ν. GANDALF v0.5.0 added the IMEX-RK222 integrator for it (anjor/gandalf#137). Pin the scheme on `gandalf_step`, `save_checkpoint` and `load_checkpoint` (`expected_scheme`). A checkpoint from before the scheme tag loads silently. GANDALF's CFL also once left out the fastest slice speed, about √(2M) (anjor/gandalf#157). P1's driver sets the step from the exact slice radius (`dt_rule: exact`).
Check: the energy-conservation gate of `lab/checks/gates.py` fails after a blow-up. Nothing catches it before the run.

## The Alfvénic CFL at safety 0.8 is too loose at low β_i

P1's β_i = 0.1 run went unstable at t ≈ 11 τ_A, and the s = 0 control had a 3.9% time-stepping error in the Alfvénic energy. Both passed with a tighter Alfvénic step (`paper/phase-velocity-slices/configs/forced_beta0p1dt.yaml`, `forced_s0dt.yaml`). It shows as a failed energy-conservation gate.
Check: the energy-conservation gate of `lab/checks/gates.py`.

## Balanced forcing makes Γ-type effects vanish by symmetry

In a balanced, mirror-symmetric ensemble ⟨Γ⟩ = 0, and Γ_m(k) is odd in k_z. Study 04's planned comparison of forcing phases φ = 0 and π on a balanced base state was null by symmetry for W(m), the fluxes, ε_ν and ε_η, and only Γ changed sign. A measurement of Γ needs the symmetry broken, by imbalance or by forcing with a sgn(k_z) phase. It shows as two runs that agree in everything but the sign of Γ.
Check: none in code. Ask what the setup forces.

## One forcing realisation across a scan

Runs that share a forcing seed share their Alfvénic fields: Study 02's ν runs had bit-identical z±. Their spread is then not a statistical error, and a scan with one seed has no run-to-run error bar. Use separate seeds, or block averages within each run, for an error bar.
Check: none in code. Compare the `seed` entries of the configs in a scan.

## Box units: k = 2πn

The runs use a box of side L = 1, so k = 2πn and k₁ = 2π. GANDALF's `initialize_random_spectrum(k_min=1, k_max=4)` on that grid finds no modes and returns z± = 0. Study 04's check that "both Poisson brackets are active" ran this way with no Alfvénic field, so it tested nothing. It shows as zero initial energy.
Check: none in code. Print the initial E_A and W before a check that needs them.

## z⁺ propagates toward −z in GANDALF

Linearly ∂_t z± = ±∂_z z±, so z⁺ travels toward −z (`paper/phase-velocity-slices/scripts/p1lib.py`, header). The signs of imbalance and cross-helicity, and which Elsasser field advects which slice, follow from this. The slice with s·u = +1 is advected by z⁺ alone. It shows as an imbalance or a Γ with the wrong sign.
Check: none in code.

## The exact slice-radius time step faults at 512³

P1's `time.dt_rule: exact` computes the slice-advection limit by Lanczos (scipy eigsh in `p1lib.advection_operator_norm`) on the host, over vectors of N³ entries. At 512³ the process segfaults with no Python traceback at the first recompute of the limit (runs `05_smoke-n512-*` and `05_diag-n512-*`). 256³ runs. The suspected cause is 32-bit indexing in ARPACK, since eigsh's default basis of 20 Lanczos vectors holds 2.7 × 10⁹ elements at 512³. That is not verified. The fix is `dt_rule: bound`, which needs no ARPACK and tightens the slice limit by about 1.75× at 256³, adding 30–75% to the cost of a streaming run.
Check: `lab/checks/dt_rule.py` fails on a config that sets `dt_rule: exact` at N ≥ 512.
