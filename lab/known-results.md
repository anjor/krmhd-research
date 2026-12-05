# Known results

## The compressive branches Λ±

The compressive sector of KRMHD splits into two kinetic branches G±, each with its own Landau-coupling parameter

Λ± = −τ/Z + 1/β_i ± [(1 + τ/Z)² + β_i⁻²]^(1/2), with τ = T_i/T_e.

Λ⁺ > 1 and Λ⁻ < 0 for all β_i, τ/Z > 0. At β_i = τ = Z = 1, Λ± = ±√5. GANDALF evolves one branch per run with a single Λ, and Λ = Λ⁺ gives the G⁺ branch. Schekochihin et al. (2009, ApJS 182, 310), eq. (204) and the text below eq. (200); Chandran, Mallet & Meyrand (2026, arXiv:2607.27981), eq. (B7). CMM's eq. (B16) drops the square on (1 + τ/Z). S09's form is the right one, and CMM's decompositions (B15) and (B17) hold only with it (`paper/compressive-slices/`, appendix on the branches).

## G± mix density and δB∥

Each branch G± is a mixture of the density-like and the δB∥-like parts of the compressive distribution. Never describe either as δB∥-specific, and never read g₀ as the density alone. Chandran, Mallet & Meyrand (2026), eq. (B5); Schekochihin et al. (2009), §6.2.

## The KRMHD Hermite hierarchy

In each branch the Landau coupling enters only the equation for g₁, where it changes the coefficient of g₀ from 1/√2 to (1 − 1/Λ)/√2. All other moments couple only to their neighbours through streaming. At Λ = 1, g₀ does not drive g₁. Kanekar, Schekochihin, Dorland & Loureiro (2015, JPP 81, 305810104), eqs (4.3) to (4.5), with their α = −1/Λ.

## Forced linear phase mixing

With linear dynamics, or turbulence too weak to matter in the Hermite sector, the steady free-energy spectrum falls as W(m) ∝ m^(−1/2). The collisional dissipation rate ε_ν tends to a limit independent of ν as ν → 0, equal to the injected power. Zocco & Schekochihin (2011, Phys. Plasmas 18, 102309); Kanekar et al. (2015). Study 02 reproduced this in a weakly turbulent base state and was closed for that reason (`studies/02-collisionality-scan/docs/status_summary.md`).

## Echoes in strong turbulence

The plasma echo returns free energy from high to low m. In strong turbulence this cancels much of the net phase-mixing flux, and W(m) is steeper than the linear m^(−1/2). Schekochihin et al. (2016, JPP 82, 905820212); Meyrand, Kanekar, Dorland & Schekochihin (2019, PNAS 116, 1185); Kawazura et al. (2020, PRX 10, 041050) for compressive driving. P1 (`paper/phase-velocity-slices/`) proposes another account of the steep spectrum. That account is a claim under review, not a known result.

## CMM's invariants of the compressive branches

Each branch G± conserves three quadratic quantities. The free energy is W± (CMM eq. B31). The phase-space helicity is H±_ph-sp = P∫ G²/(2 v∥ F_M), with weight 1/v∥ and dense in m in Hermite form (B18). A further invariant is Γ± = ∫ v∥ G²/(2 F_M) − M₀M₁/Λ± (B25), which in Hermite form is Σ_m √(m+1) G̃_m G̃_{m+1} − G̃₀G̃₁/Λ (B32), coupling only neighbours in m. Γ± is not H_ph-sp. CMM expect Γ± to cascade forward with W, because it is not sign-definite and gives no constraint of Fjørtoft's kind (closing paragraph of their appendix B). In a balanced, mirror-symmetric ensemble ⟨Γ⟩ = 0. Study 04's Γ is 2Γ±_CMM at unit volume and v_th = 1. Chandran, Mallet & Meyrand (2026, arXiv:2607.27981), appendix B.

## The slice decomposition (the group's own result, not yet refereed)

Without collisions, each compressive branch is exactly a continuum of passive scalars, the slices, labelled by the parallel phase velocity u. Each slice is carried by the E×B flow and streams along the perturbed field at s·u·v_A, with s = √β_i. Slices do not interact, so every slice conserves its energy. W, Γ and H_ph-sp weight the slice energies by 1, u and 1/u. A Hermite hierarchy truncated at M with g_{M+1} = 0 is exactly M + 1 slices, at the Gauss quadrature nodes of the Case–Van Kampen spectral density. The decomposition was checked against GANDALF's right-hand side to 1e-15. It holds for smooth Alfvénic fields and no collisions. Source: the companion draft in `paper/compressive-slices/`, sent for review in November 2026. Heninger & Morrison (2018, Phys. Plasmas 25, 082118), eq. (85), has the slice structure for electrostatic drift kinetics.

## The residence time of a forced passive scalar

A passive scalar forced at large scales in a flow that is smooth down to the scalar's dissipation scale (the Batchelor regime, velocity spectrum steeper than k⁻³) holds a variance ⟨θ²⟩/2 = ε ln(ℓ/r_d)/|λ|, with ε the injection rate and λ the Lyapunov exponent. Its residence time grows by ln 2/|λ| for each doubling of the dissipation wavenumber. In a rough flow (spectrum shallower than k⁻³) the cascade time is finite and the residence time converges as the diffusivity goes to zero, the scalar dissipation anomaly. In the Kraichnan model the limit grows as 1/(2 − ξ) and diverges as the spectrum approaches k⁻³. No theory gives the rate of approach. For Sc = 1 in isotropic Navier–Stokes DNS with ordinary diffusion and a mean-gradient forcing, R_λ ≈ 8–390, the data follow χL/(⟨φ²⟩u′) = A(1 + √(1 + (B/R_λ)²)) with A ≈ 0.4 and B ≈ 31, so the residence time grows ∝ R_λ at low R_λ and levels off past R_λ ~ B. The energy dissipation's B ≈ 92 is larger. Donzis, Sreenivasan & Yeung (2005), eq. (3.1), fig. 2. Falkovich, Gawędzki & Vergassola (2001, Rev. Mod. Phys. 73, 913), eqs. (139) and (151), pp. 97 and 104; Balkovsky & Fouxon (1999, PRE 60, 4164), eq. (4.8); Donzis, Sreenivasan & Yeung (2005, JFM 532, 199).
