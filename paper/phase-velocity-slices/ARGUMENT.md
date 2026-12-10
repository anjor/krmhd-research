# P1 argument

"Phase mixing against a passive-scalar cascade: the Hermite spectrum of kinetic reduced magnetohydrodynamic turbulence". Anjor signed it off on 2026-11-26 ("argument ok"). It is written for the reframe he agreed that day.

**Amended 2026-11-26 after the second referee read ([A1]–[A4], in the order below). Signed off by Anjor on 2026-12-08 ("Yes. That's fine").** Each amendment narrows a claim and is marked [A]:
- the prefactor of m_* is now given as a 64³ value whose size depends on the time unit;
- the age dependence of the sink is now a property of the 64³ dissipation range;
- the growing high-κ tail is stated;
- the χ trend is stated together with its caveat.

**Amended 2026-12-07 after the third referee read. Signed off by Anjor on 2026-12-08 ("Yes. That's fine").** [A7] narrows three results:
- Result 1: at β_i = 0.3 the flux lies 0–2% below the model at 64³ to 128³ and 2–4% below it at 256³, with no deficit that grows with m at any resolution. "No return flux" stands; the paper now reports the offset run by run.
- Result 2: the tail beyond 4k₁ is small at the resolutions tested but grows with the resolution, so the frozen-wavenumber test holds for the bulk of the spectrum, not for the tail.
- Result 6: the error ±0.04 is the scatter of the block fits only. The three points scatter about the power law by about twice that (χ² = 4.5 for one degree of freedom), and fitting the β_i = 0.3 run over 2 ≤ m ≤ 32 instead of its own window raises the exponent by 0.15. The comparison with the uniform-sink model's 1.31 is therefore not decisive; the age-dependent sink accounts for most of the difference.
- Result 6, abstract: "β_i^{1.1} to β_i^{1.24}, depending on the fit range" in place of β_i^{1.09} (1.24 from analysis/h1_beta_exponent_range.py).
- Result 10 (after referee round 2): the paper quotes the errors with neighbouring tails grouped, because they are correlated: 0.96 ± 0.05 (64³, blocks of four), 1.06 ± 0.10 (128³) and 1.05 ± 0.09 (256³), 95% bounds 18%, 33% and 29%. Ages up to 3 τ_A hold 81%, 76% and 68% of the scalar's residence.

**Amended 2026-12-05.** [A5] adds the s = 0 control to result 7: its residence time and the age-dependent sink's prediction of it. Signed off at the check-in of 5 December 2026 ("1. a", study 05-drain-time).

**Proposed 2026-12-08. Signed off by Anjor at the check-in of 10 December 2026 ("Yes all good"; Study 05's decision 4(a)).** At the same check-in he accepted Study 05's update of 8 December (2), so the 64³ numbers are those of the 20 tails in two windows: r_dir = 0.98 ± 0.04, 95% bound 12% with neighbouring tails grouped (0.095 ungrouped), more than twice that with the scalar's error scaled by its split (decision 2(c): stated so until the 40-tail test); and the direct ⟨γ⊥⟩ at 64³ is 0.497 ± 0.008 (20 tails), not 0.508. [A8] brings Study 05's claim C3 into results 7 and 10. C3 was accepted at that study's check-ins of 7 December (4) and 8 December 2026, and the PI took the change at its check-in of 8 December, decision 3(a). C3 measures the streaming side of result 10 from forcing-off tails of the β_i = 0.3 streaming runs themselves, with no map from m to age.
- Result 10 gains: at 64³ and 128³ the streaming moments' sink over ages 0–3 τ_A is also measured directly, from forcing-off tails of the β_i = 0.3, M = 64 runs. The ratio of the scalar's rate to theirs is then 0.96 ± 0.04 at 64³ and 1.03 ± 0.07 at 128³. With neighbouring tails grouped, the 95% bounds on its difference from 1 are 14% and 27%, and each interval contains 1. Its last clause becomes "at 256³ it rests on the model's map from m to age". (Study 05's update of 8 December (2), which waits for its next check-in, gives 0.98 ± 0.04 at 64³ from 20 tails in two windows of the forced run, a grouped bound of 12%. It also finds that the scalar's 20 tails at 64³ split between the two halves of the scalar's forced run, at 2.8σ, so every 64³ bound here and in result 10 holds only with those tails pooled. With the scalar's error scaled by that split, the 64³ bound is about 22%, or 29% with neighbouring tails grouped. If the PI accepts the update, these numbers replace the 64³ ones above.)
- Result 10 also gains what the direct test can and cannot see. Streaming along tangled field lines is expected to give a difference of about β_i/2, 10–15%, with no fixed sign. Only the 64³ bound is that small, and only with the scalar's tails pooled; with the scalar's error scaled by its split it is about twice that. So neither case can yet tell the null from a difference of that size. Of the four causes of a difference that §7.5 lists, the direct measurement removes the weighting by the map from m to age. It does not separate the streaming, the hyperresistive breaking of frozen flux or the hypercollisions' selection of the survivors.
- Result 10 also gains the hypercollisions at β_i = 0.3. They take 27% of the free energy's loss at 64³ with M = 64, and 38% at 128³. At 64³, raising M to 192 cuts their share to 10% and changes the streaming sink by −0.007 ± 0.023, which is not resolved: at most 0.06, or 12%, at 95%. That holds with the 15 M = 192 tails pooled over two windows of the forced run, whose tails differ at 2.7σ for a cause not determined. (Study 05's update of 8 December (2), waiting for its check-in, gives +0.003 ± 0.022 against the 20 M = 64 tails, at most 0.05, or 10%, on the pooled tails.) At 128³ the hypercollisions' effect is not bounded.
- Result 7 gains: the mean streaming sink over ages 0–3 τ_A that the age model infers, 0.511 ± 0.018 at 64³ and 0.372 at 128³, agrees with the direct measurement, 0.508 ± 0.011 and 0.385 ± 0.009, with nothing fitted to the tails. So the map from m to age that result 7 rests on passes a direct test at both resolutions. The age dependence itself stays a property of the 64³ dissipation range.
- What is new gains: in electrostatic drift-kinetic turbulence with straight field lines, Schekochihin et al. (2016, a scaling theory) and Parker et al. (2016, simulations of an unsheared slab) find that a stochastic plasma echo cancels the phase-mixing flux on average wherever the nonlinear advection outpaces the streaming. Schekochihin et al. argue that phase mixing is then negligible in that region (their eqs. 4.19–4.20) and that each Hermite moment cascades at the fluid rate (eq. 4.22). With straight field lines that amounts to the two rates being equal there, and the field-line term that could make them differ in KRMHD is absent. Meyrand et al. (2019) find the same suppression in simulations of KRMHD's compressive sector, where the field lines wander widely, with spectra that follow the Alfvénic spectrum "as a well-behaved 'fluid' passive scalar would do", except at the forcing scales. None of them measures how fast free energy of a given age is removed to small perpendicular scales, against a passive scalar. Results 9 and 10 measure that ratio for KRMHD's compressive sector, as a bound, at 64³ and 128³, where most of the tails' loss lies between the forcing and the dissipation scales. (The three papers were read in full on 8 December 2026; quotes and locations are in Study 05's journal, 8 December, and C3's prior-work bullet, which the referee checked against them.)
- Not in this paper gains: any statement that the hypercollisions leave result 10 unchanged at 128³.

**[A9], 10 December 2026, after the paper-referee's round 2 of the R8–R10 revision (`.loop/results/referee4-20261210-r2.md`). Signed off by Anjor the same day ("Narrow it").** Result 1 and the claim: "no return flux" becomes "no return flux that grows with m, and room for at most a few per cent of a uniform one". At 256³ and β_i = 0.3, 𝓡/𝓡_mod sits about 3% below 1 at every m (0.974 ± 0.009 at m = 8, 0.971 ± 0.007 at m = 32), which a uniform return flux of about 3% would give. This replaces [A7]'s "'No return flux' stands".

**[A8] as written into the paper, 10 December 2026, after the paper-referee's round 1 on it (`.loop/results/referee5-20261210.md`). Judgment calls, provisional until Anjor accepts them:** (1) The β_i/2 estimate of the difference that streaming could make is left out. At 64³, §5.5 finds D⊥/W against age the same at β_i = 1, 0.3 and 0.1 to within 3.2% rms, and an effect of order β_i/2 would separate those curves by tens of per cent. The paper points to §5.5 instead. (2) The 128³ direct ratio is quoted with neighbouring tails grouped, 1.03 ± 0.09 (bound 27%), not 1.03 ± 0.07. (3) The causes the direct test does not separate, the hypercollisions' shares and the M = 192 check are in appendix B.7, with one sentence in §5.6.

## Claim

While the magnetic field lines stay frozen into the E×B flow, the KRMHD nonlinearity moves no free energy between Hermite moments or between field-aligned wavenumbers. In turbulence the Hermite spectrum is therefore linear phase mixing at the injected field-aligned wavenumber, cut off by a perpendicular cascade that removes free energy from every moment alike. In forced turbulence from 64³ to 256³ grid points, the Hermite flux is the phase-mixing flux of W(m) at the measured field-aligned wavenumber, with no return flux that grows with m and at most a few per cent of a uniform one [A9]. Over the same range, the field-aligned spectrum of the free energy stays at the injected wavenumbers.

## The argument

The streaming speed is s = v_th/v_A = β_i^{1/2}. Free energy injected at field-aligned wavenumber κ phase mixes to moment m in a time t_m ~ √(2m)/(sκ). The perpendicular cascade removes it in a time T that the Alfvénic turbulence sets.

While the lines are frozen, the cascade only moves free energy across the field. It cannot change κ, so it cannot carry free energy back to low m. The flux in m is then Π(m) ≈ sκ√(2m) W(m), and the flux decreases with m as the sink removes free energy, dΠ/dm = −W/T. This gives

  W(m) ∝ m^{-1/2} exp[−√(2m)/(sκT)],  with a break where t_m ~ T, m_* = (sκT)²/2.

Write T = c_T τ_nl, with τ_nl ~ 1/(χ κ v_A) for κ of the order of the outer-scale k∥. Then m_* ≈ (c_T²/2) β_i/χ². [A] The size of c_T depends on the time unit. At 64³, T is close to the energy-containing time of the Alfvénic turbulence: it is 0.7 to 1.1 times E_A/ε_A. In units of the outer eddy time 1/(k⊥u⊥) that is 11 to 16, so at χ ≈ 1 the break lies at 60 to 130 times β_i. T grows with the resolution (c_T = 25 at 256³ and β_i = 0.3), so these are values for the 64³ runs, not properties of the plasma.

## What the runs show

These hold at every resolution tested, 64³ to 256³:
1. The field-aligned Hermite flux equals the phase-mixing flux of W(m) at the measured field-aligned wavenumber. The comparison uses the exact linear coefficient. No deficit grows with m. [A9] A uniform deficit, which a return flux would give, is at most a few per cent; it grows with the resolution, to about 3% at 256³ and β_i = 0.3.
2. The field-aligned spectrum of the free energy stays at the injected wavenumbers, apart from a tail. [A] The tail grows with the resolution but holds less than 0.5% of the free energy. Its share of the phase-mixing flux, a κ-weighted share, is given as well.
3. With the T measured at each resolution, the model describes W(m).

These are measured at 64³ only, and the paper says so:
4. D⊥(m)/W(m) is independent of m, to within 20% at β_i = 1. T is its median, so this checks the model's assumption. It is not an independent prediction.
5. The value of c_T, and with it m_*.
6. m_* ∝ β_i^{1.09} for 0.05 ≤ β_i ≤ 0.3, at χ ≈ 1. [A7] β_i^{1.1} to β_i^{1.24}, depending on the fit range.
7. The sink grows with the age of the free energy, as the same function of age at every β_i. [A] It switches on in the time the cascade takes to reach the dissipation range of these runs, so this is a property of the 64³ dissipation range. [A5] At 64³ a passive scalar in the same flow (s = 0) has a residence time of 2.04 ± 0.06 τ_A (block range 1.92–2.15). The age-dependent sink, fitted to the β_i = 0.1 run before the s = 0 run was made, predicts 2.09.
8. At β_i = 0.05, m_* grows faster than χ⁻² as χ falls. [A] The η of these runs changes with χ, so the runs do not separate χ from the dissipation. This stays out of the abstract.

**[A6], signed off by Anjor on 2026-12-07 ("Yes, I do.").** Study 05 (claims C1 and C2, accepted at its check-in of 7 December 2026) carries the passive-scalar test of result 7 to 128³ and 256³ at β_i = 0.3:
9. A passive scalar (s = 0) in the same flows has a residence time T_ps of 2.04 ± 0.06, 2.64 ± 0.11 and 3.17 ± 0.15 τ_A at 64³, 128³ and 256³. Like T, it grows with the resolution, as hyperdissipation normalised to the grid forces.
10. With the scalar's forcing switched off, its free energy is removed over ages 0–3 τ_A at the rate that the age model, fitted to the β_i = 0.3 streaming runs at the same resolution, infers for the streaming moments. The ratio of the two rates is 0.96 ± 0.05, 1.06 ± 0.10 and 1.05 ± 0.09 at 64³, 128³ and 256³ (the [A7] errors; corrected at Study 05's check-in of 8 December 2026), and each 95% interval contains 1. This bounds the difference between the two sinks at each resolution. It does not show that they are equal, and it rests on the model's map from m to age.

One thing is open. T has not converged. It grows by about the same amount with each doubling of the resolution up to 256³, so whether the break becomes independent of the dissipation is not settled.

## Key figure

The key figure is fig:flux (h1_flux). It compares the field-aligned flux with the phase-mixing flux of W(m) at the measured κ, using the exact coefficient, and it shows result 1. fig:kpar (h1_kpar_spectra) shows result 2.

## What is new

- **S09 §6.3** compared Landau damping at a frozen parallel wavenumber with the perpendicular cascade. We make that comparison exact. With ideal induction the nonlinearity moves no free energy in m or in field-aligned wavenumber, for every volume-integrated single-point statistic.
- **Zocco & Schekochihin (2011), Schekochihin et al. (2016) and Kawazura et al. (2019)** have the functional form and the break scale m ~ β_i. We test the form in turbulence, with diagnostics computed along the field, and we measure T. [A] At 64³ it is close to the energy-containing time of the turbulence, many outer eddy times. That puts the break well above m ~ β_i. T has not converged with the resolution.
- **Meyrand et al. (2019)** attributed a steep spectrum and a small net flux to stochastic echoes. They argued that the compressive fluctuations inherit the parallel cascade. Along the field lines we find [A9] no return flux that grows with m, at most a few per cent of a uniform one, and no parallel cascade of the free energy at 64³ to 256³.
- **Chandran, Mallet & Meyrand (2026)** give the form of KRMHD that we use. Their subject is the gyrokinetic helicity and its conversion near the ion gyroscale, and they do not treat the Hermite spectrum. The argument here does not use their invariants. The companion paper discusses them.

## Not in this paper

- The slice decomposition, which is in the companion paper.
- Any statement that T or m_* is independent of the dissipation.
- [A6] A direct comparison of T with T_ps: T samples free energy of fixed ages and T_ps averages over all ages. Nor any statement that the streaming moments and a passive scalar share one sink.
- A χ⁻⁴ law. It rests on two points at one resolution, with η changed between the runs.
- The fall of the collisional share with M as evidence about a physical collisional cutoff. M = 32 and 64 is a property of the runs.
