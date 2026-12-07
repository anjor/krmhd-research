# Referee: claim C1, the passive scalar's residence time at each N (round 2 of 2)

## Request

Round 2 of 2. Judge claim C1 of the study `studies/05-drain-time/` as a journal referee would, before it can be called a result. The claim is now as written in `studies/05-drain-time/claims.md`, section C1.

What changed since round 1 (`studies/05-drain-time/reviews/2026-12-07-referee-c1-tps-r1.md`): C1 states the three values as a measurement of the controls against which the drain time T is compared, not the rise with N as a finding. It states what the setup forces, the share of the 128³→256³ rise that range filling accounts for and the share it does not, the windows, two error estimates and the regime. `studies/05-drain-time/derivations/t-ps.md` and the default of `t-ps-check.py` now give the 50 τ_A window the values use.

Questions:
1. Does the claim hold as stated, given the runs, the windows and the errors?
2. What does the setup force, and does the claim say so correctly?
3. Is the regime what the claim says it is?
4. Is anything in the claim contradicted by known results, or stated as new when it is not?

Material: as in round 1 (`studies/05-drain-time/reviews/2026-12-07-referee-c1-tps-r1.md`, Request), and its folder `studies/05-drain-time/reviews/2026-12-07-referee-c1-tps-r1/`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 2
Judged: Whether the restated C1 holds and can be recorded. C1 now claims the three T_ps values as measurements: 2.04 ± 0.06 τ_A at 64³ (t = 3–103), 2.64 ± 0.11 τ_A at 128³ and 3.17 ± 0.15 τ_A at 256³ (t = 40–90). They are the controls for the drain time T. The rise with N is no longer claimed as a finding, and the claim states what the setup forces, the windows, two error estimates and the regime. The values and what the claim says the setup forces hold. Two numbers in the caveats need a small correction (see "For the PI"). Neither changes the values.

Premise: The premise is answered by known results, and the claim now says so. A passive scalar forced at large scales holds more variance at fixed injection as the dissipation scale shrinks. In a rough flow it levels off at the dissipation-anomaly limit. The O–C (Obukhov–Corrsin) phenomenology is the right source here: the k^(-5/3) range-filling integral converges as k_d → ∞. For data at Sc = 1, see Donzis, Sreenivasan & Yeung (2005) and `lab/known-results.md`. In MHD the passive fields take on the Alfvénic k⊥^(-5/3) spectrum (Lithwick & Goldreich 2001). The claim no longer presents the rise as new. It treats the values as inputs for comparison with T, which is a correct use.

What the setup forces: The claim states this correctly.
- The hyper-diffusion η(k⊥/k_max)^4 is normalised to the grid (η = 300 and hyper_r = 2, checked in `configs/control_s0_n256.yaml`). That fixes the sign of the rise with N until the anomaly limit is reached.
- The turbulence sets only the size of the rise. The part at n ≥ 9 is consistent with range filling.
- Nothing else in the setup fixes the values:
  - The 128³ and 256³ controls start g from zero, and the window opens 40 τ_A, about 13 T_ps, later.
  - Route 1 closes the g₀ budget to 2–3e-6 of ε_g at every N.
  - The storage term is 1.4–1.9%.
  - g₁ and g₂ hold less than 2e-6 of the free energy.
- Two nuances:
  - The 0.076 vs 0.072 agreement for range filling is a rough estimate. The spectral constant, the k⊥^(-5/3) exponent (a −3/2 Alfvénic spectrum would change it) and n_d each carry tens of per cent. "Matches" is fair, but the 5% agreement is not a precision.
  - At 64³ the window starts at t = 3, only about 1.5 T_ps after g starts from zero. The first 10 τ_A block gives T_ps = 1.80. That biases 2.04 low by about 0.02–0.03, well inside the error.

Regime: The claim states the regime correctly.
- The flow is strong at every N: χ_out = 0.97, 0.94, 0.93.
- The scalar has no inertial-convective range at 64³. It has one at about n = 3–12 at 128³ and n = 3–30 at 256³, so k_d/k_f ≈ 3, 8, 20.
- All three runs are pre-asymptotic for the scalar anomaly. The claim no longer says "developed turbulence at each N".

Control and null:
- I reproduced the values with `t-ps-check.py`: 2.0434 (width 100), 2.6364 and 3.1739 (width 50). All checks pass.
- Errors on the claim's windows (my script `errors.py`):

| | 64³ | 128³ | 256³ |
|---|---|---|---|
| Block jackknife, 8–10 blocks | 0.04 | 0.065–0.08 | 0.10–0.11 |
| Delta-method ACF on y = W₀ − T_ps·D⊥,₀ (the right one for a ratio of means) | 0.05 | 0.08 | 0.11 |
| ACF on W₀ alone | 0.16 (τ_c = 5.4 τ_A) | 0.15 | 0.22 |

- The claimed ±0.11 and ±0.15 are therefore conservative. The W₀-only estimate overstates the error. W₀'s slow swings follow the realised work of the white-noise forcing on a few modes, and the ratio divides that out. At 64³, ε_g is about 0.28 in the first half of the window and 0.33 in the second, while W₀ goes from 0.53 to 0.69.
- The 75 τ_A windows give 2.60 and 3.12, about 0.5σ from the claimed values, so the window choice does not move the values.

Other explanations: Each N is one realisation, and the errors come from within one window. At 64³ the two 50 τ_A halves give about 1.94 and 2.13. This slow shift is larger than the claimed ±0.06, though within the W₀-only ACF estimate on that window (0.16). A shift of the same relative size, about 5%, at 128³ or 256³ would sit inside the claimed ±0.11 and ±0.15. The unexplained n ≤ 8 share of the 128³→256³ rise is about 11% of T_ps. That is the same size as the shift seen inside the single 64³ run, which supports the claim's reading that it may be slow fluctuation at the forcing scale. The "Falsified by" line, a rerun with other seeds or a longer window, is the right test.

Novelty: There is no new physics, and the claim no longer asserts any. The 128³ and 256³ values are new as controls for comparison with T.

References checked:
- `lab/known-results.md` (passive-scalar residence-time section): read.
- Donzis, Sreenivasan & Yeung 2005 (JFM 532, 199): a web search confirms the subject (the scalar dissipation anomaly), the Sc = 1 runs at R_λ ≈ 8–390 and the Obukhov–Corrsin framing. The full text was not retrievable, so eq. (3.1) and the scalar values A ≈ 0.4, B ≈ 31 remain unchecked, as in round 1. The claim does not depend on them.
- Lithwick & Goldreich 2001: abstract level, from round 1.
- Configs (`control_s0_n128.yaml`, `control_s0_n256.yaml`, `forced_s0dt.yaml`), `t-ps-check.py` and `t-ps.md`: read and run. The run IDs map to the data folders through `runs.md`.

For the PI:
- Two numbers in C1 need fixing:
  - The 64³ W₀-only ACF error "0.10" belongs to the final-50 window (2.13). On the 100 τ_A window that gives 2.04 it is 0.16, and the two halves of that run differ by about 0.19, so ±0.06 at 64³ is the low end.
  - `t-ps.md` says 75 τ_A "was the plan before the controls were set to 90 τ_A". The header of `control_s0_n128.yaml` already sets 90 τ_A with the final 75 for T_ps, so 50 was a later choice. The 75 τ_A values (2.60, 3.12) agree within 0.5σ, and the reason should be corrected, not the values.
- With those fixes, C1 can be recorded as a measurement. When comparing with T, read it with the delta-method or jackknife errors (0.08, 0.11) and with the W₀-only errors as an upper bracket.

Files: /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-referee-c1-tps-r2/errors.py (T_ps on 50, 75 and 100 τ_A windows; jackknife with 4, 8 and 10 blocks; delta-method and W₀-only ACF errors; 10 τ_A block values).

Sources:
- [Donzis, Sreenivasan & Yeung 2005, JFM 532](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/scalar-dissipation-rate-and-dissipative-anomaly-in-isotropic-turbulence/2FC9517049F48CD93833B48A2D176E77)
- [Lithwick & Goldreich 2001, arXiv astro-ph/0106425](https://arxiv.org/abs/astro-ph/0106425)
