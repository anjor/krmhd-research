# Referee: claim C2, the scalar's sink against the streaming moments' at each N (round 1 of 2)

## Request

Round 1 of 2. Judge claim C2 of the study `studies/05-drain-time/` as a journal referee would, before it can be called a result. The claim is as written in `studies/05-drain-time/claims.md`, section C2.

Questions:
1. Does the claim hold as stated, given the tails, the routes, the errors and the pass rule?
2. What does the setup force? For each part (the model, the passive scalar at s ≈ 0 and M = 2 against the streaming moments at M = 64, the forcing-off tails and the start states they are drawn from, the map from Hermite moment m to age θ on the streaming side, the averaging over ages 0–3 τ_A, the definition of r), say whether it fixes r, or its closeness to 1, whatever the turbulence does.
3. Is the regime the one the claim is about, at each N?
4. What do known results say r should be, and is the claim new against them?

Material (read what you need; the study's journal is not part of the request):
- The question and the pass rule: `studies/05-drain-time/QUESTION.md`, `studies/05-drain-time/acceptance.yaml` (term `age_sink_match`).
- The claim it rests on: C1 in `studies/05-drain-time/claims.md`.
- Tail configs: `studies/05-drain-time/configs/pilot2_tail_n64_t*.yaml`, `tail_n128_t*.yaml`, `tail_n256_t*.yaml`; controls `configs/control_s0_n128.yaml`, `control_s0_n256.yaml`.
- Raw tails (git-ignored, on this laptop): `studies/05-drain-time/data/pilot2/`, `data/tails-n128/`, `data/tails-n256/`; controls `data/controls/`.
- Analysis: `studies/05-drain-time/code/tail_sink.py` → `runs/pilot-tails-n64-20/`, `runs/tails-n128/`, `runs/tails-n256/` (and `-b1/`, `-b2/`); the streaming side `code/age_fit.py`, `code/age_fit_blocks.py` → `runs/age_fit.json`, `runs/age_fit_blocks.json`.
- The critic's records: `reviews/2026-12-06-critic-pilot20-r2.md`, `reviews/2026-12-07-critic-r-tails-r1.md`.
- The referee's earlier record on the age-resolved test's premise: `reviews/2026-12-05-referee-age-test-r1.md`.
- The lab's known results: `lab/known-results.md`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 1
Judged: Claim C2 of `studies/05-drain-time/`. Over ages 0–3 τ_A, the s ≈ 0 scalar in the β_i = 0.3 flows is removed as fast as the M = 64 streaming moments are: r = ⟨γ_scalar⟩/⟨γ_streaming⟩ = 0.956 ± 0.048 (64³), 1.060 ± 0.081 (128³), 1.050 ± 0.085 (256³). Each 95% interval contains 1, and r shows no trend with N. I judged it as a bound on departures from r = 1, measured against the streaming γ(θ) that P1's age model infers.

**The verdict holds only with three changes to the text.** Without them, the claim says more than the evidence shows.
1. State that ⟨γ_streaming⟩ is P1's age-model inference from D⊥(m)/W(m), not a measured survival. State that the quoted bounds leave out the error of the m→age map, which is about 0.5 in r per unit fractional error in the map's age scale (detail under "What the setup forces").
2. Label 64³ as a method check. It was close to predetermined by P1 §5.5, where the 64³ fit already predicted T_ps (2.03 against 2.04).
3. Replace "r shows no trend with N" with "no trend is resolved". From 64³ to 128³ the change is +0.10 ± 0.09, and a change of about 0.2 across the series is not excluded.

Premise: Open as a measurement, but known theory says what to expect. In ideal KRMHD r = 1 exactly. With frozen flux, B·∇ = B₀∂/∂z₀ in Lagrangian labels, so the streaming operator does not change with time. Streaming then only moves each slice's injected pattern along the field lines in those labels. The pattern is uncorrelated with the flow, so its perpendicular statistics at a given age, and hence its hyper-diffusive sink, are the same as the non-streaming scalar's. This is Lithwick & Goldreich (2001) §2.4, plus the group's slice decomposition in `lab/known-results.md`, which holds "for smooth Alfvénic fields and no collisions". No known result gives the size of the non-ideal departures at a finite, grid-tied k_d. The non-ideal effects are relabelling of field lines by the hyper-resistivity where the sink acts, and a κ-dependent sink weighted by the age map. QUESTION.md says this itself, so the question is open in the narrow sense that C2 answers: is the departure smaller than about 25%?

What the setup forces: Nothing numerically forces r or its closeness to 1. Part by part:
- **The model.** Its ideal limit predicts r = 1 for any turbulence. That is physics, not an artefact. It means C2 is a null result that bounds non-ideal effects; it is not a finding of equality.
- **Scalar at s ≈ 0, M = 2 against streaming moments at M = 64.** This does not fix r.
  - Same η = 300 with r = 2, same forcings and seeds (control_s0_n256.yaml against forced_beta0p3_n256.yaml), so the hyper-Schmidt number is 1.
  - m = 0 has no hypercollisional loss (critic: acc_loss_nu[0] = 0).
  - On the streaming side the hypercollisions sit in the linear Green's function, and D⊥ excludes them.
- **Forcing-off tails and start states.** These do not fix r.
  - With white-in-time forcing, the identity ⟨D(τ)⟩ = εS(τ) is exact in the stationary ensemble, and the new Alfvénic seed does not bias it. ⟨D(0+)⟩/ε = 1.00 at 128³ and 0.97 at 256³.
  - Starts 5 τ_A apart are correlated (ACF ≈ 0.25). That enlarges the error but does not bias r, and the claim discloses the dependence on block size.
- **The m→age map.** It does not fix r, but r depends on it, and the streaming data hardly constrain its scale.
  - I scaled s in P1's Green's functions by f = 0.8 and 1.25, which rescales every age by 1/f, and refitted γ(θ).

    | N | f = 0.8 | f = 1 | f = 1.25 |
    |---|---|---|---|
    | 128³ | 0.336 | 0.372 | 0.414 |
    | 256³ | 0.247 | 0.280 | 0.321 |

  - Fit quality barely changes: rms_ln is 0.022 / 0.024 / 0.026 at 128³ and 0.044 / 0.048 / 0.053 at 256³.
  - So a 25% error in the age scale moves r by about 0.13, half the stated bound, and none of the quoted errors includes it.
  - The linear map is P1's account, which is under review. `lab/known-results.md` lists the echo account as the known alternative.
- **Averaging over 0–3 τ_A.** With S(0) = 1 on both sides, r = ln S_sc(3)/ln S_st(3), so r compares survival at age 3. The window is set by where the fit has support (age90_top ≈ 3.0), not by the result.
- **The definition of r.** It does not fix closeness to 1. In survival terms the bound is δS(3)/S(3) ≈ |r − 1|·|ln S(3)|, about 0.2–0.27 at every N.

Regime:
- The Alfvénic flow is strong at every N (χ = 0.97, 0.94, 0.93), with k_d running from 10 to 55 k₁.
- The scalar has an inertial-convective range at 128³ (n ≈ 3–12) and 256³ (n ≈ 3–30), and none at 64³.
- S(3) = 0.22, 0.31 and 0.42, so ages 0–3 hold about 81%, 76% and 68% of the scalar's residence (from 1 − ⟨W₀(3)/W₀(0)⟩). The test covers a shrinking share of T_ps as N grows.
- These are the runs and the dissipation range on which P1 makes its claim, so the regime is right for C2 as stated. It is not the asymptotic regime.

Control and null:
- The null, r = 1, is also the ideal prediction, and the result matches it. That is the claim's content, not a defect.
- Power: the test excludes departures above about 0.14–0.18 (64³) and 0.24–0.33 (128³, 256³) in mean sink.
- A stronger check that supports the claim (`profile.py`): the scalar's S(θ) = ⟨D(θ)⟩/ε lies within 0.93–1.04 of the streaming fit's S(θ) at every age from 0.25 to 3 τ_A at all three N. The scalar-side errors on S are 0.02–0.06.
  - Example at 256³, ages 1, 2 and 3: S_sc = 0.845, 0.622, 0.422 against S_st = 0.867, 0.654, 0.432.
  - So the age profile agrees, not only the survival at age 3. A wrong age map would need a compensating sink difference at every age and every N to produce this.
  - Ages below about 0.5 agree trivially, because S ≈ 1 on both sides.

Other explanations: The evidence does not exclude:
- An age-map error of about 25% hidden inside the bound.
- A κ-dependent sink compensated by the map. P1 notes that D⊥/W rises at high m because the surviving free energy has larger κ.
- Dependence on the time step or on resolution at fixed N. The claim says this was not tested.
- Optimistic blocking at 128³ (lag-1 correlation +0.40), which the claim discloses.

Only forcing-off tails of the streaming runs themselves (the summed D⊥/ε by age) would separate the sink from the age map. The claim's "Falsified by" line should name that comparator and the sensitivity to the map.

Novelty: The expectation r = 1 is not new: it is the ideal-KRMHD and LG01 picture. What is new is modest: a direct, ensemble, age-resolved measurement at 64³–256³ with grid-tied hyper-dissipation. It shows that breaking frozen flux in the dissipation range changes the mean sink by less than about 25%, and the survival profile by less than about 7% in the point estimates. It also checks P1's age model jointly with the sink.

References checked:
- Lithwick & Goldreich 2001 (astro-ph/0106425): fetched ar5iv. §2.4 says "The transverse mixing of the slow waves by Alfvén waves is analogous to the mixing of a passive scalar" ("travelling eddies"). §3 says the entropy mode mixes as a passive scalar. They do not state a cascade rate independent of streaming. The Lagrangian commutation argument above is my derivation.
- Adkins & Schekochihin 2018 (JPP 84, 905840107; arXiv:1709.03203): checked the abstract via search. It is a 1D-1V electrostatic Kraichnan-type model about suppression of the Hermite flux. It does not address the age-resolved perpendicular sink, so it does not answer the question.
- `lab/known-results.md`: read the slice decomposition (unrefereed, group's own), the echo entry (Schekochihin et al. 2016; Meyrand et al. 2019), and the residence-time entry (Donzis, Sreenivasan & Yeung 2005). I did not re-fetch those papers.
- P1's age model (`paper/phase-velocity-slices/analysis/h1_age_model.py`): read the header and functions. γ(θ) depends on age only and is independent of κ, and the Green's function has no fitted parameters.

For the PI: The verdict holds only with the three changes listed at the top. Read C2 as a statistical bound conditional on P1's m→age map: a 25% map error moves r by about 0.13, about half the bound, and the streaming data hardly constrain the map's scale. The age-by-age agreement (S ratios 0.93–1.04 at all three N) is stronger evidence than the single-number test and is worth adding to the claim.

Scripts (both read saved data only):
- `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-referee-c2-age-sink-r1/profile.py`: scalar S(θ) by age against the streaming fit's S(θ).
- `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-referee-c2-age-sink-r1/agemap.py`: refits γ(θ) with the age scale changed by ±20–25%.

Sources:
- [Lithwick & Goldreich 2001, arXiv astro-ph/0106425](https://arxiv.org/abs/astro-ph/0106425)
- [ar5iv full text](https://ar5iv.labs.arxiv.org/html/astro-ph/0106425)
- [Adkins & Schekochihin 2018, arXiv:1709.03203](https://arxiv.org/abs/1709.03203v2)
