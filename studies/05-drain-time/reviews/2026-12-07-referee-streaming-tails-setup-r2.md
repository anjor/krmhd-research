# Referee: the streaming-tail setup, round 2

## Request

Round 2 of 2. Before any run, judge the premise and the setup of a measurement in the study `studies/05-drain-time/`: forcing-off tails of P1's β_i = 0.3 streaming runs, meant to measure the perpendicular sink of the streaming free energy by age (time since injection), and to compare it with the s ≈ 0 passive scalar's at the same N, with no map from Hermite moment m to age. The quantity is r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ over ages 0–3 τ_A.

Round 1 is `reviews/2026-12-07-referee-streaming-tails-setup-r1.md`. What has changed since:
- `QUESTION.md`'s "Why it matters" was rewritten at the PI's check-in of 7 December (3). The question itself is unchanged. Claim C2's reading in `claims.md` was restated at the same check-in.
- r_dir is treated as an open quantity. The null is r_dir = 1, equal sinks at each age.
- A ν/M control is added: five forcing-off tails of P1's 64³ β_i = 0.3, M = 192 run. That run has the M = 64 run's flow seeds, η and forcing, and ν = 30√(1/6)√0.3 against 30√(1/2)√0.3. Configs `configs/stail_m192_t*.yaml`.
- The setup is otherwise as in round 1: ten tails at 64³, M = 64, and five at 128³, M = 64, each 4 τ_A, density forcing off and Alfvénic forcing on.

Questions:
1. With `QUESTION.md` as now written, is the premise sound? Is there a known result that fixes r_dir, in ideal KRMHD or in these runs?
2. What does the setup force? For each part (the model; the white-in-time density forcing; the two sinks and their shares of the loss; the start states; the comparison with the scalar tails; the estimator; the M = 192 control), say whether it fixes S⊥(a), or r_dir, whatever the turbulence does.
3. Does a comparison of the M = 64 and M = 192 tails at 64³ separate the hypercollisions' selection of the surviving free energy from the perpendicular physics? What would each outcome mean, and what can five tails at M = 192 resolve?
4. Does the estimator in `derivations/streaming-tails.md` measure what it says it measures in the real runs?
5. Would a measurement of r_dir be new?

Material (read what you need):
- `studies/05-drain-time/QUESTION.md`; `lab/known-results.md`; claim C2 in `studies/05-drain-time/claims.md`.
- Configs: `studies/05-drain-time/configs/stail_n64_t*.yaml`, `stail_n128_t*.yaml`, `stail_m192_t*.yaml`, written by `code/make_streaming_tail_configs.py` from `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`, `forced_beta0p3_n128.yaml` and `forced_beta0p3_m192.yaml`.
- The parent runs' time series: `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/`, `P1_forced-beta0p3-n128_20261018_184515/`, `P1_forced-beta0p3-m192_20261110_110132/`. The scalar controls' parents: `pilot2_tail_n64_t*.yaml` and `tail_n128_t*.yaml` name them.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`, `streaming-tails-check.py`, `streaming-tails-route2.py`.
- The scalar side: `studies/05-drain-time/configs/pilot2_tail_n64_t*.yaml`, `tail_n128_t*.yaml`; `code/tail_sink.py`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r2/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 2
Judged: Whether the planned forcing-off tails of P1's β_i = 0.3 streaming runs are sound in premise and setup. There are 10 tails at 64³ with M = 64, 5 at 128³ with M = 64, and 5 at 64³ with M = 192 as the ν/M control. They are meant to measure the perpendicular survival S⊥(a) of the free energy over ages 0–3 τ_A, and r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the s ≈ 0 scalar tails, with no m-to-age map. The verdict covers the premise and the main measurement. The M = 192 control holds only in the weaker reading given under "For the PI".

Premise: Open, and now stated correctly.
- `QUESTION.md` no longer claims that ideal KRMHD gives equal sinks. r_dir is an open quantity, with r_dir = 1 as the null.
- That null has a clean meaning. If the advecting flow did not depend on z and the streaming ran along a straight guide field, advection would commute with v∥∂_z. Each velocity component would then be the same passive scalar in the same flow, and r_dir = 1 exactly. KRMHD breaks this in two ways: the flow has k∥ ≠ 0, and each slice w is advected by u + w·b (S09 eq. 30) while it streams along the perturbed field. So r_dir = 1 is the commuting limit, not a prediction.
- No known result fixes r_dir:
  - Lithwick & Goldreich (2001) §2.4 says the slow waves are mixed transversely "analogous to the mixing of a passive scalar" and gives no rate. `QUESTION.md` cites this correctly; I withdraw my round-1 doubt about the citation.
  - Adkins & Schekochihin (2018) is a 1D-1V model driven by a stochastic electric field. It has no perpendicular advection and says nothing about r_dir.
  - Meyrand et al. (2019) find that echoes "fluidise" the compressive cascade. That fits r_dir near 1 but gives no rate by age.
- A rough estimate: the slice's effective flow has rms² ≈ u²(1 + w²), and the Doppler shift changes its correlation time at the same order. This gives |r_dir − 1| = O(⟨w²⟩) ≈ β_i/2 ≈ 0.1–0.15, with the sign not fixed.

What the setup forces: nothing fixes S⊥(a) or r_dir.
- The model: it is linear and passive in g, and it fixes no ratio.
- The white density forcing: it makes the cohort sum exact. The streaming and scalar runs use the same generator, so the injection is matched. It forces no ratio.
- The two sinks: they do not fix r_dir, but at M = 64 they bias it. Over t ≥ 16, the hypercollisions take 27% of the loss at 64³ with M = 64, 11% at 64³ with M = 192, and 38% at 128³.
  - The per-m rates (script `perm.py`) show where the bias comes from. At 64³, D⊥(m)/W(m) rises from 0.29 at m = 0 to about 0.57 at m ≥ 16. At M = 192 it stays flat at 0.55–0.60 from m = 16 to 160. So at 64³ the free energy that the M = 64 hypercollisions remove carries about the same perpendicular rate as the free energy that survives, and the selection effect on ⟨γ⊥⟩ should be a few percent at most.
  - At 128³ the rate is still rising at m = 32–64 (0.37, 0.47, 0.59), and the mean k⊥² rises with it (n⊥² from 24 to 44). There the hypercollisions remove free energy with a higher perpendicular rate. That biases ⟨γ⊥⟩ low and r_dir high, by an amount the setup does not bound.
- The start states: steady and fine. The M = 192 parent has W/ε = 2.02 against 1.70 at M = 64, and W at t = 20 is 0.575 against a mean of 0.636.
- The comparison with the scalar tails: the flows are different realisations. At 128³ the streaming parent has E⁻/E⁺ = 1.28, while the scalar control is balanced (1.02), with u_rms 0.859 against 0.843. To first order this cancels over the ±w slices, but it adds scatter.
- The estimator: it forces nothing.
- The M = 192 control: it does not hold the flow fixed.
  - The parents' median dt differs (0.00118 against 0.00070), so the same forcing seed gives different flows. E± correlates between the two parents at only −0.3 to 0.6, and the tails use different Alfvénic seeds (20261407 against 20261607).
  - E⁺/E⁻ at the 4 τ_A start windows ranges from 0.5 to 2.1, tail by tail.
  - The parents' D⊥(m)/W(m) is 3–5% lower at M = 192 for every m < 32. That includes m = 0, where ν does nothing, so this offset comes from the flow realisation and not from the closure.

Regime:
- The flow is strong and close to balanced at 64³: χ_u = 1.60 (M = 64) and 1.58 (M = 192), with u_rms 0.83 and 0.82.
- At 128³, χ_u = 1.81.
- The dissipation scales are tied to the grid, and the closure takes 11–38% of the loss. This is the regime of P1's runs, not the collisionless asymptotic one, and `QUESTION.md` does not claim otherwise.

Control and null:
- The comparison of M = 64 with M = 192 changes only ν and M, so it tests whether ⟨γ⊥⟩ over 0–3 τ_A is sensitive to the closure. By P1's age map (used for design only), the M = 64 hypercollisions act at ages of about 2–3 τ_A, and those at M = 192 mostly beyond 3.5 τ_A. So the window is the right one.
- It does not isolate "selection" from other effects.
  - It also changes how much free energy the echo returns from 64 < m < 192 (21% of W at m ≥ 32, against 7%).
  - If ⟨γ⊥⟩ does depend on M, that means the perpendicular rate depends on how far the free energy has streamed in m. That is itself the streaming physics, not only a closure artefact.
- What each outcome would mean:
  - Equal ⟨γ⊥⟩ at both M: the 64³ r_dir is insensitive to the closure at the resolved level, and only at 64³.
  - Different ⟨γ⊥⟩: the M = 64 value is not converged in M. M = 192 is the better estimate but is not itself shown converged (D⊥/ε rises from 0.73 to 0.88).
- What it can resolve: I estimated this from the scalar tails' per-tail scatter of S(3) (40% by route 1 and 19% by route A′ at 64³, with S(3) ≈ 0.23).
  - The relative error of ⟨γ⟩ is about 12% (route 1) or 6% (A′) with 5 tails, and 9% or 4% with 10.
  - The 95% resolution of the difference between M = 64 and M = 192 is about 15–35%, before adding the ∫C′/S noise at M = 64.
  - The expected effect is a few percent, the same size as the 3–5% offset from the flow realisation. The likely outcome is "no difference at the 20–30% level", which is weaker than what the parents' per-m rates already show at 64³.

Other explanations not excluded:
- The hypercollisions' selection at 128³, likely biasing r_dir upward.
- Differences in flow realisation and imbalance between paired parents.
- Echo return, which changes with M.
- Too few tails: the expected streaming effect (about 0.1) is close to the 95% resolution of 10 tails at 64³.

Estimator: Steps 1–9 hold in the real runs. In KRMHD, g is linear and passive. The density forcing is white and independent of the flow. The starts are stationary, and the Alfvénic forcing stays on. What it measures is the survivor-weighted perpendicular hazard, (1/3)∫₀³γ⊥ with equal weight per age. That is not the survival the free energy would have without hypercollisions. The ∫C′/S term at M = 64 sits where S(a) is about 0.2–0.4, so it amplifies noise. At M = 192, C′ is close to 0 inside the window. The toy checks test the algebra but not the selection.

Novelty: A rate-by-age comparison of the perpendicular sink with and without streaming, free of any m-to-age map, would be new; I found no published measurement. It is modest: two N, dissipation tied to the grid, and one β_i.

References checked:
- Lithwick & Goldreich (2001), ApJ 562, 279: fetched via ar5iv (astro-ph/0106425). §2.4 "Slow Wave Spectrum" contains the passive-scalar analogy with no rate given; §3 says the entropy mode mixes as a passive scalar.
- Adkins & Schekochihin (2018), JPP 84, 905840107: abstract-level search. It is a 1D-1V model with a stochastic electric field, and echoes suppress Hermite flux. It has no perpendicular advection.
- Meyrand et al. (2019), PNAS 116, 1185: abstract-level search. Fluidisation by stochastic echoes.
- S09 §2.5 eq. (30) and §6.3: read in round 1, not re-fetched.
- Lab data I computed from:
  - the parents' time series for M = 64, M = 192 and 128³ (P1_forced-beta0p3-m64, P1_forced-beta0p3-m192, P1_forced-beta0p3-n128);
  - the scalar control at 128³ (P1_control-s0-n128);
  - the scalar tails' `tail_sink.json` (`runs/pilot-tails-n64-20-b1`, `runs/tails-n128`).

For the PI: The premise and the main measurement are sound, but the M = 192 control is weaker than its stated purpose. With 5 tails it can show only that closure sensitivity at 64³ is below about 20–30%. The parents' D⊥(m)/W(m), flat at about 0.57 for m ≥ 16 at M = 192, already constrain selection at 64³ better than the tails can. The 128³ r_dir carries a hypercollisional bias, likely upward, that nothing in the plan bounds. Report the control as a closure-sensitivity check, not as a separation of selection from physics. For more power, add tails, especially at M = 192 and 128³.

Script: `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r2/perm.py` (D⊥(m)/W(m), D_ν(m)/W(m) and the mean k⊥² by m in the parents). I also re-ran `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r1/share.py` on the M = 192 parent.

Sources:
- [Lithwick & Goldreich 2001 (ar5iv)](https://ar5iv.labs.arxiv.org/html/astro-ph/0106425)
- [Adkins & Schekochihin 2018 (arXiv 1709.03203)](https://arxiv.org/abs/1709.03203v2)
- [Meyrand et al. 2019 (arXiv 1808.04284)](https://arxiv.org/pdf/1808.04284)
