# Referee: the update to C3 (15 M = 192 tails), round 1

## Request

Round 1 of 2. Judge claim C3 in `studies/05-drain-time/claims.md` as a journal referee would. Judge above all its update of 8 December, which the claim's Result line lists. It adds ten forcing-off tails from a 50 τ_A continuation of P1's 64³ β_i = 0.3, M = 192 run, and restates the M = 192 numbers and what C3 says about the closure. Does the evidence support each statement as written, given the setup, the regime and the literature? Is anything overstated, understated or missing? Is the reading of the closure dependence of ⟨γ⊥⟩ at 64³ the one the evidence allows?

Material (paths from the repository root):
- The question: `studies/05-drain-time/QUESTION.md`; the pass rules: `studies/05-drain-time/acceptance.yaml` (term `age_sink_match`).
- The claim: `studies/05-drain-time/claims.md`, C3, and C1 and C2, on which it rests.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`.
- The outputs:
  - `studies/05-drain-time/runs/stails-m192-15/` (`stail_sink.txt`, `stail_sink.json`, `stail_sink.png`, `route_w.txt`, `closure_diff.txt`);
  - `runs/stails-m192-15-b3/`, `-15-ext/` and `runs/stails-m192x-10/`;
  - `runs/stails-n64/`, `-n64-b2/` and `runs/stails-n128/`, `-n128-b2/`;
  - the five-tail M = 192 outputs, `runs/stails-m192/` and `-m192-b4/`.
- The scripts: `studies/05-drain-time/code/stail_sink.py`, `stail_route_w.py`, `closure_diff.py`, `tail_gates.py`, `make_streaming_tail_configs.py`.
- The configs: `studies/05-drain-time/configs/fext_m192.yaml`, `stail_m192_t*.yaml`, `stail_m192x_t*.yaml`, `stail_n64_t*.yaml`. The run log: `studies/05-drain-time/runs.md`.
- The earlier reviews:
  - `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r1.md` and `-r2.md`;
  - `reviews/2026-12-07-referee-c3-r1.md`;
  - `reviews/2026-12-07-critic-stails-n64-r1.md` and `-n128-r1.md`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons and any text changes you would require. You have 15 minutes.

## Report

VERDICT: INCONCLUSIVE
Round: 1
Judged: The 8 December update to C3 (studies/05-drain-time/claims.md). It adds ten forcing-off tails from the 50 τ_A continuation of P1's 64³, β_i = 0.3, M = 192 run, gives r_dir = 0.976 ± 0.052 from 15 pooled tails with a bound of 0.13, and states that "⟨γ⊥⟩ shows no dependence on the closure between M = 64 and M = 192". I also checked whether each new number matches the outputs, and whether the claim reads the closure dependence the way the evidence allows.

Premise: Open, as C3 says. No result I know of fixes how fast the perpendicular cascade removes streaming free energy, by age, compared with a w = 0 scalar. I checked the three papers the claim cites by their abstracts:
- Meyrand et al. 2019 (PNAS 116, 1185) argue for "fluidization" by stochastic echoes.
- Schekochihin et al. 2016 (JPP 82, 905820212) and Parker et al. 2016 argue that echoes suppress phase mixing.
- None of the three gives a sink rate by age or this ratio. The 2016 pair is electrostatic drift-kinetic (ITG-type) turbulence, not the KRMHD compressive sector. The text should say so.
- The bullet still says "I have not opened them". That has to go once the papers are checked.

What the setup forces: Nothing forces the value of r_dir. Two parts of the setup do make r_dir ≈ 1 the trivial outcome at 64³:
- Both fields are advected by flows with the same statistics and removed by the same grid-tied η k⊥⁴.
- At 64³ the scalar has no inertial-convective range (C1), so ages 0–3 τ_A are set by roughly one turnover from the forcing shells to k_d ≈ 10 k₁.
The claim already says this is P1's regime, not the asymptotic one. That is fair.

Regime: As stated: β_i = 0.3, s ≈ 0.55, χ_out ≈ 0.95–0.97, k_d ≈ 10 k₁. The hypercollisions take 27% of the loss at M = 64 and 10% at M = 192 (11% and 9% by window). I checked these against `stail_sink.txt`.

Control and null: I checked every M = 192 number in C3 against `runs/stails-m192-15*`, `stails-m192x-10`, `stails-m192` and `closure_diff.txt`. All match:
- r_dir 0.976 ± 0.052 (0.866–1.087), or 0.823–1.130 in blocks of 3.
- Δ = +0.007 ± 0.023 (−0.045 to +0.059). Route W gives +0.017 ± 0.022 and route A +0.001 ± 0.035.
- Ten tails alone: 0.902 ± 0.041 (0.810–0.994). The groups are 2.7σ apart.
- S(0) values and the age-by-age ratios also match.

The problem is the meaning of the numbers, not their accuracy.

1. Heterogeneity. The M = 192 bound rests on pooling two groups that differ by 2.5σ in T_st and 2.7σ in ⟨γ⊥⟩. On their own, the first five give r_dir 1.095 (0.85–1.34) and the ten give 0.902, which excludes 1. Scaling the 15-tail error by the split (Birge ratio ≈ 2.7) gives ⟨γ⊥⟩ = 0.50 ± 0.054 and a 95% bound on |r_dir − 1| of about 0.24. That is about twice the expected departure, not "at" it. The same scaling widens the closure interval to about −0.12 to +0.13, up to 25% of ⟨γ⊥⟩. Either reading may be right; the present data cannot decide which.

2. The closure sentence. "Shows no dependence on the closure" reads as a finding of no effect. The closure bullet itself says "not resolved". What the evidence allows is: no dependence is resolved; at 95% |Δ| ≲ 0.06 (0.075 in blocks), about 12–15% of ⟨γ⊥⟩, under tail-to-tail errors. Which window is used decides the sign of Δ: +0.062 against the first five on their own T_st, −0.034 against the ten.

3. The falsification bullet. It reads "Falsified by: an interval of r_dir that excludes 1 … as the ten new M = 192 tails alone give". As written, this says the claim is already falsified, which contradicts the headline. Either the ten-alone result counts, and the headline changes, or it is a subset diagnostic of a pooling fixed beforehand, and it comes out of the falsification bullet.

Other explanations: The claim states as fact that "the forced run varies on times of order 50 τ_A". The evidence does not show it. I computed per-tail route A′ rates (pooled T_st) from the local tail time series; the scripts are `/private/tmp/claude-501/s/921319572661/scratchpad/pertail.py` and `flow.py`.
- Per-tail ⟨γ⊥⟩ scatters with an SD of about 0.05.
- The two groups' means are 0.468 and 0.535.
- The flow amplitude over each tail's first 3 τ_A is the same in both groups: u_rms 0.823 against 0.826, χ_out about 0.95–0.97. Its correlation with the per-tail rate is weak (0.39).
- Much of the split comes from one start state, t030: ⟨γ⊥⟩ = 0.38, with D/(W/T_st) = 0.70 at switch-off. Without it the first five average 0.490.

So three explanations remain open: slow variation of the g sector's W/ε, sampling of the start-state age composition, or chance at p ≈ 0.01–0.04. With a per-tail SD of 0.05, resolving a closure effect of 0.02–0.03 needs about 4× the tails.

There is also a physics content the claim leaves out. At M = 64 the hypercollisions remove about 65% of the perpendicular survivors by age 3: ∫γ_ν ≈ 1.04, S(3) = 0.077 against 0.20 at M = 192. That ⟨γ⊥⟩ still moves by less than about 12% is weak evidence that the perpendicular sink depends little on κ at 64³. This holds only with the echo and flow-realisation confounds the claim already lists.

Novelty: As before, a direct bound on r_dir at grid-tied dissipation that uses no map from m to age. The update adds the closure-sensitivity number and shows that slow or start-state scatter dominates the error at 64³. That second result is useful and should be stated as a finding.

References checked:
- Meyrand et al. 2019, PNAS 116(4), 1185–1194: by abstract (arXiv:1808.04284). It supports "fluid-like via stochastic echo" and gives no sink rate.
- Schekochihin et al. 2016, JPP 82, 905820212: by abstract (arXiv:1508.05988) and the Cambridge listing. It is electrostatic drift-kinetic, phase mixing against advection, with no age-resolved sink.
- Parker et al. 2016 (arXiv:1603.06968): by abstract. Phase-mixing transfer is suppressed in turbulence.
- I did not read `reviews/` or the journal. The referee role forbids it, though the request listed them. The 0.1–0.15 expected departure is taken as the claim states it.

Text changes required:
- (a) In the statement, replace "⟨γ⊥⟩ shows no dependence on the closure" with "no dependence of ⟨γ⊥⟩ on the closure is resolved: Δ = +0.007 ± 0.023, |Δ| ≲ 0.06 at 95% (about 12% of ⟨γ⊥⟩), under tail-to-tail errors".
- (b) In the statement, qualify the M = 192 case. The 15-tail interval treats two windows that differ by 2.5–2.7σ as one population. The ten continuation tails alone exclude 1 (0.81–0.99) and the first five give 1.095 (0.85–1.34). With the error scaled by the split, the bound is about 0.24. So "the two 64³ cases bound |r_dir − 1| at the size of the expected departure" holds for M = 64 only, and for M = 192 only on the pooling taken.
- (c) Rewrite the falsification bullet so it does not cite the ten-alone result as a falsification already met.
- (d) In the 15-tails bullet, replace "The forced run varies on times of order 50 τ_A" with a statement that the cause of the split is undetermined. Report that u_rms is the same in both groups and that tail t030 accounts for much of the split.
- (e) Apply the same caveat in the power bullet. Remove "I have not opened them" once the papers are checked.

For the PI: The numbers are right. Two headline sentences overstate them: "shows no dependence" should read "not resolved, ≲12%", and the M = 192 bound of 0.13 holds only if the two windows are pooled. With changes (a)–(e) I expect round 2 to support it without new runs. A firmer statement on the closure needs about 4× the M = 192 tails.

Sources:
- [Meyrand et al. 2019, arXiv:1808.04284](https://arxiv.org/pdf/1808.04284)
- [Meyrand et al. 2019, OSTI record](https://www.osti.gov/biblio/1489718)
- [Schekochihin et al. 2016, arXiv:1508.05988](https://arxiv.org/abs/1508.05988v2)
- [Schekochihin et al. 2016, JPP (Cambridge Core)](https://www.cambridge.org/core/journals/journal-of-plasma-physics/article/phase-mixing-versus-nonlinear-advection-in-driftkinetic-plasma-turbulence/9F11AFC0CC978686E0820F698F53A0C8)
- [Parker et al. 2016, arXiv:1603.06968](https://arxiv.org/pdf/1603.06968)
