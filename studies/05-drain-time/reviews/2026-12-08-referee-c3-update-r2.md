# Referee: the update to C3 (15 M = 192 tails), round 2

## Request

Round 2 of 2. This is the same question as round 1 (`studies/05-drain-time/reviews/2026-12-08-referee-c3-update-r1.md`, whose report you may read). Judge claim C3 in `studies/05-drain-time/claims.md` as a journal referee would. Judge above all its update of 8 December, which the claim's Result line lists. Does the evidence support each statement as written, given the setup, the regime and the literature? Is anything overstated, understated or missing? Is the reading of the closure dependence of ⟨γ⊥⟩ at 64³ the one the evidence allows?

What changed since round 1: C3's text only, with no new runs or outputs.
- The statement now says that no closure dependence is resolved, with |Δ| ≲ 0.06 at 95%. It also says that the M = 192 bound holds only on the 15 tails pooled, and gives the two windows' subsets and the bound of about 0.24 with the error scaled by the split.
- The bounds, 15-tail, power, 128³, falsification and prior-work bullets are rewritten to match.
- The critic's round on the same numbers is added (`reviews/2026-12-08-critic-closure-m192-r1.md`).

The material is as in round 1:
- `QUESTION.md` and `acceptance.yaml`;
- `claims.md` (C1–C3);
- `derivations/streaming-tails.md`;
- the outputs in `runs/stails-m192-15/`, `-15-b3/`, `-15-ext/`, `runs/stails-m192x-10/`, `runs/stails-n64/`, `-n64-b2/`, `runs/stails-n128/`, `-n128-b2/`, `runs/stails-m192/` and `-m192-b4/`;
- the scripts in `code/`, the configs in `configs/` and the run log `runs.md`.

All paths are under `studies/05-drain-time/`. Your round 1 scripts are in `studies/05-drain-time/reviews/2026-12-08-referee-c3-update-r1/`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons and any text changes you would require. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 2
Judged: Whether claim C3 in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/claims.md, as rewritten after round 1, says only what the evidence allows. I focused on its 8 December update: r_dir = 0.976 ± 0.052 at 64³ with M = 192 from 15 pooled tails, the pooling caveat, and the reading of the closure dependence, Δ = ⟨γ⊥⟩(M = 64) − ⟨γ⊥⟩(M = 192). I checked that changes (a) to (e) from round 1 were made and looked for anything still overstated or missing. There were no new runs, so the numbers checked in round 1 stand.

Premise: Still open, as in round 1. No known result fixes the perpendicular sink rate of the streaming free energy by age, or its ratio to a w = 0 scalar.
- Meyrand et al. 2019 (PNAS 116, 1185; arXiv:1808.04284) covers KRMHD's compressive sector. It gives "fluidization" by stochastic echoes, but no sink rate by age.
- Schekochihin et al. 2016 and Parker et al. 2016 are electrostatic drift-kinetic. The claim now says so correctly.
- A round-2 search found nothing newer that answers the question.

What the setup forces: Nothing new since round 1. Two things make r_dir ≈ 1 the trivial outcome at 64³: both fields are removed by the same grid-tied η k⊥⁴, and the scalar has no inertial range there. The claim already restricts itself to P1's regime and calls the result "not a finding of equality".

Regime: Unchanged and stated correctly.
- β_i = 0.3, so s ≈ 0.55.
- χ_out = 0.97, 0.95 and 0.93.
- The hypercollisions take 27% of the loss at M = 64, 10% at M = 192 (11% and 9% by window) and 38% at 128³.
- This is grid-tied dissipation, not the asymptotic regime.

Control and null: All five round-1 changes were made.
- (a) The statement now says no closure dependence is resolved, with |Δ| ≲ 0.06 at 95%.
- (b) The M = 192 bound is now stated as holding only on the 15 tails pooled. The text gives the ten tails alone (0.81–0.99), the first five (1.095, 0.85–1.34) and the bound of about 0.24 with the error scaled by the split.
- (c) The falsification bullet no longer cites the ten-tail result as a falsification already met. It now names a resolved split between windows as what would make the pooled interval the wrong one.
- (d) The cause of the split is now given as undetermined, with u_rms equal in both groups, tail t030, and p = 0.026 and 0.051.
- (e) The power and 128³ bullets match.

I rechecked the new numbers:
- Birge ratio: the two groups, 0.446 ± 0.032 and 0.542 ± 0.016, differ by 2.68σ, so 0.020 × 2.7 = 0.054.
- Bound with the scaled error: r_dir has a relative error of about 11.4%, and 2.145 × 0.111 ≈ 0.24.
- Closure interval with the scaled error: 0.007 ± 2.262 × 0.055 gives −0.12 to +0.13.
- "Not resolved" holds under every choice of window:
  - first five on their own T_st: Δ = +0.062 ± 0.034, 95% about −0.03 to +0.16 (t at 4 degrees of freedom);
  - the ten alone: Δ = −0.034 ± 0.019, 95% −0.078 to +0.010;
  - pooled: −0.045 to +0.059;
  - route W and route A also contain 0 (`runs/stails-m192-15/closure_diff.txt`).
- So "no dependence resolved" is the reading the evidence allows. Only the size of the bound depends on the pooling.

Required text change, one clause:
- The statement qualifies the M = 192 r_dir bound by the pooling but not the closure bound, which rests on the same pooled 15-tail jackknife.
- "|Δ| ≲ 0.06 at 95%, about 12% of ⟨γ⊥⟩, under the tail-to-tail errors" should read "… on the 15 M = 192 tails pooled; with the error scaled by the split between windows, about −0.12 to +0.13, up to 25% of ⟨γ⊥⟩".
- The same qualifier belongs on the closure bullet's "moves by less than about 12%… weak evidence". At present the scaled interval appears only in the 15-tail sub-bullet.
- Round 1 raised this in its body (point 1). It was left out of my wording of (a); that omission was mine. It does not change what C3 claims.

Other explanations: Things the evidence does not exclude.
- Spread per tail. I recomputed ⟨γ⊥⟩ tail by tail, each tail normalised by its own W(0)/T_st (script `/private/tmp/claude-501/s/921319572661/scratchpad/r2/m64tail.py`).
  - The standard deviation across tails is 0.027 at M = 64 and 0.057 at M = 192 (0.046 without t030). That is a variance ratio of about 4.4, p ≈ 0.02.
  - So the weaker closure roughly doubles the tail-to-tail scatter, even though the mean does not move by a resolved amount.
  - This fits the start-state explanation: with less hypercollisional damping, each tail's rate depends more on the free energy its start state holds at high m. The claim's figure of 0.05 for the scatter is the M = 192 value, and the estimate of "four times the tails" correctly uses it. I recommend a line saying the scatter is about twice that at M = 64. Optional.
- One window per run. The M = 64 tails (t = 20–65) and the 128³ tails (t = 20–60) each come from a single window, so their errors do not include variation between windows.
  - At M = 64 the two halves differ by 0.026, 1.65σ, so no split is shown there.
  - The M = 64 bound of 0.13 stands, but it carries the same untested assumption. The falsification bullet's "other seeds" covers this. Optional: say so where the bound is stated.
- Size of the scaled bound. The bound of about 0.24 is a lower estimate. With two windows, the between-window term has one degree of freedom. Optional: write "about 0.24 or more".

Novelty: As in round 1:
- a direct bound on r_dir at grid-tied dissipation with no map from m to age;
- a closure-sensitivity check that resolves no change in the mean, while 65% of the survivors are removed collisionally at M = 64;
- the finding that variation between windows or start states, not tail count alone, limits the M = 192 error.

References checked:
- Meyrand et al. 2019: by the arXiv:1808.04284 listing in a round-2 search, and its abstract in round 1. It is KRMHD compressive turbulence, fluidized by stochastic echo, with no sink rate by age. This matches the bullet.
- Schekochihin et al. 2016 (arXiv:1508.05988) and Parker et al. 2016 (arXiv:1603.06968): not reopened in round 2. I rely on my round-1 check of their abstracts, which matches the bullet's description.
- Adkins & Schekochihin 2018 (JPP 84, 905840107; arXiv:1709.03203): a solvable 1D-1V Vlasov–Landau model in which echoes suppress the flux to high m. I checked it by search summary. It is related prior work, optional to cite. It does not supply the commuting-advection null.
- A general search found no 2024–2026 result that gives r_dir or an age-resolved sink.
- I did not read STATE.md, the journal, the check-ins, or the reviews other than my own round 1 and the critic's round 1, which the request lists.

Remaining minor points, not blocking:
- The prior-work bullet still says "I have not opened them". As a disclosure in the claims ledger, I accept it as honest, since the bullet's content matches the abstracts. The papers must be read before any of this goes into a paper.
- The claim gives the difference on the continuation's T_st as −0.003 in the 15-tail bullet and −0.002 (the critic's) in its last sub-bullet. Both are attributed, so this is a rounding difference only.
- For the ten tails alone, route A gives 0.743–1.040, which contains 1, while route A′ excludes 1. Optional: add this to the diagnostic.

For the PI: C3 now states what the evidence allows. No closure dependence is resolved under any choice of window, and the M = 192 bound is honestly conditioned on the pooling. I ask for one clause: the 0.06 (12%) closure bound also holds only on the pooled tails, and becomes about 0.13 (25%) with the error scaled by the split. With that edit I would accept the update.

Sources:
- [Meyrand et al. 2019, arXiv:1808.04284](https://arxiv.org/pdf/1808.04284)
- [Adkins & Schekochihin 2018, arXiv:1709.03203](https://arxiv.org/abs/1709.03203v2)
- [Adkins & Schekochihin 2018, Cambridge Core](https://resolve.cambridge.org/core/journals/journal-of-plasma-physics/article/abs/solvable-model-of-vlasovkinetic-plasma-turbulence-in-fourierhermite-phase-space/000E7BCAA305329FD131F8A9245ABB6C)
- [Kunz et al., arXiv:1501.06771 (KRMHD compressive sector background, from the search)](https://arxiv.org/pdf/1501.06771)
- [GANDALF solver paper, arXiv:2511.21891 (from the search)](https://arxiv.org/pdf/2511.21891)
