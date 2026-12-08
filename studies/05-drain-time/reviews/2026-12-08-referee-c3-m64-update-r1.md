# Referee, round 1: C3's update of 8 December (2), the 20 M = 64 tails in two windows

## Request

Round 1 of 2. Judge claim C3 in `studies/05-drain-time/claims.md` as a journal referee would. Judge above all its update of 8 December (2), which the claim's Result line lists. It adds ten forcing-off tails from a 50 τ_A continuation of P1's 64³ β_i = 0.3, M = 64 run, and restates the M = 64 number and bound, the closure difference, and the bullets that rest on them. It also restates the prior-work bullet from the papers' full text. Does the evidence support each statement as written, given the setup, the regime and the literature? Is anything overstated, understated or missing? Is the reading of the two windows at M = 64 the one the evidence allows?

Material (paths from the repository root):
- The question: `studies/05-drain-time/QUESTION.md`; the pass rules: `studies/05-drain-time/acceptance.yaml` (term `age_sink_match`).
- The claim: `studies/05-drain-time/claims.md`, C3, and C1 and C2, on which it rests.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`.
- The outputs:
  - `studies/05-drain-time/runs/stails-n64-20/` (`stail_sink.txt`, `stail_sink.json`, `stail_sink.png`, `route_w.txt`, `closure_diff.txt`);
  - `runs/stails-n64-20-b2/`, `-n64-20-ext/`, `runs/stails-n64x-10/`, `-n64-10p/`, `-n64x-10p/` (with `window_diff.txt`);
  - `runs/stails-n64/`, `-n64-b2/` (the first ten alone);
  - `runs/stails-m192-15/`, `-15-b3/`, `-15-ext/`, `runs/stails-m192x-10/`; `runs/stails-n128/`, `-n128-b2/`.
- The scripts: `studies/05-drain-time/code/stail_sink.py`, `stail_route_w.py`, `closure_diff.py`, `tail_gates.py`, `make_streaming_tail_configs.py`.
- The configs: `studies/05-drain-time/configs/fext_m64.yaml`, `stail_n64_t*.yaml`, `stail_n64x_t*.yaml`, `fext_m192.yaml`. The run log: `studies/05-drain-time/runs.md`.
- The prior work: Schekochihin et al. (2016, JPP 82, 905820212; arXiv:1508.05988), Parker et al. (2016, PoP 23, 070703; arXiv:1603.06968), Meyrand et al. (2019, PNAS 116, 1185; arXiv:1808.04284).
- The earlier reviews:
  - `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r1.md` and `-r2.md`;
  - `reviews/2026-12-07-referee-c3-r1.md`;
  - `reviews/2026-12-08-referee-c3-update-r1.md` and `-r2.md`;
  - `reviews/2026-12-07-critic-stails-n64-r1.md`, `-n128-r1.md`, `reviews/2026-12-08-critic-closure-m192-r1.md`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons and any text changes you would require. You have 15 minutes.

The call said the paths were from the repository root, "which is the current working directory's repository", and added two lines: never to put an email address, user name or personal detail in a web request, and to write any script to `studies/05-drain-time/reviews/2026-12-08-referee-c3-m64-update-r1/`. The request is otherwise as above.

## Report

VERDICT: INCONCLUSIVE
Round: 1
Judged: The 8 December (2) update to C3. It adds ten forcing-off tails from the 50 τ_A continuation of P1's 64³, β_i = 0.3, M = 64 run. The update gives r_dir = 0.983 ± 0.037 (bound 0.095, or 0.12 with blocks), reads the two windows as showing no split, so that the pooled error needs no scaling, and gives the closure difference as −0.003 ± 0.022. It also restates the prior-work bullet.

Premise: Still open. No paper measures a perpendicular sink rate by age, or this ratio, for streaming free energy against a passive scalar. I read the full text of all three cited papers.
- Schekochihin et al. 2016 (arXiv:1508.05988) and Parker et al. 2016 (arXiv:1603.06968) use electrostatic drift kinetics with straight field lines. S16 sets δB = 0 in §2. Parker uses "an unsheared slab". In those models the free energy streams only along B₀, so the field-line-wandering mechanism that QUESTION.md gives as the reason r_dir can differ from 1 is not in them. Meyrand et al. 2019 (KRMHD) does include it: their field lines "wander widely".
- Meyrand's text does contain the quoted phrase, "as a well-behaved 'fluid' passive scalar would do". The same paragraph says advection nullifies phase mixing "except at the forcing scales". Meyrand measures no damping rate.

What the setup forces: Nothing forces r_dir = 1 or the window result. One feature of the setup matters for the bound, though. All 20 scalar tails come from one s = 0 run (`forced_s0dt.yaml`). That run's W fluctuates more than the streaming runs' (W std/mean 0.23–0.25, a near miss on the steady-state gate). Its two 50 τ_A halves give T_ps = 1.94 and 2.13 (C1). The scalar carries about 85% of r_dir's variance (relative errors 3.5% against 1.5%). So the window question that decides the bound is on the scalar side, and the update does not examine it.

Regime: P1's 64³ run, with k_d ≈ 10 k₁ and strong flow (χ_out 0.97). The hypercollisions take 27% of the loss in both windows (27.2% and 27.7%). The scalar has no inertial-convective range at 64³ (C1). So the tails mostly sample the band between the forcing and dissipation scales, which is where Meyrand et al. find phase mixing is not suppressed. The rough size of the expected departure, from a twiddle argument: slice w is carried by u + w·b, with ⟨w²⟩ = β_i/2 = 0.15. That gives r_dir ≈ 1/√1.15 ≈ 0.93 if the mixing rate scales with the flow's amplitude, or about 0.87 if it scales with the amplitude squared. This is consistent with the 0.1–0.15 the claim quotes. The leading effect gives r_dir < 1, but decorrelation could offset it.

Control and null: I checked every M = 64 number in the statement and in the bullets on the update against `runs/stails-n64-20{,-b2,-ext}/`, `stails-n64x-10{,p}/window_diff.txt`, `stails-n64-10p/` and both `closure_diff.txt` files. All match: 0.983 (0.905–1.061); b2 0.121; streaming windows +0.021 ± 0.015 (1.4σ); route W +0.021 ± 0.012; closure −0.003 ± 0.022, 95% −0.049 to +0.043; age-by-age ratios 1.02, 1.02, 0.98, 0.94, 0.99, 0.97. On the streaming side the two windows really do not differ by a resolved amount, and T_st is steady (1.603 against 1.610).

Three problems remain.
1. The scalar tails show a window split at least as large as the streaming one, and the claim does not report it. I recomputed route A′ from `runs/pilot-tails-n64-20/tail_sink.json`, `per_tail` (inline Python; I wrote no file). It sets S(3) = Σ S3_i / Σ [W0_i(0)/(ε T_ps)] and jackknifes over tails.
   - On the pooled T_ps: γ_sc = 0.519 ± 0.023 for tails starting at t = 10–55 and 0.469 ± 0.015 for t = 60–103. Δ = 0.050 ± 0.028, 1.8σ. The streaming split, by the same measure, is 1.4σ.
   - On each half's T_ps (C1's 1.94 and 2.13; those halves only approximately match the tails' start windows): 0.536 against 0.455, about 2.9σ. This is like for like with M = 192's 2.7σ split.
   - The start states' W₀/(ε T_ps) averages 0.84 in the first half and 1.19 in the second. This is the same start-state-sampling mechanism the claim proposes for M = 192.
   - Treated as M = 192 was, by scaling the scalar's error by the Birge ratio, the M = 64 bound becomes about 0.13–0.15 (ratio 1.8) or about 0.19–0.23 (ratio 2.9), instead of 0.095.
   - So "bounds |r_dir − 1| at 0.095 … at or below the size of the expected departure" rests on treating the 20 scalar tails as interchangeable. C3 drops that same assumption at M = 192.
2. Statistical power. The interval 0.905–1.061 contains r_dir ≈ 0.93, the leading estimate above. If the true value were r = 0.90, the interval would exclude 1 about 70% of the time with blocks of one tail, and about 45% of the time with blocks of 2 and 4. So the M = 64 case cannot tell the null from the expected departure.
3. Stale numbers in bullets the update did not list:
   - The 128³ hypercollision bullet still reads "−0.007 ± 0.023, |Δ| ≲ 0.06", which comes from the first ten tails. On the current tails it should be +0.003 ± 0.022 (M = 192 minus M = 64), |Δ| ≲ 0.05.
   - The 15-tail jackknife sub-bullet gives the split-scaled closure interval as "about −0.12 to +0.13". The headline gives −0.12 to +0.11, which matches the current Δ.

Other explanations: The evidence does not exclude a slow scalar-side variation of about 10% in γ_sc between halves of the s = 0 run. That is the size of the effect sought. Nor does it exclude a split of up to 0.055 on the streaming side (11% of ⟨γ⊥⟩, about half the size of the M = 192 split). The closure caveats already in the claim (echo return from m > 64, flow realisation) stand. The streaming and scalar runs share forcing seeds but have different time steps, so their windows are different flow realisations. Pairing the tails by start time would therefore not cancel the scatter.

Novelty: A bound, measured directly from tails with no map from m to age, on the ratio of the perpendicular sink rates of streaming free energy and a passive scalar in KRMHD, at grid-tied dissipation scales. No earlier work measures this. It is modest, and at 64³ it is near the forcing scale.

References checked:
- Schekochihin et al. 2016, arXiv:1508.05988: full text via pdftotext. Eq. (4.22) is the constant-flux argument f̃²(s) k⊥u⊥ ~ const, at each s (the variable conjugate to v∥, not the moment m). It applies after the phase-mixing term is neglected under (4.19), for m ≫ 1, in the advection-dominated region k∥v_th ≲ k⊥u⊥ (4.20). §2 sets δB = 0.
- Parker et al. 2016, arXiv:1603.06968: full text. "Electrostatic ITG-driven drift-kinetic turbulence in an unsheared slab". The streaming term is v∥∇∥ along ẑ.
- Meyrand et al. 2019, arXiv:1808.04284: full text. The quote is verified. The same paragraph says "except at the forcing scales". The paper says field lines "wander widely" and reports no sink rate.
- One web search turned up no measurement of this ratio.

For the PI:
- Required text changes:
  (a) Report the scalar tails' window split, computed on matched windows with each window's own T_ps, and state the M = 64 bound with the scalar error scaled as at M = 192, or argue why those tails are interchangeable. Until then, qualify "at or below the size of the expected departure".
  (b) Change "show no split" to "show no resolved split (1.4σ); one up to 0.055, 11% of ⟨γ⊥⟩, is not excluded". Change "The pooled 20-tail error needs no scaling" to say that this holds for the streaming error, and that scaling it by 1.4 would move the bound only to about 0.10, because the scalar's error dominates.
  (c) Add to the power bullet that the interval contains r_dir ≈ 0.9, and that a departure of 0.10 would have been detected only about 45–70% of the time.
  (d) Fix the two stale numbers above.
  (e) Prior work: say that S16 and Parker have δB = 0, so the field-line term is absent there. Replace "assume … (eq. 4.22), r_dir ≈ 1 by assumption" with "argue that phase mixing is negligible in the advection-dominated region (eqs. 4.19–4.20) and cascade f̃(s) at the fluid rate (eq. 4.22), which with straight field lines amounts to r_dir ≈ 1 there". Add Meyrand's "except at the forcing scales", given that 64³ has no inertial range.
- A bookkeeping aside, not physics: the claim names run `05_fext-m64_20261208_140107`, while the output headers name `P1_fext-m64_20261208_140123`.
- Files: `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/claims.md` (C3), `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/runs/pilot-tails-n64-20/tail_sink.json` (the scalar per-tail values behind point 1), `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/runs/stails-n64x-10/window_diff.txt`.
- I did not read the earlier reviews the request listed, because my brief bars reading a study's `reviews/`. I judged from the claim, the outputs, the configs and the papers.
