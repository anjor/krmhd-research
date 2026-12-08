# Referee, round 2: C3's update of 8 December (2), the 20 M = 64 tails in two windows

## Request

Round 2 of 2. Judge claim C3 in `studies/05-drain-time/claims.md` as a journal referee would, above all its update of 8 December (2), which the claim's Result line lists. The question is the same as in round 1: does the evidence support each statement as written, given the setup, the regime and the literature? Is anything overstated, understated or missing? Is the reading of the two windows at M = 64 the one the evidence allows?

Your round 1 verdict was INCONCLUSIVE, with these required text changes, quoted from your report:
  (a) Report the scalar tails' window split, computed on matched windows with each window's own T_ps, and state the M = 64 bound with the scalar error scaled as at M = 192, or argue why those tails are interchangeable. Until then, qualify "at or below the size of the expected departure".
  (b) Change "show no split" to "show no resolved split (1.4σ); one up to 0.055, 11% of ⟨γ⊥⟩, is not excluded". Change "The pooled 20-tail error needs no scaling" to say that this holds for the streaming error, and that scaling it by 1.4 would move the bound only to about 0.10, because the scalar's error dominates.
  (c) Add to the power bullet that the interval contains r_dir ≈ 0.9, and that a departure of 0.10 would have been detected only about 45–70% of the time.
  (d) Fix the two stale numbers above. [The 128³ hypercollision bullet's "−0.007 ± 0.023, |Δ| ≲ 0.06", and the 15-tail sub-bullet's "about −0.12 to +0.13".]
  (e) Prior work: say that S16 and Parker have δB = 0, so the field-line term is absent there. Replace "assume … (eq. 4.22), r_dir ≈ 1 by assumption" with "argue that phase mixing is negligible in the advection-dominated region (eqs. 4.19–4.20) and cascade f̃(s) at the fluid rate (eq. 4.22), which with straight field lines amounts to r_dir ≈ 1 there". Add Meyrand's "except at the forcing scales", given that 64³ has no inertial range.
  Aside: the claim named run `05_fext-m64_20261208_140107` while the output headers name `P1_fext-m64_20261208_140123`.

What changed since round 1:
- The scalar's tails are split by the halves of the scalar's forced run, each half on its own T_ps and on the pooled T_ps, and by route A; the M = 64 bound is stated with the scalar's error scaled by that split as well as as measured, in the statement and in the bullets. New scripts: `studies/05-drain-time/code/tps_window.py`, `code/scalar_split.py`; outputs `runs/scalar-n64-w1/`, `-w2/`, `-p1/`, `-p2/`, `runs/scalar-n64-split/scalar_split.txt`.
- The power bullet gives the chance that the interval would exclude 1 for a true r_dir of 0.90 and 0.93.
- The streaming windows' bullet says "no resolved split (1.4σ)", what is not excluded, and what scaling the streaming error would do; the pooled-T_st window difference is corrected for the common T_st error (`code/closure_diff.py --shared-parent`), and its S(0) origin is given (critic, `reviews/2026-12-08-critic-m64-windows-r1.md`).
- The two stale numbers are fixed, the run's folder name is given, and the prior-work bullet says the 2016 papers have straight field lines, gives Schekochihin et al.'s eqs. 4.19–4.22 as you put them, and adds Meyrand et al.'s "except at the forcing scales".

Material (paths from the repository root):
- The question: `studies/05-drain-time/QUESTION.md`; the pass rules: `studies/05-drain-time/acceptance.yaml` (term `age_sink_match`).
- The claim: `studies/05-drain-time/claims.md`, C3, and C1 and C2, on which it rests.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`.
- The outputs: `studies/05-drain-time/runs/stails-n64-20/`, `-n64-20-b2/`, `-n64-20-ext/`, `runs/stails-n64x-10/`, `-n64-10p/`, `-n64x-10p/` (with `window_diff.txt`), `runs/stails-n64/`, `-n64-b2/`, `runs/stails-m192-15/`, `-15-b3/`, `-15-ext/`, `runs/stails-m192x-10/`, `runs/stails-n128/`, `-n128-b2/`, and the new `runs/scalar-n64-w1/`, `-w2/`, `-p1/`, `-p2/`, `runs/scalar-n64-split/`; the scalar's `runs/pilot-tails-n64-20/` and `-20-b1/`.
- The scripts: `studies/05-drain-time/code/stail_sink.py`, `stail_route_w.py`, `closure_diff.py`, `tail_gates.py`, `tail_sink.py`, `tps_window.py`, `scalar_split.py`, `make_streaming_tail_configs.py`.
- The configs: `studies/05-drain-time/configs/fext_m64.yaml`, `stail_n64_t*.yaml`, `stail_n64x_t*.yaml`. The run log: `studies/05-drain-time/runs.md`.
- The prior work: Schekochihin et al. (2016; arXiv:1508.05988), Parker et al. (2016; arXiv:1603.06968), Meyrand et al. (2019; arXiv:1808.04284). Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons and any text changes you would require. You have 15 minutes.

The call added that the repository root is the current working directory's repository, and two lines: never to put an email address, user name or personal detail in a web request, and to write any script to `studies/05-drain-time/reviews/2026-12-08-referee-c3-m64-update-r2/`. The request is otherwise as above.

## Report

VERDICT: SUPPORTED
Round: 2
Judged: Claim C3 in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/claims.md, mainly its update of 8 December (2). That update adds 20 M = 64 streaming tails drawn from two 50 τ_A windows. It also adds the scalar's split between the two halves of its forced run, which widens the 64³ M = 64 bound, plus the power, prior-work and stale-number fixes from my round 1. The question was whether the statement and bullets, as written, say no more and no less than the evidence allows, and whether the claim reads the two windows at M = 64 correctly.

Premise: Still open. No known result fixes r_dir. Schekochihin et al. (2016) and Parker et al. (2016) use straight field lines (δB = 0), so the field-line term is absent. Meyrand et al. (2019) find passive-scalar-like spectra "except at the forcing scales" and measure no sink rate by age. The prior-work bullet now says this correctly.

What the setup forces: Nothing forces r_dir = 1 or the bound, as found in round 1. In the window reading, the scalar's half-split on each half's own T_ps (+0.082) is the pooled-T_ps split (+0.050) plus the difference between the two halves' T_ps, ln(2.133/1.938)/3 = 0.032. Route A′ has to do this, because its S(3) is proportional to T_ps. The claim gives both splits. The streaming side's 1.4σ difference comes almost entirely from the start states' S(0) (normalised per group it is +0.002). That is sampling, not physics, and the claim says so.

Regime: 64³, β_i = 0.3, so s = √β_i ≈ 0.55. The flow is strong (χ_out = 0.97). Dissipation is tied to the grid (k_d ≈ 10 k₁). Hypercollisions take 27% of the loss in both windows of the M = 64 run. The scalar has no inertial range at 64³, and the claim says so. Ages 0–3 τ_A, 4 τ_A tails. This is P1's regime, not the asymptotic one, and the claim says that too.

Control and null: r_dir = 0.983 ± 0.037 (95% 0.905–1.061) from the 20 tails pooled. All my numbers check against /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/runs/scalar-n64-split/scalar_split.txt and the -w1/-w2/-p1/-p2 tail_sink.txt files:
- T_ps 1.938 ± 0.043 against 2.133 ± 0.041 (3.3σ).
- ⟨γ_sc⟩ 0.537 against 0.454 (2.8σ); 0.519 against 0.469 on the pooled T_ps (1.8σ).
- Bound with the scalar error scaled: 0.22, or 0.15 on the pooled T_ps.
- Power at r_dir = 0.90: 0.72, 0.45 with blocks, 0.14–0.30 scaled. At 0.93: 0.41.
The statement now says the expected-size bound holds only with the scalar's tails pooled, and gives the scaled bound. The power bullet says the M = 64 case cannot yet tell the null from a departure of the expected size. That is the reading the evidence allows. No case differs from the null, and none excludes a departure of about 0.1.

Other explanations:
1. Required fix: the Windows bullet (line 55) is now stale. It says the scalar's T_ps over other windows (2.007–2.087) "moves r_dir by at most 0.015". The halves the claim now reports, 1.938 and 2.133, applied to all 20 tails give r_dir = 1.018 and 0.954, shifts of +0.035 and −0.029. Change it to "at most about 0.035 over the two 50 τ_A halves (1.938, 2.133)". This changes no conclusion, because the scaled bound already covers it.
2. Recommended: say the split depends on the estimator. The tails' own W₀(3)/W₀(0) needs neither T_ps nor ε, and it does not split: 0.187 against 0.190, difference −0.003 ± 0.016 (w1/w2 tail_sink.txt). The split shows only in estimators built on the loss rate: D(3)/ε (route A), T_ps·D(3)/W₀(0) (route A′) and D(3)/D(0+). Suggested sentence: "The tails' W₀(3)/W₀(0), which uses neither T_ps nor ε, does not split (0.187 against 0.190); the split is in the loss rates relative to the content, and its cause is not determined." That softens "The scalar's side does split" without changing the bound.
3. Recommended: the scalar parent was the steady-state near miss (W std/mean 0.233 over 100 τ_A). That is the likely context of the 10% T_ps drift and is worth one clause.
4. The Birge scaling rests on a two-window split, which estimates the variance between windows with one degree of freedom. So "about 0.22" is itself rough, and the claim's "about" is right. A second window of an s = 0 run, already named under "Falsified by", is the test.
5. Wording: "the interval 0.905–1.061 contains r_dir ≈ 0.9" is my own round-1 phrasing, but 0.90 lies just outside it. Better: "reaches 0.905 (0.879 with blocks of 2 and 4), so it does not exclude a departure of about 0.1".
6. Optional: add "so it cannot yet tell the null from a departure of that size" to the statement itself, not only to the power bullet.
7. Bookkeeping only: the age-by-age line at M = 64 appears twice (lines 48 and 51).

Novelty: Unchanged. C3 gives a direct bound on the sink ratio by age, with no map from m to age, at grid-tied dissipation scales. As far as I know, no prior paper measures this. At 64³ the bound is of the expected size only on pooled scalar tails, and about twice that with the scaled error.

References checked:
- Meyrand et al. 2019 (arXiv:1808.04284): read the full PDF text. Confirmed "field lines wander widely", "as a well-behaved 'fluid' passive scalar would do" and "nullifies phase mixing (except at the forcing scales)".
- Schekochihin et al. 2016, eqs. 4.19–4.22, and Parker et al. 2016 (unsheared slab, δB = 0): checked in round 1. The claim now uses the wording I proposed then.
- Round-1 changes (a)–(e): all made. The scalar split is computed with matched halves on each half's own T_ps and on the pooled T_ps; "no resolved split (1.4σ)" and the 0.055 not excluded; the streaming-error scaling to about 0.10; the power; the stale numbers (+0.003 ± 0.022, −0.12 to +0.11/+0.13); and the run and folder name.
- I checked the scripts' arithmetic: the power formula Φ((1 − tσ − r)/σ), the Birge scaling, and the removal of the shared T_ps error.

For the PI: The update now states what the two windows allow. The M = 64 bound of 0.095 holds only on pooled scalar tails (about 0.22 scaled), and the case cannot yet tell the null from a departure of about 0.1. One stale sentence must be fixed: the Windows bullet's "at most 0.015" should be about 0.035. I also recommend noting that the scalar's own W₀(3)/W₀(0) does not split between halves.
