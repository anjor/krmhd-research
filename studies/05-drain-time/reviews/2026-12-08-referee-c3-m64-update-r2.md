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
