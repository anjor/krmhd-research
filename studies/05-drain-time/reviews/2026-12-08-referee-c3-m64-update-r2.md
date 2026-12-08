# Referee, round 2: C3's update of 8 December (2), the 20 M = 64 tails in two windows

## Request

Round 2 of 2. Judge claim C3 in `studies/05-drain-time/claims.md` as a journal referee would, above all its update of 8 December (2), which the claim's Result line lists. The question is the same as in round 1 (`studies/05-drain-time/reviews/2026-12-08-referee-c3-m64-update-r1.md`, which holds the round 1 report): does the evidence support each statement as written, given the setup, the regime and the literature? Is anything overstated, understated or missing? Is the reading of the two windows at M = 64 the one the evidence allows?

What changed since round 1:
- The scalar's tails are split by the halves of the scalar's forced run, each half on its own T_ps and on the pooled T_ps, and by route A; the M = 64 bound is stated with the scalar's error scaled by that split as well as as measured, in the statement and in the bullets. New scripts: `studies/05-drain-time/code/tps_window.py`, `code/scalar_split.py`; outputs `runs/scalar-n64-w1/`, `-w2/`, `-p1/`, `-p2/`, `runs/scalar-n64-split/scalar_split.txt`.
- The power bullet gives the chance that the interval would exclude 1 for a true r_dir of 0.90 and 0.93.
- The streaming windows' bullet says "no resolved split (1.4σ)", what is not excluded, and what scaling the streaming error would do; the pooled-T_st window difference is corrected for the common T_st error (`code/closure_diff.py --shared-parent`), and its S(0) origin is given (critic, `reviews/2026-12-08-critic-m64-windows-r1.md`).
- The two stale numbers are fixed, the run's folder name is given, and the prior-work bullet says the 2016 papers have straight field lines, gives Schekochihin et al.'s eqs. 4.19–4.22 as you put them, and adds Meyrand et al.'s "except at the forcing scales".

Material: as in round 1 (the record above lists it), with the new scripts and outputs above. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons and any text changes you would require. You have 15 minutes.
