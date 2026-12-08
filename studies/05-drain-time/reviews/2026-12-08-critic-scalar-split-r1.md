# Critic, round 1: the 64³ scalar's tails in two halves of its forced run, and the M = 64 bound on r_dir

## Request

Round 1 of 2. Recompute from the raw material, and judge: at 64³, the s ≈ 0 scalar's 20 forcing-off tails start from states at t = 10, 15, …, 103 of one forced s = 0 run. What is the scalar's residence time T_ps = ⟨W₀⟩/⟨D⊥,₀⟩ of that run over t = 3–53 and over t = 53–103, with errors? What is the scalar's mean sink rate over ages 0–3 τ_A, ⟨γ_sc⟩ by route A′, for the ten tails starting at t = 10–55 and for the ten at t = 60–103, each normalised by its own half's T_ps, and both by the T_ps of the whole window? Do the two halves differ, and by how many standard errors? If the scalar's error is scaled by that difference, as a Birge ratio, what is the 95% interval of r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the 20 M = 64 streaming tails at 64³, under the term `age_sink_match` in `studies/05-drain-time/acceptance.yaml`? And if the true r_dir were 0.90, how often would that interval exclude 1?

Are the estimator, the errors, the treatment of the common T_ps error and the degrees of freedom right?

Material (paths from the repository root):
- The scalar's forced run: `paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/`; claim C1 in `studies/05-drain-time/claims.md`.
- The scalar's 20 tails: listed in `studies/05-drain-time/runs/pilot-tails-n64-20-b1/tail_sink.json`, under `studies/05-drain-time/data/pilot/` and `data/pilot2/` (git-ignored, on this machine).
- The scripts, in `studies/05-drain-time/code/`: `tail_sink.py` (routes A′ and A of the scalar), `tps_window.py` (T_ps over a window), `scalar_split.py` (the split, the scaled interval and the power), `block_tps.py`.
- Their outputs: `studies/05-drain-time/runs/scalar-n64-w1/`, `-w2/` (each half on its own T_ps), `-p1/`, `-p2/` (each half on the pooled T_ps), `runs/scalar-n64-split/scalar_split.txt`.
- The streaming side: `studies/05-drain-time/runs/stails-n64-20/` and `-20-b2/`, from `code/stail_sink.py`; the estimator, `studies/05-drain-time/derivations/streaming-tails.md`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-08-critic-scalar-split-r1/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.
