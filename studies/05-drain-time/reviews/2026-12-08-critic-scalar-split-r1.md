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

The call said the paths were from the repository root, "which is the current working directory's repository"; the request is otherwise as above.

## Report

VERDICT: SUPPORTED
Round: 1
Tested: For the 64³ s ≈ 0 forced run (P1_forced-s0dt_20261126_195653), I checked T_ps = ⟨W₀⟩/⟨D⊥,₀⟩ over t = 3–53 and t = 53–103, with block errors. For the 20 forcing-off tails I checked the route A′ mean sink rate over ages 0–3 τ_A, ⟨γ_sc⟩ = −ln(T_ps ΣD_i(3)/ΣW₀,i(0))/3. I did this for the ten tails starting at t = 10–55 and the ten starting at t = 60–103, first with each half's own T_ps and then with the pooled T_ps (2.043 ± 0.06). Then I checked the split between the two halves and its Birge ratio B = |Δ|/σ_Δ. With the scalar's error scaled by B, I checked the 95% t-interval of r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the 20 streaming tails at M = 64, and the probability that this interval excludes 1 if the true r_dir were 0.90.
Given: paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/*.npz; the 20 tail npz files under studies/05-drain-time/data/pilot/ and data/pilot2/; code/tail_sink.py, tps_window.py, scalar_split.py; runs/scalar-n64-{w1,w2,p1,p2}/tail_sink.json; runs/scalar-n64-split/scalar_split.txt; runs/stails-n64-20{,-b2}/stail_sink.json; derivations/streaming-tails.md; acceptance.yaml (age_sink_match); QUESTION.md.
Checks run (all in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-08-critic-scalar-split-r1/):
- tps_check.py: an independent T_ps, with ⟨W₀⟩ integrated by the trapezoid rule and ⟨D⟩ as accumulated loss over elapsed time, using 5, 8 and 10 blocks. t = 3–53: 1.938, block SE 0.043 / 0.034 / 0.036. t = 53–103: 2.133, SE 0.041 / 0.048 / 0.053. t = 3–103: 2.044, SE 0.042 / 0.042 / 0.043. tps_window.py gives the same: 1.9377 ± 0.0428 and 2.1333 ± 0.0412.
- Window sensitivity with tps_window.py: t = 8–53 gives 1.942 and t = 5–53 gives 1.939, so the spin-up from W₀(0) = 0 does not bias the first half. t = 10–55 gives 1.969 and t = 55–103 gives 2.136.
- forced_trend.py: the forced run is not stationary between the halves. Injection is 0.278 on t = 3–53 and 0.332 on t = 53–103, ⟨D⟩ is 0.274 and 0.325, and ⟨W₀⟩ is 0.53 and 0.69. The two T_ps values differ by about 3σ.
- split_check.py: route A′ recomputed from the raw tails. D(3) is a time-weighted accumulated loss over ages 2.9–3.1, where the code averages interval rates. Each tail's W₀(0) matches the forced run's W₀ at its start time to within 1.5%. Results:
  - Own T_ps: first half 0.5368 ± 0.0243, second half 0.4544 ± 0.0162. Δ = +0.0823 ± 0.0292, 2.82σ.
  - Pooled T_ps: 0.5191 ± 0.0232 and 0.4689 ± 0.0148 (jackknife only, the common T_ps term removed). Δ = +0.0502 ± 0.0275, 1.82σ; with blocks of 2 tails, 2.07σ.
  - All 20 tails: 0.4887 ± 0.0169, r_dir = 0.983.
  - Lag-1 autocorrelations across tails: −0.04 for the per-tail S(3), 0.11 for W₀(0), 0.12 for D(3). Tails 5 τ_A apart show no serial correlation, so the block-1 jackknife is not understating the within-half errors.
  - Scaled intervals at dof 19: [0.780, 1.186] with B = 2.82 and [0.849, 1.117] with B = 1.82. At dof 4: [0.714, 1.252] and [0.805, 1.161].
- route_a_local.py: an independent route sharing nothing with A′. It is route A with each tail's own injection rate from the forced run over the window before its start, so no T_ps and no W₀(0) enter. The split comes out +0.110 to +0.120, at 2.3–2.8σ depending on the window. The 20-tail ⟨γ_sc⟩ comes out 0.469–0.482.
- power_mc.py: Monte Carlo power at true r = 0.90, sampling both sides and recomputing each interval from its own r. P(the interval excludes 1) is 0.729 as measured, 0.304 with B = 1.82 and 0.147 with B = 2.82, all at dof 19; at dof 4 it is 0.48, 0.12 and 0.04. scalar_split.py prints 0.72, 0.30 and 0.14 at dof 19 and 0.45, 0.11 and 0.04 at dof 4. Its closed form, Φ((1 − tσ − 0.9)/σ) with σ held fixed, is adequate, because σ_r barely depends on r when the error of γ (a logarithm) is fixed in absolute terms.
Evidence: Every requested number reproduces to the last printed digit, by routes that differ from the code's. On your four questions:
- The estimator is right. Route A′ is ratio-of-sums, and the per-half T_ps is computed over the same intervals as ⟨D⟩. Normalising each half by its own T_ps is the consistent choice, because the forced run changes between the halves in injection and in T_ps. The route-A check with local injection finds the same split (2.3–2.8σ), so the split is real. The 2.8σ own-T_ps Birge ratio is the better-supported one; the pooled 1.8σ understates it.
- The errors are right: there is no serial correlation across tails, and blocks of 2 change little.
- The common T_ps error is removed correctly in the pooled split, since the T_ps term cancels exactly in Δ. In the scaled interval, though, the whole 20-tail error (0.0169) is multiplied by B, including the common T_ps part (0.0098 in γ), which the split cannot test. This choice is conservative. Scaling only the jackknife part (0.0137) gives:

  | Birge ratio | Scalar error | r_dir error | 95% interval | Power at r = 0.90 |
  |---|---|---|---|---|
  | B = 1.82 (pooled) | 0.0269 | 0.056 | [0.865, 1.101] | 0.38 |
  | B = 2.82 (own) | 0.0399 | 0.082 | [0.812, 1.155] | 0.20 |

  The quoted values are 0.30 and 0.14.
- There is a small inconsistency in the central value. The B = 2.82 case keeps the pooled ⟨γ_sc⟩ = 0.4887 (r = 0.983), while the two own-T_ps halves average 0.4956 (r = 0.997). The shift of 0.014 is far inside the interval.
- On the degrees of freedom, dof 19 follows the letter of age_sink_match (20 jackknife blocks − 1). However, the scaled error rests on a B estimated from one degree of freedom, so the t(19) interval understates the uncertainty of the scaled error. The dof-4 rows bracket this.
None of these changes the reading: the scaled interval contains both 0.90 and 1, and the power at r = 0.90 stays below 0.4 under every variant.
Not checked: the streaming side's ⟨γ⊥⟩ = 0.4971 ± 0.0077 and the stail_sink.py derivation, which I took as given; and whether γ⊥ is the "γ_streaming" that age_sink_match means. QUESTION.md asks about the perpendicular cascade, so γ⊥ looks like the like-for-like quantity, but I did not adjudicate that. I also did not check the ±0.06 on the pooled T_ps; my 5–10 block SE is 0.042–0.043, so 0.06 is on the conservative side.
Ignored: the conclusions in C1. The request pointed me to claims.md, so I saw lines 3–7 (C1's values and its note on the halves) and set them aside. Also ignored: the "verdict" and "outcome" fields in the tail_sink.json and stail_sink.json files, and the printed readings in scalar_split.txt, which I recomputed rather than trusted.
