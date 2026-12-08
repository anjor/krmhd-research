# Critic: the closure dependence at 64³ (15 M = 192 tails), round 1

## Request

Round 1 of 2. Recompute from the raw material, and judge: at 64³, β_i = 0.3, over ages 0–3 τ_A, what is the mean perpendicular sink rate ⟨γ⊥⟩ of the streaming free energy from the 15 forcing-off tails of P1's M = 192 run? Five start from the run's own states at t = 20–60, and ten from the states at t = 70–115 of a 50 τ_A continuation of it. What is the difference Δ = ⟨γ⊥⟩(M = 64) − ⟨γ⊥⟩(M = 192) against the ten M = 64 tails, with its 95% interval? Does that interval exclude 0? Also, what is r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ at M = 192 against the s ≈ 0 scalar at 64³, with its 95% interval under the term `age_sink_match` in `studies/05-drain-time/acceptance.yaml`?

Are the estimator, the errors and the degrees of freedom right? Is the normalisation of the 15 tails right? Route A′ uses T_st = W̄/ε of the forced parent, and here the run's final 50 τ_A and the continuation's 50 τ_A are pooled. How much does the answer depend on that pooling?

Material (paths from the repository root):
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md` (steps 1–10), with its check `streaming-tails-check.py` and its Monte Carlo route `streaming-tails-route2.py`.
- The tails' time series (git-ignored, on this machine):
  - M = 192: `studies/05-drain-time/data/stails-m192/P1_stail-m192-t*/` (five) and `studies/05-drain-time/data/stails-m192x/P1_stail-m192x-t*/` (ten);
  - M = 64: `studies/05-drain-time/data/stails-n64/P1_stail-n64-t*/` (ten).
- Their configs: `studies/05-drain-time/configs/stail_m192_t*.yaml`, `stail_m192x_t*.yaml`, `stail_n64_t*.yaml`. The run log: `studies/05-drain-time/runs.md`.
- The forced parents' time series:
  - `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/`;
  - `paper/phase-velocity-slices/data/P1_forced-beta0p3-m192_20261110_110132/`;
  - the continuation, `studies/05-drain-time/data/fext-m192/P1_fext-m192_20261208_072810/`. Its config is `studies/05-drain-time/configs/fext_m192.yaml`, written by `code/make_streaming_tail_configs.py`. Its snapshots became start states through `code/tail_states_modal.py`.
- The scalar side:
  - claims C1 and C2 in `studies/05-drain-time/claims.md`;
  - the scalar's 64³ tails, listed in `studies/05-drain-time/runs/pilot-tails-n64-20-b1/tail_sink.json` (blocks of 1) and `runs/pilot-tails-n64-20/tail_sink.json` (blocks of 4), and found under `studies/05-drain-time/data/`;
  - `code/tail_sink.py`.
- The scripts, in `studies/05-drain-time/code/`:
  - `stail_sink.py` gives routes A′ and A. It wrote `runs/stails-m192-15/` (pooled T_st, blocks of 1), `runs/stails-m192-15-b3/` (blocks of 3), `runs/stails-m192-15-ext/` (the continuation's T_st alone) and `runs/stails-m192x-10/` (the ten new tails alone), and, for M = 64, `runs/stails-n64/` and `runs/stails-n64-b2/`.
  - `stail_route_w.py` is a route from the state alone; its output is `route_w.txt`.
  - `closure_diff.py` gives Δ; its output is `closure_diff.txt`.
- The gates: `code/tail_gates.py`, `lab/checks/gates.py` and `acceptance.yaml`.
- The setup's review: `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r2.md`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-08-critic-closure-m192-r1/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 1
Tested: The quantity is the mean perpendicular sink rate of the streaming free energy over ages 0–3 τ_A, ⟨γ⊥⟩ = −ln S⊥(3)/3 (steps 6–9), at 64³, β_i = 0.3. It comes from 15 forcing-off tails at M = 192 and 10 at M = 64, using route A′ (ε_eff = ΣW_i(0)/(n T_st)). I tested three things built on it. (1) Δ = ⟨γ⊥⟩(64) − ⟨γ⊥⟩(192), with a 95% t interval on min(blocks) − 1 dof: does it exclude 0? (2) r_dir = ⟨γ_sc⟩/⟨γ⊥⟩(192) against the s ≈ 0 scalar at 64³, with a 95% interval: does it exclude 1? (3) How much the answer depends on pooling T_st over the parent's last 50 τ_A and the continuation's 50 τ_A.
Given:
- the derivation `studies/05-drain-time/derivations/streaming-tails.md`
- the scripts `code/stail_sink.py`, `code/closure_diff.py` and `code/tail_sink.py` (I read them; I did not reuse them)
- the raw npz of all 25 tails in `data/stails-m192`, `data/stails-m192x` and `data/stails-n64`
- the 20 scalar tails listed in `runs/pilot-tails-n64-20-b1/tail_sink.json`
- the parents' npz: P1_forced-beta0p3-m192, P1_fext-m192 and P1_forced-beta0p3-m64
- `acceptance.yaml`
- the student's printouts in `runs/stails-*/stail_sink.txt` and `closure_diff.txt`, read only to compare against my numbers after I had computed them
Checks run: all scripts are in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-08-critic-closure-m192-r1/
- recompute.py is an independent route. It takes the rates from the cumulative loss integrals, using exact window means rather than closing-sample bins. It integrates step 8 directly (normalised by each ensemble's own age-0 loss, so free of ε) and step 9 with the A′ normalisation. It recomputes T_st, its block errors and W's correlation time from the parents, and runs the jackknife with blocks of 1, 2, 3 and 5.
  - Parents: the original run over t = 16–66 has T_st = 1.9325 ± 0.0355. The continuation over t = 66–116 has 1.8206 ± 0.0270. Pooled, it is 1.8782 ± 0.0279. The two windows differ by 0.112 ± 0.045, which is 2.5σ. W's correlation time is 1.6–3.0 τ_A.
  - Budget: |ΔW + loss| / loss ≤ 1.6e-7 in every sample interval of every tail.
  - Route A′ with the pooled T_st: ⟨γ⊥⟩(192) = 0.5018, with a jackknife error over single tails of 0.0195, or 0.0201 with the T_st error added. ⟨γ⊥⟩(64) = 0.5100 ± 0.0112. ⟨γ_ν⟩ is 0.029 at M = 192 and 0.354 at M = 64.
  - Δ = +0.0082 ± 0.0230. With dof 9 the 95% interval is [−0.044, +0.060]. The student has +0.0073 ± 0.0230, [−0.045, +0.059].
  - r_dir = 0.974 ± 0.052. With dof 14 the 95% interval is [0.864, 1.085]. The student has 0.976 ± 0.052, [0.866, 1.087].
- scalar.py recomputes the scalar's route A′ from its 20 raw tails, using T_ps = 2.043 ± 0.06 as given. ⟨γ_sc⟩ = 0.490–0.492 ± 0.017, against the json's 0.4887. The error is the same for blocks of 1, 2 and 4. The scalar's S(0) = 0.994. Normalised by its own age-0 loss, ⟨γ_sc⟩ = 0.488.
- binwidth.py varies the rate-window half-width (0.025, 0.05, 0.1) and the age grid (0.02, 0.1). Δ stays between +0.006 and +0.009, and ⟨γ⊥⟩(192) between 0.501 and 0.502.
- split.py runs a permutation test over all 3003 five-tail subsets of the 15, computes a matched per-tail T_st normalisation, and computes S at the first sample interval.
Evidence:
- **Derivation.** Step 9 is algebraically right. It follows from γ⊥ = −d ln S/dτ − γ_ν and γ_ν = −C′/S. The code's signs (lnS⊥ = ln S − ∫dC/S) match it.
- **Estimator and errors.** My route reproduces the student's ⟨γ⊥⟩ to within 0.002 at both M. The remaining gap comes from the closing-sample bin convention, which shifts each bin by about half a sample (0.007 τ_A); it is negligible.
- **Degrees of freedom.** min(blocks) − 1 = 9 for Δ is conservative; Welch–Satterthwaite gives about 21. The tails start 5 τ_A apart, which is 2–3 correlation times of W. Blocks of 3 raise the M = 192 error only from 0.020 to 0.023, but cut dof to 4. Then Δ's interval is [−0.060, +0.077] and r_dir's is [0.82, 1.13].
- **Dependence on the T_st pooling.** ⟨γ⊥⟩(192) depends on which T_st is used:

  | T_st used | ⟨γ⊥⟩(192) | Δ | r_dir |
  |---|---|---|---|
  | original window only | 0.492 | +0.018 | 0.993 |
  | pooled | 0.502 | +0.008 | 0.974 |
  | matched per tail (each tail its own window's T_st) | 0.505 | not computed | not computed |
  | continuation only | 0.512 | −0.002 | 0.954 |

  That is a spread of ±0.010, about half the statistical error. Every Δ interval contains 0 and every r_dir interval contains 1. The pooling choice moves the numbers but not the answer to either question.
- **Normalisation caveat.** Route A′ assumes S(0) = 1. The streaming tails give S(0) = 0.955–0.965 at the very first sample interval in both ensembles, so this is not a binning artefact; the scalar gives 0.994. Normalising each ensemble by its own age-0 loss instead (step 8 directly), ⟨γ⊥⟩(192) = 0.490 ± 0.031 and ⟨γ⊥⟩(64) = 0.494 ± 0.007. Then Δ = +0.0045 and r_dir ≈ 0.996. The conclusions do not change, but about 0.012 of ⟨γ⊥⟩ comes from this choice of normalisation.
- **Flag on the 5-versus-10 split.** At M = 192 the first five tails give ⟨γ⊥⟩ = 0.447 ± 0.033, and the ten continuation tails give 0.543 ± 0.016. The permutation p is 0.026 for route A′ and 0.051 for the self-normalised route. One tail, t030, drives most of it: alone it gives 0.26, with the largest W0. The ten alone give r_dir = 0.90, with an interval [0.81, 0.99] that excludes 1. The 15-tail jackknife treats the tails as exchangeable, which includes this spread. The pooled 15-tail result is therefore a mixture of two groups that differ at about 2.5σ, in the same direction as the T_st shift between the windows.
- **acceptance.yaml.** The term `age_sink_match` names the M = 64 streaming runs as the statistic. r_dir at M = 192 is therefore not that gate's statistic. Its interval follows the term's rule (95%, t quantile, blocks − 1), but it should not be read as a pass of `age_sink_match`.
Not checked:
- the scalar's T_ps = 2.043 ± 0.06, which I took as given
- route W (`stail_route_w.py`)
- the Monte Carlo and exact checks of the derivation, which I did not rerun
- how the start states were made (`tail_states_modal.py`)
- why the streaming S(0) falls 4% below 1
- dependence on the time step or the resolution
Ignored: the commit messages ("T_st 2.5 sigma below the parent's", which I recomputed independently, and "pass"); the "not resolved", "bound" and "differ" tags in `closure_diff.txt` and `stail_sink.txt`. I did not read claims C1 and C2 in `claims.md` or `reviews/2026-12-07-referee-streaming-tails-setup-r2.md`, because the critic may not read them.
