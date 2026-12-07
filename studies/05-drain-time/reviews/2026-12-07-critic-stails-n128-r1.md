# Critic: the streaming tails at 128³, round 1

## Request

Round 1 of 2. Recompute from the raw material, and judge: over ages 0–3 τ_A, what are the mean perpendicular sink rate ⟨γ⊥⟩ of the free energy of P1's 128³ β_i = 0.3, M = 64 streaming run and the ratio r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the s ≈ 0 scalar at 128³, with the 95% interval under the term `age_sink_match` in `studies/05-drain-time/acceptance.yaml`? Is the estimator applied correctly to these runs, and are the errors and degrees of freedom right? How does the measured survival at age 0, S(0), bear on the number?

Material (paths from the repository root):
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md` (steps 1–10), with `streaming-tails-check.py` and `streaming-tails-route2.py`.
- The tails' time series (git-ignored, on this machine): `studies/05-drain-time/data/stails-n128/P1_stail-n128-t*/` (five tails). Configs `studies/05-drain-time/configs/stail_n128_t*.yaml`; run log `studies/05-drain-time/runs.md`.
- The forced parent's time series: `paper/phase-velocity-slices/data/P1_forced-beta0p3-n128_20261018_184515/`.
- The scalar side: the scalar's ten 128³ tails, listed in `studies/05-drain-time/runs/tails-n128/tail_sink.json` and found under `studies/05-drain-time/data/tails-n128/`; their parent `studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703/`; `code/tail_sink.py`.
- Two scripts: `studies/05-drain-time/code/stail_sink.py` (routes A′ and A; it writes `runs/stails-n128/` and `runs/stails-n128-b2/`) and `code/stail_route_w.py` (a route from the state alone). The gates: `code/tail_gates.py`.
- The same review at 64³: `studies/05-drain-time/reviews/2026-12-07-critic-stails-n64-r1.md`. The setup's review: `reviews/2026-12-07-referee-streaming-tails-setup-r2.md`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-07-critic-stails-n128-r1/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 1
Tested: The quantity is the mean perpendicular sink rate of the free energy over ages 0–3 τ_A, ⟨γ⊥⟩ = −ln S⊥(3)/3 from step 9, for the five 128³ β_i = 0.3, M = 64 forcing-off tails. Also tested: r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the s ≈ 0 scalar's ten 128³ tails, with its 95% interval (t quantile, blocks − 1 degrees of freedom) as `age_sink_match` sets out. Three further questions: whether step 9 is coded right, whether the jackknife errors and degrees of freedom are right, and what the measured S(0) ≠ 1 does to the number.
Given: The derivation `studies/05-drain-time/derivations/streaming-tails.md` and `studies/05-drain-time/acceptance.yaml` (age_sink_match). The scripts `code/stail_sink.py` and the header of `code/tail_sink.py`. The raw npz time series of the five tails in `studies/05-drain-time/data/stails-n128/P1_stail-n128-t0{20..60}_*/`, the forced parent `paper/phase-velocity-slices/data/P1_forced-beta0p3-n128_20261018_184515/P1_forced-beta0p3-n128_20261018_184515.npz`, and the ten scalar tails under `data/tails-n128/`. I took T_ps and its error from `runs/tails-n128/tail_sink.json` without checking them. I read the config `configs/stail_n128_t020.yaml`, and read `runs/stails-n128*/stail_sink.txt` only for the numbers under test.
Checks run (scripts in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-critic-stails-n128-r1/):
- `recompute.py`. My own loader and age grid. It computes ⟨γ⊥⟩ in two ways: by step 9, and by step 8 integrated directly, ∫γ⊥ = −∫dD̄⊥/(D̄⊥+D̄_ν). Step 8 does not use ε and so takes S(0) from the data. It also gives leave-one-tail-out jackknife errors, per-tail values and the parent's ε and T_st by window.
  - Parent (final 50 τ_A = t 16–66): ε = 0.3025, T_st = 1.833. All five tail starts (t = 20–60) lie inside this window.
  - Step 9, route A′: 0.3873, 0.3845 and 0.3825 with smoothing of 0, ±0.05 and ±0.1 τ_A. Jackknife 0.0089, or 0.0097 with T_st's error added.
  - Step 9, route A: 0.3958, 0.3930 and 0.3910. Jackknife 0.024.
  - S(0) = 1.082 (A′) and 1.055 (A). S(3) is about 0.087.
  - Step 8: 0.4108 ± 0.021. This equals step 9 + ln S(0)/3 to four decimals.
  - Per tail, A′ step 9: 0.374, 0.399, 0.368, 0.412, 0.396. Per-tail S(0) against its own W0: 1.005, 1.210, 1.280, 0.855, 1.074.
  - Budget: |W error|/W loss ≤ 7.8e-8 in every tail, and the drop in W equals the summed losses.
- `scalar.py`. Scalar route A′ ⟨γ_sc⟩ = 0.3943 from the raw tails. Jackknife error with blocks of 1, 2 and 5 tails, r_dir, and the interval.
  - Block 1: error 0.0248, r = 1.026 ± 0.069, dof 4, 95% interval 0.833–1.218.
  - Block 2: error 0.0322, interval 0.783–1.268.
  - Lag-1 correlation of the scalar's per-tail S(3), at 5 τ_A spacing: 0.39.
- `s0_check.py`. Compares each tail's first loss rate with the parent's loss rate at the same instant.
  - t0 = 20: tail 1.178ε, parent 1.146–1.171ε.
  - t0 = 30: 1.230 against 1.225–1.229.
  - t0 = 40: 1.165 against 1.155–1.176.
  - t0 = 50: 0.804 against 0.806–0.816.
  - t0 = 60: 0.897 against 0.892–0.900.
  - The parent's D/ε has std 0.17 over its window, and its ⟨D⟩/ε = 0.986.
- `scalar_s0.py`. The scalar's own S(0) under its A′ normalisation is 1.022. Normalised by its S(0), ⟨γ_sc⟩ = 0.4015, which gives a like-for-like r = 0.977 against the streaming step-8 value of 0.4108.
Evidence:
- **The number reproduces.** From the raw accumulators I get ⟨γ⊥⟩ = 0.3845 ± 0.0094 (route A′) and 0.3930 ± 0.026 (route A). I get r_dir = 1.026 ± 0.069, 95% interval 0.833–1.218, which contains 1 and sets a bound |r − 1| ≤ 0.218 (route A: 1.006, 0.736–1.276). All of these match the student's to the printed digits. The step-9 integral has the right sign: γ_tot = γ⊥ + γ_ν = 0.3845 + 0.4203 = 0.8047. C(0)/S(0) = 0.377 matches the parent's hypercollision share. The bin width moves ⟨γ⊥⟩ by at most 0.003.
- **Errors and degrees of freedom.**
  - The streaming jackknife over 5 single-tail blocks reproduces. The tails are 10 τ_A apart and T_st ≈ 1.8 τ_A, so they are effectively independent, and the per-tail values show no trend.
  - dof = min(5, 10) − 1 = 4 is conservative. The scalar dominates the variance of r (relative error 6.3% against 2.4%), so a Welch–Satterthwaite count would be larger.
  - One weak point is on the scalar side. Its block-1 error assumes tails 5 τ_A apart are independent, but the lag-1 correlation is 0.39, and `tail_sink.py`'s own header advises blocks spanning ≥ 20 τ_A. Blocks of 2 give 0.783–1.268 (bound 0.269). That is the more defensible interval to quote alongside 0.218.
- **S(0).**
  - Step 9 fixes S(0) = 1 from the forced balance, but the data give 1.082 (A′) and 1.055 (A).
  - This is not a restart artefact: each tail's first loss rate matches the parent's at the same instant to within 1–3%. It is the sampling of five states whose D/ε spans 0.80–1.23. The per-state scatter is about 0.17, so the standard error of the 5-tail mean is about 0.075 and the 8% excess is about 1.1 standard errors.
  - Normalising by the measured S(0) instead, which is step 8, raises ⟨γ⊥⟩ by ln S(0)/3: +0.026 (A′) or +0.018 (A), giving 0.411 ± 0.021. The A′ shift is 2.8 times A′'s quoted error, but only 1.2 times step 8's own error, so the two estimators do not conflict. A′ is the lower-variance one, because W0 is a better control variate than the one-sample D(0+).
  - The like-for-like S(0)-normalised ratio is r = 0.977; against the A′ scalar it is 0.960 (95% 0.744–1.175). Under every choice I tried (A or A′, either normalisation, scalar blocks of 1 or 2), the interval contains 1 and the bound lies between 0.22 and 0.30.
  - The S(0) offset does show in the age-by-age profile. S⊥(a) starts at 1.082, not 1, so the printed S⊥(0.5)/S_sc(0.5) = 0.994/0.923 = 1.077 is almost all offset. Normalised, it is 0.919/0.923 ≈ 1.00. The profile should be normalised by S(0) or carry a caveat.
Not checked:
- Steps 1–7 of the derivation and its Monte Carlo checks: taken as given and not re-run.
- Whether GANDALF's density forcing is white in time, which step 4 relies on: this is in GANDALF source, which I did not read.
- The scalar's T_ps and its error: taken from its tail_sink.json.
- `stail_route_w.py`, the gates in `tail_gates.py`, and dependence on time step or resolution: not checked in the time available.
Ignored: The outcome labels in the printed summaries `runs/stails-n128*/stail_sink.txt` and `route_w.txt` ("bound 0.218", route W's r_dir). The commit message "gates pass; r_dir by two routes". The note in `stail_sink.py`'s docstring that r_dir is an open quantity.
