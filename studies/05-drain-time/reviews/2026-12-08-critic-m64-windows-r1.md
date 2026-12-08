# Critic, round 1: r_dir at 64³ with M = 64 from 20 tails in two windows

## Request

Round 1 of 2. Recompute from the raw material, and judge: at 64³, β_i = 0.3, M = 64, over ages 0–3 τ_A, what are the mean perpendicular sink rate ⟨γ⊥⟩ of the streaming free energy and r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the s ≈ 0 scalar at 64³, from the 20 forcing-off tails of P1's M = 64 run, with r_dir's 95% interval under the term `age_sink_match` in `studies/05-drain-time/acceptance.yaml`? Ten tails start from the run's own states at t = 20–65, and ten from the states at t = 70–115 of a 50 τ_A continuation of it. Does that interval contain 1? What is the difference in ⟨γ⊥⟩ between the two windows' groups of ten, with its 95% interval, and does it exclude 0?

Are the estimator, the errors and the degrees of freedom right? Is the normalisation of the 20 tails right? Route A′ uses T_st = W̄/ε of the forced parent, and here the run's final 50 τ_A and the continuation's 50 τ_A are pooled. How much does the answer depend on that pooling, and on how the difference between windows is normalised?

Material (paths from the repository root):
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md` (steps 1–10), with its check `streaming-tails-check.py` and its Monte Carlo route `streaming-tails-route2.py`.
- The tails' time series (git-ignored, on this machine): `studies/05-drain-time/data/stails-n64/P1_stail-n64-t*/` (the first ten) and `studies/05-drain-time/data/stails-n64x/P1_stail-n64x-t*/` (the ten from the continuation).
- Their configs: `studies/05-drain-time/configs/stail_n64_t*.yaml`, `stail_n64x_t*.yaml`. The run log: `studies/05-drain-time/runs.md`.
- The forced parent's time series: `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/`, and the continuation, `studies/05-drain-time/data/fext-m64/P1_fext-m64_20261208_140123/`. Its config is `studies/05-drain-time/configs/fext_m64.yaml`, written by `code/make_streaming_tail_configs.py`. Its snapshots became start states through `code/tail_states_modal.py`.
- The scalar side:
  - claims C1 and C2 in `studies/05-drain-time/claims.md`;
  - the scalar's 64³ tails, listed in `studies/05-drain-time/runs/pilot-tails-n64-20-b1/tail_sink.json` (blocks of 1) and `runs/pilot-tails-n64-20/tail_sink.json` (blocks of 4), and found under `studies/05-drain-time/data/`;
  - `code/tail_sink.py`.
- The scripts, in `studies/05-drain-time/code/`:
  - `stail_sink.py` gives routes A′ and A. It wrote `runs/stails-n64-20/` (pooled T_st, blocks of 1), `runs/stails-n64-20-b2/` (blocks of 2), `runs/stails-n64-20-ext/` (the continuation's T_st alone), `runs/stails-n64x-10/` (the ten new tails on the continuation's T_st), and `runs/stails-n64-10p/`, `runs/stails-n64x-10p/` (each group of ten on the pooled T_st); the first ten on their own run's T_st are `runs/stails-n64/`.
  - `stail_route_w.py` is a route from the state alone; its output is `runs/stails-n64-20/route_w.txt`.
  - `closure_diff.py` gives the difference of two ensembles; its outputs here are `window_diff.txt` in `runs/stails-n64x-10/` and `runs/stails-n64x-10p/`.
- The gates: `code/tail_gates.py`, `lab/checks/gates.py` and `acceptance.yaml`.
- The setup's review: `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r2.md`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-08-critic-m64-windows-r1/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.

The call added the repository's absolute path after "paths from the repository root"; the request is otherwise as above.

## Report

VERDICT: SUPPORTED
Round: 1
Tested: The question was the mean perpendicular sink rate ⟨γ⊥⟩ over ages 0–3 τ_A of the β_i = 0.3, M = 64, 64³ streaming free energy, taken from 20 forcing-off tails (ten starting at t = 20–65 of P1's run and ten at t = 70–115 of its continuation). From it, r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the s ≈ 0 scalar's 64³ tails, with a 95% t interval on (blocks − 1) degrees of freedom as `age_sink_match` sets. I also tested the difference in ⟨γ⊥⟩ between the two groups of ten, and how the answer depends on pooling T_st and on how the tails are normalised.
Given: `studies/05-drain-time/derivations/streaming-tails.md`, `code/stail_sink.py`, `code/closure_diff.py`, `code/tail_sink.py` (header), `acceptance.yaml`. The raw npz time series of the 20 tails in `data/stails-n64/` and `data/stails-n64x/`, the forced parent `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/`, the continuation `data/fext-m64/P1_fext-m64_20261208_140123/`, and the 20 scalar tails named in `runs/pilot-tails-n64-20-b1/tail_sink.json`, loaded from `data/`. I used the existing `runs/stails-n64*/stail_sink.json` and `window_diff.txt` only to compare against afterwards.
Checks run: Two scripts in `studies/05-drain-time/reviews/2026-12-08-critic-m64-windows-r1/`.
- `recompute.py` is my own implementation. Each age-bin rate is the energy lost in the bin divided by the time the bin spans, from the acc_loss_eta and acc_loss_nu accumulators, rather than a mean of per-sample rates. The jackknife is my own leave-one-out code. ε and T_st are recomputed from the parents' final 50 τ_A. The scalar's route A′ is recomputed from its raw tails.
- `check2.py` compares each tail's W(0) with the parent's W at the start time, and repeats the jackknife with blocks of 2, 4 and 5.
- Parents: run window t = 16.0–66.0, T_st = 1.6026 ± 0.0322, ε = 0.3006 ± 0.0074. Continuation window t = 66–116, T_st = 1.6101 ± 0.0252, ε = 0.3183 ± 0.0059. Pooled: T_st = 1.6065 ± 0.0193, ε = 0.3094 ± 0.0054. These match the stored values.
- All 20 tails, route A′ with pooled T_st: ⟨γ⊥⟩ = 0.4972 ± 0.0077 (jackknife 0.0066, plus T_st's error /3). S(0) = 0.981, S(3) = 0.0767, and the collisional part is 0.359. Route A gives 0.4943 ± 0.0135.
- Scalar route A′: ⟨γ_sc⟩ = 0.4887 ± 0.0169. Its jackknife error is 0.0138 with blocks of 1 and 0.0137 with blocks of 4.
- r_dir (A′) = 0.9831 ± 0.0372. The 95% interval is 0.905–1.061 on 19 degrees of freedom, and 0.880–1.086 on 4.
- Window difference with pooled T_st: Δ = +0.0191.
- Window difference with each group on its own run's T_st: Δ = +0.0207 ± 0.0152, 95% −0.0137 to +0.0551.
- Window difference normalised by each group's own S(0), so neither T_st nor ε enters: Δ = +0.0018 ± 0.0161, 95% −0.035 to +0.038.
Evidence:
1. **The numbers reproduce.** My code reproduces the stored A′ result for the 20 tails to 6×10⁻⁵ (0.49717 against 0.49711), and r_dir, its error and its interval to three decimals. The interval contains 1. It still does on 4 degrees of freedom, which is the most cautious blocking.
2. **The estimator is right.** I re-derived step 9 independently: γ⊥ = −S′/S + C′/S, so ∫₀³γ⊥ = −ln S(3) + ∫C′/S when S(0) = 1. The code applies it with the correct sign. C falls with age, so the integral is negative and lowers γ⊥ from γ_tot = 0.856 to 0.497.
3. **The gate computes the named quantity.** The code computes the quantity `age_sink_match` names (mean rates over ages 0–3, t quantile, blocks − 1 degrees of freedom) and compares it with that limit.
4. **The degrees of freedom are justified.** I found no correlation between neighbouring tails. The streaming jackknife error with blocks of 1, 2, 4 and 5 is 0.0066, 0.0072, 0.0068 and 0.0070. The scalar's is the same with blocks of 1 and 4. So 19 degrees of freedom is defensible.
5. **The tails are normalised correctly.** Each tail's W(0) matches the parent's W at its start time to within about 2% (for example 0.4531 against 0.4519 at t = 20, and 0.5852 against 0.5852 at t = 90).
6. **Pooling T_st matters little for route A′.** Across pooled, run-only and continuation-only T_st, ⟨γ⊥⟩ for the 20 tails is 0.4972, 0.4980 and 0.4964, a spread of 0.0016 against an error of 0.0077.
   - Route A is more sensitive: 0.4943, 0.4846 and 0.5037, because ε differs by 6% between the two halves.
   - Bin width also moves the result: half-width 0.1 instead of 0.05 gives ⟨γ⊥⟩ = 0.5006. Bins of 0.05 on the scalar give ⟨γ_sc⟩ = 0.4864. In every case r_dir is between 0.976 and 0.983, and the interval contains 1.
7. **One correction to the errors: the pooled-T_st window difference double-counts T_st's error.** For `runs/stails-n64x-10p/window_diff.txt`, closure_diff.py adds both groups' errors in quadrature. Both groups were normalised by the same pooled T_st, so T_st's error is common to them and cancels in Δ. closure_diff's docstring assumes the two ensembles are independent, which is not true for this input. The printed error is 0.0139 and its interval −0.0120 to +0.0507. The correct error is the jackknife errors alone, 0.0126, with interval −0.0094 to +0.0477 on 9 degrees of freedom, or −0.0074 to +0.0457 on 18. The stored interval is about 10% too wide, which errs on the safe side, and the conclusion does not change: Δ does not exclude 0. The own-T_st version in `runs/stails-n64x-10/window_diff.txt` is correct as stored, because there the two T_st values are independent.
8. **The window difference comes almost entirely from normalisation.** In route A′ the tails' S(0) is 0.955 for t = 20–65 and 1.006 for t = 70–115. ln(1.006/0.955)/3 = 0.017 of the +0.019. Normalised by each group's own S(0), the difference is +0.002 ± 0.016. So the difference between windows is not resolved under any normalisation I tried.
9. **Dropping the S(0) = 1 assumption moves r_dir towards 1.** Using the measured S(0) moves ⟨γ⊥⟩ for the 20 tails to 0.4908 and r_dir to 0.996. The interval still contains 1.
Not checked:
- The scalar's T_ps = 2.043 ± 0.06. I took it from its tail_sink.json and did not recompute it from the scalar's forced run, for lack of time. Its error enters ⟨γ_sc⟩ as 0.0098.
- Route W (`stail_route_w.py`).
- The Monte Carlo and the exact checks of the derivation (`streaming-tails-check.py`, `streaming-tails-route2.py`).
- Whether the result depends on the time step or the resolution.
- The gate results of the individual tails.
Ignored: The request's framing of what the intervals show, and the outcomes printed in the existing `stail_sink.txt` and `window_diff.txt` files ("bound", "not resolved"). I used those files only to compare numbers after recomputing them myself.
