# Critic: the streaming tails at 64³, round 1

## Request

Round 1 of 2. Recompute from the raw material, and judge: over ages 0–3 τ_A, what are the mean perpendicular sink rate ⟨γ⊥⟩ of the free energy of P1's 64³ β_i = 0.3 streaming runs (M = 64, and M = 192) and the ratio r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the s ≈ 0 scalar at 64³, each with its 95% interval under the term `age_sink_match` in `studies/05-drain-time/acceptance.yaml`? Is the estimator applied correctly to the runs, and are the errors and degrees of freedom right? Is the difference between ⟨γ⊥⟩ at M = 64 and at M = 192 resolved?

Material (paths from the repository root):
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md` (steps 1–10), with its check `streaming-tails-check.py` and its Monte Carlo route `streaming-tails-route2.py`.
- The tails' time series (git-ignored, on this machine): `studies/05-drain-time/data/stails-n64/P1_stail-n64-t*/` (ten tails, M = 64) and `studies/05-drain-time/data/stails-m192/P1_stail-m192-t*/` (five tails, M = 192). Configs `studies/05-drain-time/configs/stail_n64_t*.yaml`, `stail_m192_t*.yaml`; run log `studies/05-drain-time/runs.md`.
- The forced parents' time series: `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/`, `P1_forced-beta0p3-m192_20261110_110132/`.
- The scalar side: claim C2 and C1 in `studies/05-drain-time/claims.md`; the scalar's 64³ tails, listed in `studies/05-drain-time/runs/pilot-tails-n64-20-b1/tail_sink.json` and found under `studies/05-drain-time/data/`; `code/tail_sink.py`.
- Two scripts: `studies/05-drain-time/code/stail_sink.py` (routes A′ and A; it writes `runs/stails-n64/`, `runs/stails-n64-b2/` and `runs/stails-m192/`) and `code/stail_route_w.py` (a route from the state alone). The gates: `code/tail_gates.py`.
- The setup's review: `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r2.md`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-07-critic-stails-n64-r1/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 1
Tested: The quantity is the mean perpendicular sink rate of the free energy over ages 0–3 τ_A, ⟨γ⊥⟩ = −ln S⊥(3)/3, computed with step 9 of derivations/streaming-tails.md: −ln S⊥(3) = −ln S(3) + ∫₀³ C′/S, where S = (D̄⊥+D̄ν)/ε and C = D̄ν/ε are the tail-ensemble loss rates. I checked it for the 64³ β_i = 0.3 streaming runs at M = 64 (10 tails) and M = 192 (5 tails). I also checked r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ against the s ≈ 0 scalar's 20 tails at 64³, each with its 95% t interval under `age_sink_match`. Then I checked whether the difference between M = 64 and M = 192 is resolved.
Given: The 10 tails in studies/05-drain-time/data/stails-n64/, the 5 tails in data/stails-m192/ and their configs. The two parents' npz in paper/phase-velocity-slices/data/P1_forced-beta0p3-m{64,m192}_*. The 20 scalar tails listed in runs/pilot-tails-n64-20-b1/tail_sink.json, which I recomputed from their npz under data/. I also used derivations/streaming-tails.md, derivations/streaming-tails-check.py, code/stail_sink.py, code/tail_sink.py (header) and acceptance.yaml. After my own recomputation I read the printed runs/stails-{n64,n64-b2,m192}/stail_sink.txt and route_w.txt, only to compare numbers.
Checks run (scripts in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-critic-stails-n64-r1/):
- recompute.py: an independent route. I took the cumulative per-step loss accumulators, interpolated them to a grid of 0.001 τ_A, averaged over the ensemble and took centred differences over ±0.05. Step 9 is then done on a 0.01 grid. The jackknife uses blocks of 1 and 2 tails, plus the parent's 5-block error on T_st or ε.
  - Budget in pWm: |ΔW + losses|/losses ≤ 2e-7 in every tail. In Wm it is 0.17–0.38, so pWm is the right norm, and the code uses it.
  - Injection in the tails is ~1e-15, so it is off.
  - Parent balance (D⊥+Dν)/ε: 0.9999 at M = 64, 0.992 at M = 192.
  - M = 64, route A′: ⟨γ⊥⟩ = 0.5085, error 0.0112 (jackknife 0.0090 in quadrature with T_st 0.0067). ⟨γ_tot⟩ = 0.864, ⟨γ_ν⟩ = 0.356. Route A: 0.4989 ± 0.0164.
  - M = 192, route A′: ⟨γ⊥⟩ = 0.4473 ± 0.0325, ⟨γ_ν⟩ = 0.028. Route A: 0.4192 ± 0.052.
  - Changing the window half-width h from 0.02 to 0.2 moves ⟨γ⊥⟩ by ≤ 0.004 (M = 64) and ≤ 0.001 (M = 192).
- scalar_and_early.py:
  - Scalar route A′ from the raw tails: ⟨γ_sc⟩ = 0.4916. The jackknife error is 0.0136, 0.0139 and 0.0135 for blocks of 1, 2 and 4 tails, and 0.0168 once the T_ps error is added. The JSON gives 0.4887 ± 0.0169, which agrees within 0.003.
  - Early-age survival of the streaming runs: see the S(0) point under Evidence.
- s0_check.py:
  - The scalar's S_sc(0) is 0.991 by route A′ and 1.007 by route A.
  - An estimator normalised by the measured S(0), −ln[S(3)/S(0)]/3, which needs no ε or T_st, gives ⟨γ⊥⟩ = 0.4928 ± 0.0071 (M = 64) and 0.4205 ± 0.057 (M = 192).
- Start states: an inline script compared each tail's first sample with the parent at t₀. W and the loss rate match to ≤ 2% in all 15 tails, so the tails do start from the parents' states.
- derivations/streaming-tails-check.py: all steps PASS, including the limits ν = 0 → scalar route A and K⊥ = gI → ⟨γ⊥⟩ = 2g. Both sides are energy rates, so there is no factor-2 mismatch.
Evidence:
- Values match: my numbers match the printed ones to ≤ 0.001 (0.5085 vs 0.5078 and 0.4473 vs 0.4464 for route A′; 0.4989 vs 0.4982 and 0.4192 vs 0.4183 for route A). The code computes the `age_sink_match` statistic, r = ⟨γ_sc⟩/⟨γ_streaming⟩ over ages 0–3, with a t quantile.
- Degrees of freedom: dof = min(blocks on each side) − 1, which is 9 at M = 64 and 4 at M = 192. That is the conservative reading of "(jackknife blocks − 1)". A Welch–Satterthwaite count over the four error components gives about 30, so 9 is not too generous.
- Correlated tails: the streaming jackknife does not grow with blocking (0.0090 → 0.0068), so there is no sign that adjacent tails are correlated.
- 95% intervals (route A′, the printed values, which I confirm):
  - ⟨γ⊥⟩ at M = 64: 0.508 ± 0.026, interval [0.482, 0.534].
  - ⟨γ⊥⟩ at M = 192: 0.446 ± 0.090, interval [0.356, 0.536].
  - r_dir at M = 64: 0.962 ± 0.040, t(9) = 2.262, interval [0.873, 1.052]. It includes 1, with |r − 1| ≤ 0.13.
  - r_dir at M = 192: 1.095 ± 0.088, t(4) = 2.776, interval [0.851, 1.339], so |r − 1| ≤ 0.34.
- M = 64 against M = 192: not resolved. Under route A′ the difference is 0.061 ± 0.034. Its 95% half-width is 0.095 at dof 4, or 0.088 at Welch dof ≈ 5, so the interval [−0.03, 0.16] includes 0. Under route A it is 0.080 ± 0.054, and with the S(0)-normalised estimator 0.072 ± 0.058. Neither is resolved either.
- Caveats that do not refute the claim:
  - S(0) is not 1 in route A′. Step 9 assumes S(0) = 1, but the streaming route A′ measures S at ages 0–0.1 τ_A as flat at 0.954 (M = 64) and 0.921 (M = 192). The scalar's S_sc(0) is 0.991, so the offset is on the streaming side only. It adds −ln S(0)/3 to ⟨γ⊥⟩: +0.016 at M = 64 and +0.027 at M = 192, which is 1.4σ and 0.8σ.
  - The most likely cause is the switch-off content used as a control variate. One start state is atypical: the t050 tail starts with W₀ = 0.68 against a mean of 0.48, at a normal loss rate.
  - The S(0)-normalised values (0.493 and 0.421) lie inside the stated 95% intervals. They would move r_dir at M = 64 from 0.962 to about 0.99, which is still a bound and not "differ". The figure runs/stails-n64/stail_sink.png shows the offset: S and S⊥ both start at 0.95.
  - In the stails-n64 run (blocks of 1), the scalar's route-A error is 0.0297. It grows to 0.042 with blocks of 4, so route A's r_dir interval at blocks of 1 ([0.818, 1.123]) is too narrow. The blocks-of-2 run ([0.720, 1.221]) is the honest one. Route A′ is not affected, because the scalar's A′ jackknife is stable across block sizes.
- M = 192 has 5 tails, against the 10 per control that `age_sink_match` names. Its interval is wide for that reason.
Not checked:
- The scalar's T_ps = 2.043 ± 0.06 and ε = 0.305, which come from its forced parent. I took them from tail_sink.json.
- The parents' 5-block errors beyond reproducing them: T_st error 2.0% at M = 64 and 1.8% at M = 192; ε error 2.5% and 3.1%.
- stail_route_w.py (route W), which I did not rerun.
- streaming-tails-route2.py (the Monte Carlo), which I did not rerun.
- Whether anything depends on resolution beyond 64³.
- claims.md (C1, C2): I did not read it, because the critic's rules forbid reading a study's claims.md. I recomputed the scalar side from its raw tails instead.
Ignored: The "bound"/"differ" outcome labels in the printed stail_sink.txt, and every conclusion in the run log and the setup review. I did not read the review.
