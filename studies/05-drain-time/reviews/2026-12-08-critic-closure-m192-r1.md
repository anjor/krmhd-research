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
