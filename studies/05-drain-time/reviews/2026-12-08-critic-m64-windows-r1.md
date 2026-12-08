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
