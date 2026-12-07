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
