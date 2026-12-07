# Referee: the streaming-tail setup, round 2

## Request

Round 2 of 2. Before any run, judge the premise and the setup of a measurement in the study `studies/05-drain-time/`: forcing-off tails of P1's β_i = 0.3 streaming runs, meant to measure the perpendicular sink of the streaming free energy by age (time since injection), and to compare it with the s ≈ 0 passive scalar's at the same N, with no map from Hermite moment m to age. The quantity is r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ over ages 0–3 τ_A.

Round 1 is `reviews/2026-12-07-referee-streaming-tails-setup-r1.md`. What has changed since:
- `QUESTION.md`'s "Why it matters" was rewritten at the PI's check-in of 7 December (3). The question itself is unchanged. Claim C2's reading in `claims.md` was restated at the same check-in.
- r_dir is treated as an open quantity. The null is r_dir = 1, equal sinks at each age.
- A ν/M control is added: five forcing-off tails of P1's 64³ β_i = 0.3, M = 192 run. That run has the M = 64 run's flow seeds, η and forcing, and ν = 30√(1/6)√0.3 against 30√(1/2)√0.3. Configs `configs/stail_m192_t*.yaml`.
- The setup is otherwise as in round 1: ten tails at 64³, M = 64, and five at 128³, M = 64, each 4 τ_A, density forcing off and Alfvénic forcing on.

Questions:
1. With `QUESTION.md` as now written, is the premise sound? Is there a known result that fixes r_dir, in ideal KRMHD or in these runs?
2. What does the setup force? For each part (the model; the white-in-time density forcing; the two sinks and their shares of the loss; the start states; the comparison with the scalar tails; the estimator; the M = 192 control), say whether it fixes S⊥(a), or r_dir, whatever the turbulence does.
3. Does a comparison of the M = 64 and M = 192 tails at 64³ separate the hypercollisions' selection of the surviving free energy from the perpendicular physics? What would each outcome mean, and what can five tails at M = 192 resolve?
4. Does the estimator in `derivations/streaming-tails.md` measure what it says it measures in the real runs?
5. Would a measurement of r_dir be new?

Material (read what you need):
- `studies/05-drain-time/QUESTION.md`; `lab/known-results.md`; claim C2 in `studies/05-drain-time/claims.md`.
- Configs: `studies/05-drain-time/configs/stail_n64_t*.yaml`, `stail_n128_t*.yaml`, `stail_m192_t*.yaml`, written by `code/make_streaming_tail_configs.py` from `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`, `forced_beta0p3_n128.yaml` and `forced_beta0p3_m192.yaml`.
- The parent runs' time series: `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/`, `P1_forced-beta0p3-n128_20261018_184515/`, `P1_forced-beta0p3-m192_20261110_110132/`. The scalar controls' parents: `pilot2_tail_n64_t*.yaml` and `tail_n128_t*.yaml` name them.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`, `streaming-tails-check.py`, `streaming-tails-route2.py`.
- The scalar side: `studies/05-drain-time/configs/pilot2_tail_n64_t*.yaml`, `tail_n128_t*.yaml`; `code/tail_sink.py`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r2/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.
