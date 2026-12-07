# Referee: the setup of the forcing-off tails of the streaming runs (round 1 of 2)

## Request

Round 1 of 2. Before any run, judge the premise and the setup of a measurement in the study `studies/05-drain-time/`: forcing-off tails of P1's β_i = 0.3, M = 64 streaming runs at 64³ and 128³, meant to measure the perpendicular sink of the streaming free energy by age (time since injection) and compare it with the s ≈ 0 passive scalar's at the same N, with no map from Hermite moment m to age.

Questions:
1. `QUESTION.md` says that in ideal KRMHD the perpendicular sink of the streaming free energy equals the non-streaming scalar's at each age. Does it? Consider the slice decomposition in `lab/known-results.md` (each slice carried by the E×B flow and streaming along the perturbed field at s·u·v_A), and Schekochihin et al. (2009, ApJS 182, 310), §6.3.
2. What does the setup force? For each part (the model; the white-in-time density forcing; the two sinks, the hyper-resistivity and the hypercollisions, and the share of the loss each takes; the start states; the comparison with the scalar tails; the estimator), say whether it fixes the perpendicular survival S⊥(a), or its ratio to the scalar's survival S_sc(a), whatever the turbulence does.
3. Does the estimator in `derivations/streaming-tails.md` measure what it says it measures, in the real runs as well as in its toy checks?
4. What do known results say the ratio r_dir = ⟨γ_sc⟩/⟨γ⊥⟩ over ages 0–3 τ_A should be, and would a measurement of it be new?

Material (read what you need):
- `studies/05-drain-time/QUESTION.md`; `lab/known-results.md`.
- Configs: `studies/05-drain-time/configs/stail_n64_t*.yaml`, `stail_n128_t*.yaml`, written by `code/make_streaming_tail_configs.py` from `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml` and `forced_beta0p3_n128.yaml`. The parent runs' time series: `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/`, `P1_forced-beta0p3-n128_20261018_184515/`.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`, `streaming-tails-check.py`, `streaming-tails-route2.py`.
- The scalar side: `studies/05-drain-time/configs/pilot2_tail_n64_t*.yaml`, `tail_n128_t*.yaml`; `code/tail_sink.py`; claim C2 in `studies/05-drain-time/claims.md`; `reviews/2026-12-07-referee-c2-age-sink-r1.md`.
- P1's age model: `paper/phase-velocity-slices/analysis/h1_age_model.py`.

Write any scripts you need to `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r1/`. Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.
