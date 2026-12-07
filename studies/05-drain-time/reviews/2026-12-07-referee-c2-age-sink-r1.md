# Referee: claim C2, the scalar's sink against the streaming moments' at each N (round 1 of 2)

## Request

Round 1 of 2. Judge claim C2 of the study `studies/05-drain-time/` as a journal referee would, before it can be called a result. The claim is as written in `studies/05-drain-time/claims.md`, section C2.

Questions:
1. Does the claim hold as stated, given the tails, the routes, the errors and the pass rule?
2. What does the setup force? For each part (the model, the passive scalar at s ≈ 0 and M = 2 against the streaming moments at M = 64, the forcing-off tails and the start states they are drawn from, the map from Hermite moment m to age θ on the streaming side, the averaging over ages 0–3 τ_A, the definition of r), say whether it fixes r, or its closeness to 1, whatever the turbulence does.
3. Is the regime the one the claim is about, at each N?
4. What do known results say r should be, and is the claim new against them?

Material (read what you need; the study's journal is not part of the request):
- The question and the pass rule: `studies/05-drain-time/QUESTION.md`, `studies/05-drain-time/acceptance.yaml` (term `age_sink_match`).
- The claim it rests on: C1 in `studies/05-drain-time/claims.md`.
- Tail configs: `studies/05-drain-time/configs/pilot2_tail_n64_t*.yaml`, `tail_n128_t*.yaml`, `tail_n256_t*.yaml`; controls `configs/control_s0_n128.yaml`, `control_s0_n256.yaml`.
- Raw tails (git-ignored, on this laptop): `studies/05-drain-time/data/pilot2/`, `data/tails-n128/`, `data/tails-n256/`; controls `data/controls/`.
- Analysis: `studies/05-drain-time/code/tail_sink.py` → `runs/pilot-tails-n64-20/`, `runs/tails-n128/`, `runs/tails-n256/` (and `-b1/`, `-b2/`); the streaming side `code/age_fit.py`, `code/age_fit_blocks.py` → `runs/age_fit.json`, `runs/age_fit_blocks.json`.
- The critic's records: `reviews/2026-12-06-critic-pilot20-r2.md`, `reviews/2026-12-07-critic-r-tails-r1.md`.
- The referee's earlier record on the age-resolved test's premise: `reviews/2026-12-05-referee-age-test-r1.md`.
- The lab's known results: `lab/known-results.md`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons. You have 15 minutes.
