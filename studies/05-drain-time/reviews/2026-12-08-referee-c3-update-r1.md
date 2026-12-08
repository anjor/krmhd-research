# Referee: the update to C3 (15 M = 192 tails), round 1

## Request

Round 1 of 2. Judge claim C3 in `studies/05-drain-time/claims.md` as a journal referee would. Judge above all its update of 8 December, which the claim's Result line lists. It adds ten forcing-off tails from a 50 τ_A continuation of P1's 64³ β_i = 0.3, M = 192 run, and restates the M = 192 numbers and what C3 says about the closure. Does the evidence support each statement as written, given the setup, the regime and the literature? Is anything overstated, understated or missing? Is the reading of the closure dependence of ⟨γ⊥⟩ at 64³ the one the evidence allows?

Material (paths from the repository root):
- The question: `studies/05-drain-time/QUESTION.md`; the pass rules: `studies/05-drain-time/acceptance.yaml` (term `age_sink_match`).
- The claim: `studies/05-drain-time/claims.md`, C3, and C1 and C2, on which it rests.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`.
- The outputs:
  - `studies/05-drain-time/runs/stails-m192-15/` (`stail_sink.txt`, `stail_sink.json`, `stail_sink.png`, `route_w.txt`, `closure_diff.txt`);
  - `runs/stails-m192-15-b3/`, `-15-ext/` and `runs/stails-m192x-10/`;
  - `runs/stails-n64/`, `-n64-b2/` and `runs/stails-n128/`, `-n128-b2/`;
  - the five-tail M = 192 outputs, `runs/stails-m192/` and `-m192-b4/`.
- The scripts: `studies/05-drain-time/code/stail_sink.py`, `stail_route_w.py`, `closure_diff.py`, `tail_gates.py`, `make_streaming_tail_configs.py`.
- The configs: `studies/05-drain-time/configs/fext_m192.yaml`, `stail_m192_t*.yaml`, `stail_m192x_t*.yaml`, `stail_n64_t*.yaml`. The run log: `studies/05-drain-time/runs.md`.
- The earlier reviews:
  - `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r1.md` and `-r2.md`;
  - `reviews/2026-12-07-referee-c3-r1.md`;
  - `reviews/2026-12-07-critic-stails-n64-r1.md` and `-n128-r1.md`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons and any text changes you would require. You have 15 minutes.
