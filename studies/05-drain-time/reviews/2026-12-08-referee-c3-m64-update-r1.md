# Referee, round 1: C3's update of 8 December (2), the 20 M = 64 tails in two windows

## Request

Round 1 of 2. Judge claim C3 in `studies/05-drain-time/claims.md` as a journal referee would. Judge above all its update of 8 December (2), which the claim's Result line lists. It adds ten forcing-off tails from a 50 τ_A continuation of P1's 64³ β_i = 0.3, M = 64 run, and restates the M = 64 number and bound, the closure difference, and the bullets that rest on them. It also restates the prior-work bullet from the papers' full text. Does the evidence support each statement as written, given the setup, the regime and the literature? Is anything overstated, understated or missing? Is the reading of the two windows at M = 64 the one the evidence allows?

Material (paths from the repository root):
- The question: `studies/05-drain-time/QUESTION.md`; the pass rules: `studies/05-drain-time/acceptance.yaml` (term `age_sink_match`).
- The claim: `studies/05-drain-time/claims.md`, C3, and C1 and C2, on which it rests.
- The estimator: `studies/05-drain-time/derivations/streaming-tails.md`.
- The outputs:
  - `studies/05-drain-time/runs/stails-n64-20/` (`stail_sink.txt`, `stail_sink.json`, `stail_sink.png`, `route_w.txt`, `closure_diff.txt`);
  - `runs/stails-n64-20-b2/`, `-n64-20-ext/`, `runs/stails-n64x-10/`, `-n64-10p/`, `-n64x-10p/` (with `window_diff.txt`);
  - `runs/stails-n64/`, `-n64-b2/` (the first ten alone);
  - `runs/stails-m192-15/`, `-15-b3/`, `-15-ext/`, `runs/stails-m192x-10/`; `runs/stails-n128/`, `-n128-b2/`.
- The scripts: `studies/05-drain-time/code/stail_sink.py`, `stail_route_w.py`, `closure_diff.py`, `tail_gates.py`, `make_streaming_tail_configs.py`.
- The configs: `studies/05-drain-time/configs/fext_m64.yaml`, `stail_n64_t*.yaml`, `stail_n64x_t*.yaml`, `fext_m192.yaml`. The run log: `studies/05-drain-time/runs.md`.
- The prior work: Schekochihin et al. (2016, JPP 82, 905820212; arXiv:1508.05988), Parker et al. (2016, PoP 23, 070703; arXiv:1603.06968), Meyrand et al. (2019, PNAS 116, 1185; arXiv:1808.04284).
- The earlier reviews:
  - `studies/05-drain-time/reviews/2026-12-07-referee-streaming-tails-setup-r1.md` and `-r2.md`;
  - `reviews/2026-12-07-referee-c3-r1.md`;
  - `reviews/2026-12-08-referee-c3-update-r1.md` and `-r2.md`;
  - `reviews/2026-12-07-critic-stails-n64-r1.md`, `-n128-r1.md`, `reviews/2026-12-08-critic-closure-m192-r1.md`.

Return VERDICT: SUPPORTED, REFUTED or INCONCLUSIVE, with your reasons and any text changes you would require. You have 15 minutes.
