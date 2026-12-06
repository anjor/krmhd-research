# Critic: the scalar's mean sink rate over ages 0–3 τ_A from 20 forcing-off tails at 64³, round 2 of 2

## Request

Round 2 of 2.

The same question as round 1 (`reviews/2026-12-06-critic-pilot20-r1.md`): r = ⟨γ_scalar⟩/⟨γ_streaming⟩ at 64³ from the twenty forcing-off tails, by routes A, A′ and B, with errors; whether the tails are independent enough for the jackknife used; whether leaving out t010 and t015 changes r.

What changed since round 1, in `code/tail_sink.py`:
- The tails are ordered by start time, and every route's jackknife is now over blocks of `--block` adjacent tails (4 here: 5 blocks of 20 τ_A).
- Route B now fits the model on a log scale to the ratio of sums ΣW₀,i(τ)/ΣW₀,i(0), over τ where that ratio exceeds 10⁻³, and reports the T_ps the fit implies.
- New outputs: `runs/pilot-tails-n64-20/tail_sink.json` (all 20) and `runs/pilot-tails-n64-18/tail_sink.json` (without t010, t015), from `code/tail_sink.py 64 0.30519 2.043 0.06 <out> --block 4 <run dirs>`.

Questions:
1. Are r and its error by each route now sound, and do the routes agree?
2. Is a jackknife over blocks of 4 tails adequate for each route?
3. Does leaving out t010 and t015 change r?

Raw material as in round 1: `studies/05-drain-time/data/pilot/P1_pilot-tail-n64-t*/`, `data/pilot2/P1_pilot2-tail-n64-t*/`, the configs, P1's s = 0 run `paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/`, `runs/age_fit_blocks.json`, `code/tail_sink.py`.

Put your scripts in `studies/05-drain-time/reviews/2026-12-06-critic-pilot20-r2/`.
