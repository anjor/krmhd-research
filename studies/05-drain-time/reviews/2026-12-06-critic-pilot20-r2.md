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

## Report

VERDICT: SUPPORTED
Round: 2
Tested: r = ⟨γ_scalar⟩/⟨γ_streaming⟩ at 64³, where ⟨γ_scalar⟩ = −ln S(3)/3 over ages 0–3 τ_A and ⟨γ_streaming⟩ = 0.5114 ± 0.0184. I tested it by routes A, A′ and B, each with a jackknife over blocks of 4 adjacent tails, for the 20 tails and for the 18 left after dropping t010 and t015. I also tested whether the routes agree and whether blocks of 4 are an adequate jackknife for each route.

Given: the 20 tail npz files in studies/05-drain-time/data/pilot/ and data/pilot2/; the forced run paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/P1_forced-s0dt_20261126_195653.npz; code/tail_sink.py (read only); runs/pilot-tails-n64-20/tail_sink.json and runs/pilot-tails-n64-18/tail_sink.json; runs/age_fit_blocks.json; acceptance.yaml; the round-1 record reviews/2026-12-06-critic-pilot20-r1.md.

Checks run (scripts in studies/05-drain-time/reviews/2026-12-06-critic-pilot20-r2/):
- check.py: my own implementation, with output in check.json.
  - D is computed two ways: acc_loss_eta/acc_sum_dt attributed to the interval midpoint, and the finite difference −dW0/dt.
  - Route B uses my own fit: S(θ) is integrated analytically and the fit starts from 4 initial points.
  - A model-free B-type estimate, −ln(ΣD(3)/ΣD(0+))/3.
  - Jackknife over blocks of 1–6 tails, plus blocks of 4 shifted by 1, 2 and 3 tails.
  - Paired block-4 jackknife differences between routes.
- forced.py: the W0 autocorrelation in the forced run, used to set the expected error of the mean over the 20 start times against the block jackknife. It also gives the route-B values with one block left out, for 18 tails with blocks shifted by 3.
- branch.py: route-B fits from 5 starting points on the subset where B jumped.

Evidence:

Q1. r by route, my values against the student's

| Tails | Route | My ⟨γ⟩ | My r | My block-4 se of ⟨γ⟩ | Student's r |
|---|---|---|---|---|---|
| 20 | A | 0.4862 | 0.951 ± 0.089 | 0.0420 | 0.945 ± 0.089 |
| 20 | A′ | 0.4915 | 0.961 ± 0.048 | 0.0136, then T_ps added in quadrature | 0.956 ± 0.048 |
| 20 | B | 0.4857 | 0.950 ± 0.080 | 0.0368 | 0.950 ± 0.080 |

- The finite-difference D gives the same A, 0.4863.
- The student's A and A′ sit 0.003 lower than mine. Their code assigns each interval's rate to the interval's closing sample, which biases D(3) slightly high. The effect on r is 0.006, against an error of 0.09, so it does not matter.
- Route B now reproduces exactly. The round-1 bias of +0.037 is gone.
- Paired block-4 differences in ⟨γ⟩:
  - B − A = −0.0005 ± 0.036
  - B − A′ = −0.006 ± 0.032
  - A′ − A = +0.005 ± 0.031
  - B − (model-free) = +0.003 ± 0.023
- So the routes agree. The agreement is partly built in, though: A and A′ use the same D_i(3), and B tracks ΣD(3)/ΣD(0+). The routes differ mainly in how they normalise S. The normalisations agree well, which is a real check of the ensemble identity on these starts:
  - ⟨D(0+)⟩/ε = 0.989
  - ⟨W0(0)⟩/(εT_ps) = 1.016
- The gate code is consistent with acceptance.yaml. It computes −ln S(3)/3, B integrates γ over 0–3, and it applies δ = 0.10 at 2σ.

Q2. Is a jackknife over blocks of 4 adequate?
- Route A′ (adequate). The se of ⟨γ⟩ is flat with block size: 0.0135, 0.0139, 0.0161, 0.0136 and 0.021 for blocks of 1 to 5, and 0.0135–0.015 for blocks of 4 shifted by 1–3 tails. The control variate removes the slow variation. Adding T_ps in quadrature is conservative, because T_ps and ΣW0(0) share that variation.
- Route A (adequate on the evidence, but the se is itself loose).
  - The se rises 0.029, 0.030, 0.038, 0.042 and 0.054 for blocks of 1 to 5, and is 0.037–0.040 for the shifted blocks of 4.
  - Forced-run W0 autocorrelation is 0.02, 0.23, 0.38, 0.08, 0.005 and −0.21 at lags of 5, 10, 15, 20, 30 and 40 τ_A. So the correlation dies out by about 20–30 τ_A.
  - The expected relative se of the mean W0 at the 20 start times, from that autocovariance cut off at 20–30 τ_A, is 0.078–0.083. The block-4 jackknife gives 0.092, at least as large.
  - Five blocks leave the se with 4 degrees of freedom, so it is uncertain by about ±35%. A nominal 2σ then covers about 88%, not 95% (t₄ = 2.78). The rise to 0.054 at blocks of 5 is within that noise. None of this moves r_A out of "inconclusive".
- Route B (adequate at 20 tails, fragile at 18).
  - At 20 tails the se is stable: 0.037–0.041 across block sizes and 0.034–0.041 across shifts.
  - At 18 tails it depends on where the blocks fall: 0.043 unshifted (the student's value), and 0.035, 0.0385 and 0.085 for shifts of 1, 2 and 3.
  - The cause is that the log-F fit has two almost equal minima once t055–t070 are dropped. One has γ starting at the g₀ = 0 bound, with ⟨γ⟩ = 0.5285 and cost 0.17175. The other has t_c at the upper bound of 50, with ⟨γ⟩ = 0.579, cost 0.16982 and an implied T_ps of 1.73.
  - The student's single starting point lands on the first. Their offset-3 se would then be about 0.047, so the reported numbers are not affected.
  - Even the first branch sits 0.03 above that subset's model-free value of 0.497. Route B's model carries a systematic that changes from subset to subset.
  - For the full 20 tails, g₀ sits at its bound of 0. The implied T_ps is 2.156, against 2.043 ± 0.06 measured (1.9σ) and against the data's own ΣW0/ΣD(0+) of 2.10. But the fitted ⟨γ⟩ matches the model-free value to 0.003.

Q3. Leaving out t010 and t015 (my values)

| Route | ⟨γ⟩ | r | Shift in r from 20 tails |
|---|---|---|---|
| A | 0.4803 | 0.939 ± 0.092 | −0.012 |
| A′ | 0.4916 | 0.961 ± 0.051 | 0.000 |
| B | 0.4839 | 0.946 ± 0.091 | −0.004 |

All three shifts are well inside the errors, so r does not change materially.

Not checked:
- ⟨γ_streaming⟩ = 0.5114 ± 0.0184 and T_ps = 2.043 ± 0.06; I took both as given.
- The figures tail_sink.pdf and tail_sink.png, which the questions did not cover.
- Dependence on time step and resolution.
- Whether 20 starts drawn from one 100 τ_A forced run, whose W std/mean is 0.233, capture its slowest variation. The negative autocorrelation at 40 τ_A suggests a quasi-period comparable to the run length, which a single run cannot settle.

Ignored: the "verdict" fields in both tail_sink.json files; the claims in the tail_sink.py docstring about what each route achieves.
