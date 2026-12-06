# Critic: the scalar's mean sink rate over ages 0–3 τ_A from 20 forcing-off tails at 64³, round 1 of 2

## Request

Round 1 of 2.

Twenty forcing-off tails were run at 64³ from twenty states (t = 10, 15, …, 100 and 103 τ_A) of a passive-scalar control (s ≈ 0, M = 2): at each state the density (g₀) forcing is switched off, the Alfvénic forcing continues, and g₀ decays for 15 τ_A. The quantity is r = ⟨γ_scalar⟩/⟨γ_streaming⟩, the ratio of the scalar's mean sink rate over ages 0–3 τ_A, ⟨γ_scalar⟩ = −ln S(3)/3, to the streaming moments' over the same ages (0.5114 ± 0.0184, `runs/age_fit_blocks.json`).

Questions:
1. What is r, with its error, from the twenty tails by each of the study's three routes: A, S(3) = ⟨D⊥,₀(3)⟩/ε; A′, S(3) = T_ps ΣD_i(3)/ΣW₀,i(0); B, a fit of γ(ϑ) = g₀ + (g₁ − g₀)(1 − e^(−ϑ/ϑ_c)) to the tail mean of W₀(τ)/W₀(0)? Do the routes agree?
2. Are the tails independent enough for a jackknife over single tails? Adjacent start states lie 5 τ_A apart.
3. Two tails (t010, t015) fail the E_A balance limit of 0.05 over their 15 τ_A (0.054, 0.059). Does leaving them out change r?

Raw material:
- Tail runs (raw, git-ignored): `studies/05-drain-time/data/pilot/P1_pilot-tail-n64-t*/` (5 tails) and `studies/05-drain-time/data/pilot2/P1_pilot2-tail-n64-t*/` (15 tails); each holds `<run>.npz` (time series under `ts__*`: `t`, `pWm`, `acc_loss_eta`, `acc_sum_dt`, …) and `<run>.json`.
- Configs: `studies/05-drain-time/configs/pilot_tail_n64_t*.yaml`, `pilot2_tail_n64_t*.yaml`; start states from `code/tail_states.py` and `code/pilot2.py`, out of P1's s = 0 run `paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/` (ε = 0.30519, T_ps = 2.043 ± 0.06 as used).
- The study's scripts and outputs: `code/tail_sink.py`, `code/pair_jackknife.py`; `runs/pilot-tails-n64-20/tail_sink.json`, `runs/pilot-tails-n64-18/tail_sink.json`.
- A round-1 critic record on the first five tails: `reviews/2026-12-06-critic-pilot-tails-r1.md`.

Put your scripts in `studies/05-drain-time/reviews/2026-12-06-critic-pilot20-r1/`.

## Report

VERDICT: REFUTED
Round: 1
Tested: The test statistic is r = ⟨γ_scalar⟩/⟨γ_streaming⟩ at 64³, with ⟨γ_streaming⟩ = 0.5114 ± 0.0184 over ages 0–3 τ_A. I computed it from the 20 forcing-off tails by routes A, A′ and B, each with a jackknife error over single tails. I also tested three further points: whether the tails are independent enough for that jackknife, whether the routes agree, and whether dropping t010 and t015 changes r. What the checks contradict is narrow. The single-tail error on route A is too small. Route B also sits above route A by more than a paired error allows. All the central values reproduce exactly.

Given:
- The 20 tail npz files under studies/05-drain-time/data/pilot/ and data/pilot2/.
- The configs configs/pilot_tail_n64_t*.yaml and configs/pilot2_tail_n64_t*.yaml.
- The forced run paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/*.npz.
- runs/age_fit_blocks.json, code/tail_sink.py and code/pair_jackknife.py (read only), runs/pilot-tails-n64-20/tail_sink.json and runs/pilot-tails-n64-18/tail_sink.json.

Checks run (scripts in studies/05-drain-time/reviews/2026-12-06-critic-pilot20-r1/):
- recompute.py is my own implementation. It gets the loss rate two ways: acc_loss_eta/acc_sum_dt, and the finite difference −dW0/dt. It uses averaging half-windows of 0.05, 0.1 and 0.25 τ_A, and its own route-B fit, which integrates γ analytically and starts from several initial points.
- indep.py covers four things:
  - ε, T_ps and the W0 autocorrelation from the forced run;
  - lag correlations between adjacent tails;
  - a jackknife over blocks of 1–5 adjacent tails, and a bootstrap;
  - paired jackknife differences between routes, the 18-tail case, and how well the route-B fit matches the data.
- extra.py covers the initial slope, the model-free B-type estimate, B's leave-two-out spread, and how much A moves with ε.

Diagnostic checks:
- W0 equals W0(0) − ∫D to within 2e-6 in every tail.
- There is no ν loss or g injection on m=0.
- The forced run gives ⟨inj_g⟩ = 0.30521 over t > 5. ⟨W0⟩/ε = 2.042 over t > 10. These match the ε = 0.30519 and T_ps = 2.043 that were used.

Evidence:

Q1. r by route, 20 tails. The student's figures are given first. When I use their closing-sample time attribution I reproduce them to all digits.

| Route | ⟨γ⟩ | r | My midpoint attribution | Finite-difference D |
|---|---|---|---|---|
| A | 0.4834 ± 0.0297 | 0.945 ± 0.067 | r = 0.951 | r = 0.951 |
| A′ | 0.4887 ± 0.0169 | 0.956 ± 0.048 | r = 0.961 | not run |
| B | 0.5236 ± 0.0309 | 1.024 ± 0.071 | r = 1.024 | not run |

- The averaging window moves r by at most 0.005, well inside the errors.
- A and A′ agree: paired jackknife difference −0.005 ± 0.020 in ⟨γ⟩.
- B does not agree cleanly with A: B − A = +0.037 ± 0.014 by paired jackknife, about 2.8σ. B − A′ = +0.032 ± 0.023, about 1.4σ.
- The reason B is high:
  - B averages the per-tail ratio W0_i(τ)/W0_i(0), which gives tails with little content at switch-off more weight. The same weighting without the model gives ⟨γ⟩ = 0.5095, against 0.490 for the ratio of sums.
  - The 3-parameter model forces S(0)=1. Its implied T_ps = ∫S is 1.904, against 2.043 measured. Its initial slope is 0.525, against 0.505 in the data.
  - Fitting the same model in log F gives ⟨γ⟩ = 0.503, against 0.524 for the linear fit.
  - So B carries a systematic of about +0.02 to +0.035 in ⟨γ⟩, from the model and the weighting. That is comparable to its quoted error.

Q2. Independence of the tails.
- Route A′: a single-tail jackknife is adequate. Its ratio residual D − RW has lag-1 correlation +0.02 and lag-2 −0.01. The block-jackknife se stays flat: 0.0135, 0.0139, 0.0161 and 0.0136 for blocks of 1, 2, 3 and 4. Only blocks of 5 give 0.021, and that is a noisy estimate from 4 blocks. The bootstrap se is 0.013.
- Route A: a single-tail jackknife is not adequate. W0(0) carries a slow variation of the forced run:
  - The first eight tails (t010–t045) all have W0(0)/(εT_ps) between 0.73 and 0.89. The later ones average about 1.18.
  - The lag-2 (10 τ_A) correlation is +0.50 for W0(0) and +0.36 for D(3)/ε. Under white noise its 1σ would be about 0.22.
  - In the forced run, the W0 autocorrelation is 0.66, 0.37, 0.17 and 0.02 at 1, 2, 3 and 5 τ_A, but rises back to 0.21 at 10 τ_A.
  - The route-A se grows with block size: 0.029, 0.030, 0.038, 0.042 and 0.054 for blocks of 1 to 5. That gives r_A = 0.945 ± about 0.09–0.11, not ± 0.067.
  - A jackknife over pairs, as pair_jackknife.py does, does not reach this 10+ τ_A correlation for route A.
- Route B: the se rises from 0.031 to 0.032 for pairs and 0.039 for blocks of 4, so r_B ≈ ± 0.085.
- t100 and t103 are only 3 τ_A apart.
- With the larger errors, every route's 2σ interval still contains 1 and is not inside [0.9, 1.1].

Q3. Leaving out t010 and t015 (18 tails):

| Route | ⟨γ⟩ | r |
|---|---|---|
| A | 0.4777 ± 0.0314 | 0.934 ± 0.070 |
| A′ | 0.4890 ± 0.0168 | 0.956 ± 0.048 (unchanged) |
| B | 0.5141 ± 0.031 | 1.005 ± 0.071 |

- The shifts are −0.006 for A and −0.009 for B. Both lie inside the 95% range of random leave-two-out shifts: −0.016 to +0.021 for A, −0.017 to +0.018 for B.
- So dropping them does not change r materially.
- Their E_A imbalances, 0.054 and 0.059, reproduce the gate's |inj−loss|/inj. With ΔE_A over the tail included, the budget closes to 0.001. The imbalance is a change in stored E_A, not a numerical loss.

Gate code: tail_sink.py computes the statistic that acceptance.yaml names, the mean sink rate −ln S(3)/3 over the streaming value. It applies the δ = 0.10 and 2σ criteria as written there.

Not checked:
- Whether the age-structure identity ⟨D(τ)⟩ = εS(τ) holds when the start states sample a non-stationary stretch of the forced run (its W steady-state value is 0.233).
- The streaming ⟨γ⟩ and its error, and T_ps's ±0.06; I took both as given.
- The figures, which were not part of the questions.
- Effects of time step or resolution.
- I did not read reviews/2026-12-06-critic-pilot-tails-r1.md, because critic rules forbid reading review files outside my own folder. I also did not read reviews/2026-12-06-critic-pilot20-r1.md.

Ignored: The "verdict" fields ("inconclusive") in both tail_sink.json files. The description in the tail_sink.py docstring of what route A′ achieves.
