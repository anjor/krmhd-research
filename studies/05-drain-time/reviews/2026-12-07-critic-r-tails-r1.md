# Critic: r at 128³ and 256³ from the forcing-off tails (round 1 of 2)

## Request

Round 1 of 2.

Ten forcing-off tails were run at each of 128³ and 256³ from states of the passive-scalar controls (s ≈ 0, M = 2), the controls' snapshots at t = 45, 50, …, 90 τ_A: at each state the density (g₀) forcing is switched off, the Alfvénic forcing continues with a seed of its own, and g₀ decays for 4 τ_A. The study compares the scalar's mean sink rate over ages 0–3 τ_A, ⟨γ_scalar⟩ = −ln S(3)/3, with the streaming moments' ⟨γ_streaming⟩ over the same ages at the same N, through r = ⟨γ_scalar⟩/⟨γ_streaming⟩. The pass rule is in `studies/05-drain-time/acceptance.yaml`, term `age_sink_match`: a 95% interval with the t quantile at (jackknife blocks − 1) degrees of freedom; "differ" when it excludes 1, otherwise the bound it sets on |r − 1|.

Questions:
1. Recompute from the raw time series, at each N, ⟨γ_scalar⟩ with its error by route A (S(3) = ⟨D⊥,₀(3)⟩/ε), route A′ (S(3) = T_ps ΣD_i(3)/ΣW₀,i(0)) and route B (the analysis script's fit), r with its error, and the 95% interval with its reading under the pass rule. What are they?
2. Are the inputs right: ε at each N (the control's injection rate into g₀ over its window t = 40–90), T_ps and its error (claim C1 in `studies/05-drain-time/claims.md`), and ⟨γ_streaming⟩ with its error at 128³ and 256³?
3. Is the error estimate sound: a jackknife over blocks of one tail (tails started 5 τ_A apart in one control), with T_ps's error added for route A′, and t at 9 degrees of freedom? Would blocks of two tails, or the larger T_ps errors C1 lists as an upper bracket, change the reading at either N?
4. Do the tails pass the gates in `acceptance.yaml` that apply to them?

Raw material:
- Tail runs (raw, git-ignored): `studies/05-drain-time/data/tails-n128/P1_tail-n128-t*/` and `studies/05-drain-time/data/tails-n256/P1_tail-n256-t*/` (each holds `<run>.npz` with the time series under `ts__*` and `<run>.json`).
- Their configs: `studies/05-drain-time/configs/tail_n128_t*.yaml`, `tail_n256_t*.yaml`; start states made by `studies/05-drain-time/code/tail_states_modal.py` from the controls `studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703/` and `P1_control-s0-n256_20261206_005701/` (time series; their snapshots are on the Modal volume).
- Measurement: `studies/05-drain-time/code/tail_sink.py` → `studies/05-drain-time/runs/tails-n128/tail_sink.json`, `runs/tails-n256/tail_sink.json` (blocks of 2: `runs/tails-n128-b2/`, `runs/tails-n256-b2/`).
- Streaming side: `studies/05-drain-time/code/age_fit_blocks.py` → `studies/05-drain-time/runs/age_fit_blocks.json`; `studies/05-drain-time/runs/age_fit.json`.
- Gates: `studies/05-drain-time/code/tail_gates.py` (which calls `lab/checks/gates.py`); `studies/05-drain-time/code/balance_windows.py`.
- The run log: `studies/05-drain-time/runs.md`.

Put your scripts in `studies/05-drain-time/reviews/2026-12-07-critic-r-tails-r1/`. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 1
Declined: whether the start-state provenance and `runs.md` are complete is bookkeeping, which the critic does not judge. I also did not read `claims.md`, which the critic rules forbid, so I recomputed T_ps (C1) myself instead of checking it against C1's text.

Tested: For each N (128³ and 256³), the scalar's mean sink rate over ages 0–3 τ_A from the ten forcing-off tails, ⟨γ_scalar⟩ = −ln S(3)/3, by three routes:
- route A: S(3) = ⟨D⊥,0(3)⟩/ε
- route A′: S(3) = T_ps ΣD_i(3)/ΣW0_i(0)
- route B: the 3-parameter γ(θ) fit to ΣW0_i(τ)/ΣW0_i(0)

Also tested: r = ⟨γ_scalar⟩/⟨γ_streaming⟩ with its jackknife error, the 95% t-interval at (blocks − 1) degrees of freedom and its reading under `age_sink_match`; the inputs ε, T_ps and ⟨γ_streaming⟩; how the reading depends on the block size and the T_ps error; and the tail gates.

Given: `studies/05-drain-time/data/tails-n{128,256}/P1_tail-n*-t*/*.npz` and `.json`; `data/controls/P1_control-s0-n{128,256}_*/*.npz`; `configs/tail_n*_t*.yaml`; `code/tail_sink.py`, `code/age_fit_blocks.py`, `code/tail_gates.py`; `runs/age_fit.json`, `runs/age_fit_blocks.json`, `runs/tails-n*/tail_sink.json`; `acceptance.yaml`; the P1 streaming raw data under `paper/phase-velocity-slices/data/`.

Checks run (all in `/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-critic-r-tails-r1/`):
- `recompute.py` is my own code and does not use `tail_sink.py`.
  - ε is Σacc_inj_g/Σacc_sum_dt over the control's samples at 40 < t ≤ 90.
  - T_ps = (time-weighted ⟨pWm₀⟩)/ε.
  - D(3) is the time-weighted loss over ages 2.9–3.1, cross-checked against −dW0/dτ.
  - The script also checks the m = 0 budget and computes the lag-1 correlation between tails.
  - It runs the jackknife with blocks of 1 and of 2, with the stated T_ps errors and with twice them.
- `ts_n128/`, `ts_n256/` and the `_b2` folders: `tail_sink.py` rerun into my folder to get route B, with the student's inputs.
- `checks2.py` computes the gates from the raw series, the sensitivity to the averaging window and the age, and the control's autocorrelation.
- `stream_bounds.py` refits the streaming γ(θ) with relaxed parameter bounds and with a linear γ(θ).
- `stream_blocks.py` computes the streaming block standard error at 2–8 blocks.

Evidence:
1. Recomputed values. Errors are jackknife over 10 blocks of one tail, t(9) = 2.262. They agree with `runs/tails-n*/tail_sink.json` to within 0.001.

   | N | route | ⟨γ_scalar⟩ | r | 95% interval | reading |
   |---|---|---|---|---|---|
   | 128 | A | 0.3955 ± 0.0276 | 1.063 ± 0.088 | [0.866, 1.261] | bound, \|r − 1\| ≤ 0.261 |
   | 128 | A′ (student's T_ps 2.636) | 0.3943 ± 0.0248 | 1.060 ± 0.081 | [0.877, 1.244] | bound 0.244 |
   | 128 | B | 0.3870 ± 0.0284 | 1.041 ± 0.089 | [0.840, 1.242] | bound 0.242 |
   | 256 | A | 0.2880 ± 0.0160 | 1.029 ± 0.062 | [0.888, 1.170] | bound 0.170 |
   | 256 | A′ (student's T_ps 3.174) | 0.2938 ± 0.0226 | 1.050 ± 0.085 | [0.858, 1.242] | bound 0.242 |
   | 256 | B | 0.2785 ± 0.0221 | 0.995 ± 0.082 | [0.809, 1.182] | bound 0.191 |

   No interval excludes 1, so the reading is "bound" at both N on every route. The fitted γ(θ) in route B implies T_ps = 2.593 at 128 and 3.295 at 256, against 2.60–2.64 and 3.13–3.17 measured.
   - Route A computed from −dW0/dτ instead of the loss accumulator gives 0.3974 and 0.2897.
   - The m = 0 budget closes to better than 1e-5 relative, and acc_loss_nu at m = 0 is 0. So D⊥,0 is the whole loss of g₀.
   - Changing the averaging half-width from 0.05 to 0.3 moves r by at most 0.018.
   - The mean of D(0–0.2)/ε over the tails is 1.002 at 128 and 0.965 at 256, consistent with S(0) = 1.

2. Inputs.
   - ε: I get 0.30502 (128) and 0.29691 (256), against the student's 0.30498 and 0.29683. They agree.
   - T_ps: ⟨W0⟩/ε gives 2.600 (128) and 3.129 (256). The student's 2.636 and 3.174 equal ⟨W0⟩/⟨D⊥,0⟩ (0.7931/0.30083 and 0.9292/0.29277), which uses the loss rate instead of the injection rate. The two differ by 1.4% because W0 drifts over the window. That is well inside the T_ps error and moves route A′'s r by 0.012. The ε-based form is the one the identity ⟨W0(0)⟩ = ε T_ps actually uses, so I would switch to it, though it changes nothing.
   - T_ps error from my blocks: 128 gives 0.080–0.095 (4, 5 or 10 blocks), so the stated 0.11 is conservative. 256 gives 0.12 (5 blocks), 0.16 (4), 0.15 (10) and 0.27 (2), so the stated 0.15 is mid-range.
   - ⟨γ_streaming⟩: from the fitted parameters I get 0.3719 (128) and 0.2798 (256). At 256 the fit sits on its bounds (g1 = 3, t_c = 20). Relaxing the bounds gives 0.2805, and a linear γ(θ) gives 0.2806 (and 0.3754 at 128). So the bounds do not bias it. The block error is 0.0163 at 128 (stable at 0.015–0.016 for 4–8 blocks). At 256 it is 0.0067, but it rises with block count: 0.0082 at 6 blocks and 0.0097 at 8. With 0.0097, the route-A interval at 256 becomes [0.877, 1.181], bound 0.181. The reading is still "bound".
   - t at 9 degrees of freedom: a Welch–Satterthwaite combination of the tail error (9 dof) with the streaming error (3–4 dof) gives about 12 dof at both N. So using 9 is not anticonservative.

3. Error scheme. Adjacent tails are correlated: the control's W0 autocorrelation is 0.25 at 5 τ_A at both N, and that of D0 is 0.21–0.25. The lag-1 correlation of D(3) across tails is +0.40 at 128 and −0.26 at 256.
   - Blocks of 2 at 128 (A / A′ / B): bound 0.362 / 0.333–0.346 / 0.349.
   - Blocks of 2 at 256 (A / A′ / B): bound 0.190 / 0.293–0.312 / 0.190.
   - Twice the stated T_ps error, route A′, at 128 / 256: bound 0.310 / 0.363 with blocks of 1, and 0.401 / 0.435 with blocks of 2.

   In every variant the interval contains 1, so the reading ("bound", not "differ") holds at both N. The size of the bound does not hold. It runs from 0.17–0.26 under the stated scheme to 0.33–0.44 under blocks of 2 or doubled T_ps errors. At 128 the stated scheme is the optimistic one, and the docstring of `tail_sink.py` itself recommends blocks spanning at least 20 τ_A. Any bound quoted should carry the block choice.

4. Gates. From the raw series, worst case over the 20 tails:
   - E_A conservation: error/injected is 1.7e-3 at 128 and 6.5e-3 at 256 (tail t070), against a limit of 0.01. Pass.
   - k⊥ resolution: the outer-shell fraction, maximum over time, is 1.9e-4 (E_A) and 8.4e-5 (W) at 128, and 3.4e-4 and 1.7e-4 at 256, against 1e-3. Pass.
   - Hermite resolution: W at m > 3M/4 is about 1e-14. It passes, but with M = 2 and s ≈ 0 it is vacuous.
   - Energy balance and steady state carry applies_to: forced runs, so they do not apply to tails. The E_A balance reaches 0.246 (tail n256 t085) and is reported only. The block check is for the controls' averages.
   - `tail_gates.py` prints PASS for all 20 tails and exits 0.

   One caveat, which I do not count as a refutation. For W, `acceptance.yaml` names "time-stepping error / injected energy", and in a tail the W injection is about 1e-15. The driver's own run json therefore reports W conservation as failing with rel_error 7e8. `tail_gates.py` divides by W's loss instead. I judged this a reading of a term that has no defined value here, not code computing a different quantity: the 7 December energy_balance note says a tail's budget is judged by energy_conservation. The number passes whichever denominator is used: |error|/loss ≤ 3.5e-7, and |error|/W(0) ≤ 3.0e-7. Even so, the term should state its denominator for tails.

Not checked:
- Whether the result depends on the time step or the resolution within each N; no reruns were possible.
- The start states on the Modal volume. The tails' W0(0) match the control's interpolated W0 within 1% except n128 t045 (0.936 against 0.893) and n256 t045 (1.7%). This could be a snapshot-time offset. It does not enter r.
- C1's own upper-bracket T_ps errors, because I did not read `claims.md`. I used my block T_ps errors and twice the stated errors in their place.
- The streaming side's model-to-age map beyond the bounds and linear-form refits.

Ignored: the commit message "r at 128³ and 256³: bounds |r - 1| <= 0.24" and the request's framing of the expected reading. For the record, route A at 128 gives 0.261 even under blocks of one.
