Approved at the 05-drain-time check-in of 6 December 2026, decision 3(a): cut P1's driver's per-step overhead before the 256³ tails and the 512³ decision.

P1's driver `run_forced_turbulence.py` costs 2.1× its timed step over a whole run at 128³ on the A100. A profile (`studies/05-drain-time/code/profile_driver.py`, `runs/profile-driver/a100_n128.json`) puts the overhead in three places outside the timer:
- the forcing, about a third of the solver step, mostly set-up and eager dispatch;
- six separate scalar transfers to the host a step, about 0.3–0.5 ms each;
- the full time-step limits on the host in numpy, 1.41 s every 200 steps.

The change:
- `h1lib.py`: the full limits are computed on the device with `make_fast_limits(pad=2)`. Its zero-padding now uses slices in place of an index scatter, which took 44 s a call on the GPU. `limits_from_maxima` builds the same record as `dt_limits`. `WhiteForcing.make_increments` returns a traceable function that draws the forcing increments through GANDALF's jitted perp_lowkz core, with the same key split and draws as `apply`.
- `run_forced_turbulence.py`: when every forcing that is on uses perp_lowkz, one jitted call follows each solver step. It runs the accounting, the forcing increments, the forced energies and the next step's cheap limits, with one transfer to the host. Other configs keep the old path. The step timer now ends after that transfer, so `wall_steps` covers the forcing and the energies; the old and new drivers' `wall_steps` cannot be compared.
- `test_driver_equivalence.py` (new): runs the driver at 1f7de0e and this one on the same 32³ configs and compares every float array of the two runs and their final restart fields to 1e-9. An array in units of energy is judged against the run's E_A + W when that is larger than the array itself.

Nothing in GANDALF changes; it calls GANDALF's private `_gaussian_white_noise_fourier_perp_lowkz_jit`, because the public wrapper does Python checks on amplitude and dt and so cannot be traced.

Checks, on the laptop (CPU):
- `test_driver_equivalence.py`: PASS in all seven cases:
  ```
  PASS case bound: 80 arrays of 26 steps agree with the driver at 1f7de0e to 1e-09 (largest relative difference 1.8e-16)
  PASS case exact: 80 arrays of 26 steps agree with the driver at 1f7de0e to 1e-09 (largest relative difference 1.8e-16)
  PASS case tail: 80 arrays of 39 steps agree with the driver at 1f7de0e to 1e-09 (largest relative difference 1.1e-14)
  PASS case tail-no-cheap: 80 arrays of 38 steps agree with the driver at 1f7de0e to 1e-09 (largest relative difference 3.7e-14)
  PASS case tail-cheap-every-2: 80 arrays of 39 steps agree with the driver at 1f7de0e to 1e-09 (largest relative difference 1.6e-14)
  PASS case tail-alfven-off: 80 arrays of 31 steps agree with the driver at 1f7de0e to 1e-09 (largest relative difference 1.7e-14)
  PASS case tail-isotropic: 80 arrays of 39 steps agree with the driver at 1f7de0e to 1e-09 (largest relative difference 5.0e-14)
  ```
- `test_h1lib.py`: PASS, including G1, the device limits on the refined grid equal to `dt_limits` to 1e-12.
- Eight planted bugs, each in a scratch copy, each failed by the check, before and after the fix below (journal of 7 December in `studies/05-drain-time/`): full limits on the unrefined grid; V doubled; the refined spectrum misplaced; the Alfvénic increment doubled; the density increment's sign flipped; the cheap limits taken before the forcing; loss_nu unpacked as loss_eta; the forcing key not advanced.

Code reviewer (labstack), round 1: SUPPORTED. Record: `studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1.md`. The reviewer reran the check, ran three mutants, ran a run paused and resumed after every step, and ran five configs the check did not cover; in each the fields agree with 1f7de0e to 8e-16. It found that the check's scaling reported false failures on those configs. That is fixed in 0d62f6b, which also adds four of those configs as cases.

Measured whole-run cost a step, on a stretch of each control's run (`studies/05-drain-time/configs/timing_n*.yaml`, `code/timing_from_log.py`, the printed wall clock between prints, leaving out compile):

| N, GPU | old driver (main) | new driver | new/old | the control's whole run, old driver |
|---|---|---|---|---|
| 128³, A100 40 GB | 0.0333 ± 0.0017 s | 0.0200 ± 0.0017 s | 0.60 | 0.041 s (6647 s, 161,856 steps) |
| 256³, B200 | 0.1395 ± 0.0005 s | 0.0535 ± 0.0005 s | 0.38 | 0.155 s (59,441 s, 384,733 steps) |
| 512³, B200 | not run | 0.440 ± 0.003 s | | |

At 512³ the new driver costs 1.07× the solver step timed in the smoke test (0.41 s). The 512³ stretch, from the 256³ β_i = 0.3 end state zero-padded to 512³ with g reset (as the smoke tests), takes 8,280 steps a τ_A; 90 τ_A at that rate is about 745,000 steps, 91 h and $570–690 on one B200, against $1,400–2,500 estimated for the old driver. The controls' whole runs cost 10–25% more a step than the stretches, which leave out compile, start-up, snapshots and restarts.

The 256³ tails and the 512³ control wait for this merge.
