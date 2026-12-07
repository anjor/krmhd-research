## Request

Round 2 of 2. Branch `gandalf-v0.9.2` of this repository (worktree `/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.qFXacOczU4/krmhd-v092`; commits 30d5633, 0259ca5 and a4a0109 on bf50605) moves the 512³ runs to GANDALF v0.9.2 and keeps v0.8.1 for everything at 256³ and below. It adds `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py`, which runs P1's driver (`paper/phase-velocity-slices/scripts/run_forced_turbulence.py`) on v0.8.1 and on v0.9.2 on the same configs and compares the fields, and it records the split in `lab/compute.md`. The PR draft is `studies/05-drain-time/code/gandalf-v0.9.2-pr.md` on the branch. Three Modal apps were deployed from a GANDALF clone at v0.9.2 (`gandalf-krmhd-v092-b200x1`, `-x2`, `-x4`). A scratch v0.9.2 environment is at `/private/tmp/claude-501/s/921319572661/scratchpad/venv092` and the GANDALF clone at `/private/tmp/claude-501/s/921319572661/scratchpad/gandalf`.

The equations are KRMHD as P1's driver integrates them (Alfvénic Elsasser fields and the compressive Hermite hierarchy with the Λ closure, hyper-resistivity η(k⊥/k_max)^{2r}, hypercollisions ν(m/M)^n, white-in-time forcing), as in `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`.

What changed since round 1 (`studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r1.md`), all in commit a4a0109:
- The printed time-stepping error is R = 2 d(A0h, A0), a first-order Richardson factor, in place of 16/15.
- The check fails when the two environments are not GANDALF 0.8.1 and 0.9.2 (`--old-version`, `--new-version`).
- With `--m64-state <snapshot>`, a case of 10 steps of P1's 64³ β_i = 0.3, M = 64 config (Λ = 6.22, dt_rule exact) from a saved state of that run, with the same comparisons as the 32³ cases, and two more v0.9.2 runs with `krmhd.hermite.HERMITE_IN_PLACE_ENTRIES = 0` and `krmhd.spectral.IRFFTN_MAX_ENTRIES = 2·64³`. A probe in those runs counts the in-place decisions and records the largest batch handed to `jnp.fft.irfftn`, and a variant fails when its path is not seen.
- The PR draft's outputs are replaced.
The outputs of the full run and of three planted bugs, and the script that produced them, are in `studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r2/outputs/`. The M = 64 case's state was `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/snap_003.npz`.

Questions:
1. Does P1's driver on GANDALF v0.9.2 integrate the same equations with the same scheme as on v0.8.1, for the configs this lab runs (M = 2 controls and tails, β_i = 0.3 streaming runs with M up to 64, Λ = √5 and 6.22)?
2. Can the cross-version check fail on a wrong solver, and does it cover what a 512³ run would use (the time-step limits, the forcing, the closure, the hypercollisions at large M, the in-place and chunked-FFT paths)?
3. Is anything in the branch, or in using v0.9.2 only for 512³, wrong for the runs it will carry?

Put your scripts in `studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r2/`. You have 15 minutes.

## Report

VERDICT: SUPPORTED
Round: 2
Change: Commit a4a0109, on top of 30d5633 and 0259ca5 (branch gandalf-v0.9.2, base bf50605). It changes no solver code, so the GANDALF move itself is as round 1 judged it. It changes `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py` in three ways:
- The printed time-stepping error is now R = 2 d(A0h, A0) instead of (16/15)·d.
- The check fails when the two environments are not GANDALF 0.8.1 and 0.9.2.
- `--m64-state` adds a case: 10 steps of `forced_beta0p3_m64.yaml` (64³, M = 64, Λ = 6.22, ν(m/M)^6, η(k⊥/k_max)^4, dt_rule exact, both forcings on) from a saved P1 state. The case is compared at 1e-9 relative, forced and unforced. It also runs two v0.9.2 variants that force the in-place slice step (`HERMITE_IN_PLACE_ENTRIES = 0`) and the chunked inverse FFT (`IRFFTN_MAX_ENTRIES = 2·64³`). A probe fails a variant whose path is not taken.

The PR draft's outputs are replaced. `lab/compute.md` is unchanged since round 1.

Terms: No solver term changed in round 2. The terms that did change are in the check.
- R: the Richardson error of the run at dt is d·2^p/(2^p − 1). That is 2d at p = 1, so the formula is right for the order the scheme shows with P1's dissipation. I measured the order on the M = 64 case below; 2d is within 30% of the estimate at the measured order and errs high.
- The version check: `ok` starts as `(va, vb) == (old, new)`, and the variants require `vv == new`. This is correct.
- The probe hooks the right symbols in v0.9.2:
  - The lawson_rk4 step decides with `advance_in_place(fields.g)`, a module global of timestepping (timestepping.py:923). The probe patches `KT.advance_in_place`.
  - `irfftn_batched` calls `jnp.fft.irfftn` by attribute (spectral.py:730, 735). The probe patches `jnp.fft.irfftn`.
  - `HERMITE_IN_PLACE_ENTRIES` is read at trace time (hermite.py:685). The prelude runs before the first step.
  - So "1 in-place decision" means one trace of the in-place step, which serves all 10 steps (the fori_loop runs one slice at a time, hence the largest batch of 1). The chunked variant runs `fits = 2` and so 33 groups.
- The M = 64 config build halves dt_max, safety and safety_alfven together. The driver sets dt = min(dt_max, safety·dts, safety_A·dt_A) (run_forced_turbulence.py:325), so dt does halve. The last step is cut to land on t_end (:337). All three of my runs ended at t = 0.012.

Conservation: Not rerun in round 2, because no solver code changed. Round 1 measured W on v0.9.2 at M = 64 with η = ν = 0: dW/W fell from 1.6e-7 to 1.6e-10 as dt was cut. On P1's real M = 64 state, v0.9.2's z± are bitwise equal to v0.8.1's and g agrees to 1.6e-15, on all three paths. So whatever v0.8.1 conserves, v0.9.2 conserves to round-off. This includes the non-monotone E_A error from round 1, which is inherited from v0.8.1.

Reality: I checked the final z+ and g of the v0.9.2 M = 64 runs (plain, in-place and chunked FFT).
- The k = 0 mode has Im = 0 exactly.
- The k_x = 0 plane is Hermitian to 5.7e-17 (z+) and 7.7e-16 (g).
- The Nyquist planes are outside the 2/3 band.
(`reality_m64.py`, `reality_m64.txt`)

Convergence: I measured the order on the M = 64 case on v0.8.1, unforced, 10 steps from snap_003, at dt, dt/2 and dt/4. The dt and dt/2 runs are the check's own; I ran dt/4.

| Field | d(dt/2, dt) | d(dt/4, dt/2) | Order |
|---|---|---|---|
| z+ | 4.01e-5 | 1.40e-5 | 1.52 |
| z− | 1.73e-5 | 7.71e-6 | 1.16 |
| g | 1.04e-4 | 5.20e-5 | 1.00 |

The check prints R = 8.0e-5, 3.5e-5 and 2.1e-4. At the measured orders the Richardson estimates are 6.2e-5, 3.1e-5 and 2.1e-4. So the round-1 factor error is fixed. R is still printed only and does not enter PASS/FAIL. (`order_m64.py`, `order_m64.txt`)

Checks that can fail:
- I reran the committed check myself (`--cases bound --m64-state snap_003`). The stored outputs predate the script's last edit; see Not checked. All cases passed:
  - bound: z± differ by 0, g by 4.5e-16.
  - m64: z± differ by 0, g by 1.6e-15 forced and 1.7e-15 unforced.
  - in-place: 1 in-place decision, largest batch 1, g 1.6e-15.
  - fft-chunk: largest batch 2, g 1.6e-15.
  - The plain run took neither path (0 in-place decisions, largest batch 65).
  - (`rev_m64.txt`)
- Wrong expected version (`--new-version 0.9.1`): FAIL, with the marker "versions 0.8.1 and 0.9.2, expected 0.8.1 and 0.9.1", exit 1. The check can catch a wrong environment. (`rev_version.txt`)
- My own plants, each a single v0.9.2 run of the check's own m64.yaml compared with the check's v0.8.1 forced run, at the check's 1e-9 bar:

| Plant | Difference in g | z± | Above the 1e-9 bar by |
|---|---|---|---|
| Hypercollision rate ν × 1.01 | 4.4e-5 | bitwise | 4.6 decades |
| Closure parameter Λ × 1.01 | 7.6e-5 | bitwise | 4.9 decades |

  z± staying bitwise is correct: g does not feed back on z± in KRMHD. So the M = 64 case sees a 1% error in the large-M hypercollisions and in the closure on P1's real state. A factor of 2 or a sign would fail by far more. (`plant_m64.py`, `plant_m64_nu.txt`, `plant_m64_Lambda.txt`)
- The author's planted η × 1.01 and wrong-path plants, as recorded in outputs/, fail as they should. I did not rerun them.
- Coverage for a 512³ run:
  - Time-step limits: the lab code is unchanged. Its only GANDALF input is T, and the dt sequences are identical, since z± are bitwise equal in every forced case, including dt_rule exact.
  - Forcing: z± are bitwise equal with both forcings on.
  - Closure, and hypercollisions at M = 64: covered (above).
  - In-place and chunked-FFT paths: both are exercised and probed.
  - One B200 at 512³, M = 2: the all-at-once step hands a batch of 3·512³ ≈ 4.0e8 < 2³¹ to the inverse FFT. That is the plain path, which is covered. The chunked path never triggers on one B200 at 512³.

Not checked:
- The GPU itself: cuFFT on a B200, and whether #219's chunking is right on the device. The check runs on the CPU, so it cannot see a GPU-only error, which is the reason for v0.9.2. I recommend that the first 512³ M = 2 smoke on `gandalf-krmhd-v092-b200x1` compare its first few steps with the earlier v0.8.1 smoke, or with a v0.8.1 run of the same steps.
- The GPU branch of `advance_in_place`, which uses `memory_stats`. It only chooses between the two paths, and both pass.
- The device-mesh path. P1's driver builds no mesh, so 512³ at M = 64 cannot run with this driver on one B200. The branch says so in `lab/compute.md` and the PR draft, and that change needs its own review before any 512³ M = 64 science run.
- The deployments' contents.
- Provenance of the outputs:
  - The stored outputs (outputs/*.txt, and xver/*.txt at 19:40–19:50) predate the script's last edit, at 19:50:15.
  - outputs/ has no plant_version.txt.
  - xver/plant_version.txt lacks the version marker that the PR draft shows.
  - My reruns of the committed script reproduce the PR draft's m64 and bound lines exactly, and the version marker. So the draft matches the committed code, but its outputs were not all produced by it.

Ignored: The commit message, and the PR draft's account: the "same scheme, equal to round-off" statement for #195, its order figures and its planted-bug results. I also ignored the request's description of what a4a0109 does. I checked these against the code and my own runs and did not use them as evidence. I relied on round 1's conservation and convergence findings only where labelled above.

Everything is in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r2/:
- rerun_committed.sh, rev_m64.txt, rev_version.txt
- plant_m64.py, plant_m64_nu.txt, plant_m64_Lambda.txt
- order_m64.py, order_m64.txt
- reality_m64.py, reality_m64.txt
- runs/ (the plant and dt/4 runs; the .npz files are git-ignored)

The check's scratch folder from my rerun is /var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/gandalf_xver_hsial9d2.
