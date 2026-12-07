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
