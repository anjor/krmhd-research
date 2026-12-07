# Code reviewer: P1's driver on GANDALF v0.9.2 (round 1 of 2)

## Request

Round 1 of 2. Branch `gandalf-v0.9.2` of this repository (worktree `/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.qFXacOczU4/krmhd-v092`; commits 30d5633 and 0259ca5 on bf50605) moves the 512³ runs to GANDALF v0.9.2 and keeps v0.8.1 for everything at 256³ and below. It adds `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py`, which runs P1's driver (`paper/phase-velocity-slices/scripts/run_forced_turbulence.py`) on v0.8.1 and on v0.9.2 on the same 32³ configs and compares the fields, and it records the split in `lab/compute.md`. The PR draft is `studies/05-drain-time/code/gandalf-v0.9.2-pr.md` on the branch. Three Modal apps were deployed from a GANDALF clone at v0.9.2 (`gandalf-krmhd-v092-b200x1`, `-x2`, `-x4`). A scratch v0.9.2 environment is at `/private/tmp/claude-501/s/921319572661/scratchpad/venv092` and the GANDALF clone at `/private/tmp/claude-501/s/921319572661/scratchpad/gandalf`.

The equations are KRMHD as P1's driver integrates them (Alfvénic Elsasser fields and the compressive Hermite hierarchy with the Λ closure, hyper-resistivity η(k⊥/k_max)^{2r}, hypercollisions ν(m/M)^n, white-in-time forcing), as in `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`.

Questions:
1. Does P1's driver on GANDALF v0.9.2 integrate the same equations with the same scheme as on v0.8.1, for the configs this lab runs (M = 2 controls and tails, β_i = 0.3 streaming runs with M up to 64, Λ = √5 and 6.22)? Read the v0.8.1→v0.9.2 changes in GANDALF that the driver touches.
2. Can the cross-version check fail on a wrong solver, and does it cover what a 512³ run would use (the time-step limits, the forcing, the closure, the hypercollisions at large M)?
3. Is anything in the branch, or in using v0.9.2 only for 512³, wrong for the runs it will carry?

Put your scripts in `studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r1/`. You have 15 minutes.
