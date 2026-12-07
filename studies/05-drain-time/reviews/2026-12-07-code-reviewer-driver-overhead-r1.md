# Code reviewer: the per-step overhead change to P1's driver, round 1

## Request

Round 1 of 2.

The change: branch `driver-step-overhead`, checked out in the worktree `/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.92xdO0ESQL/krmhd-research`, commits 69049e3 and 7997beb on top of 1f7de0e (`git -C /var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.92xdO0ESQL/krmhd-research diff 1f7de0e..7997beb`). Files: `paper/phase-velocity-slices/scripts/run_forced_turbulence.py`, `h1lib.py`, and a new `test_driver_equivalence.py`.

What it is meant to do: make P1's forced-turbulence driver cheaper per step on a GPU without changing what it computes.
1. The full time-step limits, every `recompute_every` steps: the maxima of `h1lib.dt_limits` on the grid refined twice, computed on the device by `h1lib.make_fast_limits(pad=2)` instead of with numpy on the host. The zero-padding in `make_fast_limits` uses static slices instead of an index scatter.
2. After each `gandalf_step`, one jitted call does the per-step accounting (`h1lib.make_accounting`'s `post`), the white-in-time forcing increments of `h1lib.WhiteForcing` (with GANDALF's jitted core of `krmhd.forcing.gaussian_white_noise_fourier_perp_lowkz`), the energies of the forced state, and the cheap limits for the next step, with one transfer to the host. Configs with another generator keep the old path.

The equations are those of the driver at 1f7de0e. GANDALF's `gandalf_step` (Lawson-RK4) advances KRMHD. The forcing adds A ξ per step to z+ and z− (Φ) and to g_mf, with A = dt √(ε/c) and ξ complex Gaussian on the forced band (`WhiteForcing` docstring). The accounting gives the post-step energies and the exact hyper-resistive and hypercollisional losses (`make_accounting` docstring). The time step is dt = min(dt_max, safety · 2√2/ρ, safety_A · (L/N)/max(v_A, max|∇⊥z±|)), with ρ = k⊥,max max over ± of max|∇⊥(Φ ± s u_max Ψ)| on the refined grid, rescaled between full evaluations by the cheap maxima (`dt_limits` and `make_fast_limits` docstrings).

Questions:
1. Does the changed driver compute the same run as the driver at 1f7de0e (the same forcing draws and increments, the same accounting, the same time steps and the same outputs) for every config and option the driver accepts: either generator, a forcing with eps = 0, `--resume` and `--max-wall-hours`, and any `limit_every` and `recompute_every`?
2. Can `test_driver_equivalence.py` fail on a change to any of these?

Put your scripts in `studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/`. Python: `/Users/anjor/repos/anjor/krmhd-research/.venv/bin/python`, or `uv run` from `/Users/anjor/repos/anjor/krmhd-research`. Do not edit the worktree's files.
