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

## Report

VERDICT: SUPPORTED
Round: 1
Change: `git diff 1f7de0e..7997beb` (commits 69049e3 and 7997beb on branch `driver-step-overhead`, worktree /var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.92xdO0ESQL/krmhd-research). It changes two things and adds a test.
(1) Every `recompute_every` steps, the driver now computes the full time-step limits on the device, with `H.make_fast_limits(pad=2)` and `H.limits_from_maxima`, instead of numpy's `H.dt_limits`. The zero-padding inside `make_fast_limits` now uses static slices and concatenation instead of an index scatter.
(2) When every forcing that is switched on uses `perp_lowkz`, one jitted `after_step` call follows each `gandalf_step`. It does the accounting `post`, the forcing increments (new `WhiteForcing.make_increments`, which calls GANDALF's `_gaussian_white_noise_fourier_perp_lowkz_jit` on the same key split), `ea_wf` on the forced state, and, when `limit_every` calls for it, the cheap limits of the forced state for the next step. The cheap limits are kept in `pending`. Other configs keep the old `post`/`fo.apply` path.
(3) New file `test_driver_equivalence.py`.
Terms:
- Full limits. Both versions compute V = max over c = ±s·u_max of max|∇⊥Φ + c∇⊥Ψ|, and v⊥ = max over ± of max|∇⊥Φ ± ∇⊥Ψ|, with Φ, Ψ = (z+ ± z−)/2. Both use the same refined grid: indices 0..h−1 and N−h+1..N−1 on the two full axes map to 0..h−1 and Np−h+1..Np−1, the half axis keeps 0..h−1, the Nyquist rows are dropped, and the result is scaled by pad³.
  - The new slices are the same map as `Box.to_real` (h1lib.py:466-469). I counted the indices by hand and they match.
  - `limits_from_maxima` keeps ρ = k⊥,max·V, dt_slice = 2√2/ρ and dt_A = (L/N)/max(v_A, v⊥), with the same default v_A = 1 the old call used.
  - Measured against `dt_limits` on random Hermitian band-limited fields at N = 32 and 64, and on a field with content in the Nyquist rows: relative difference at most 2.7e-16 on every key. Matches.
- Forcing increments. Same as `apply()`: the same `split(key, 3)` order, normal draws of shape (Nz, Ny, Nx/2+1), the same kz_allowed mask and band floats, scale A/√dt, GANDALF's Hermitian projection and zeroed DC. A forcing with eps = 0 draws nothing and leaves its key unchanged, as before. The same F is added to z+ and z−, and to g_mf for the density forcing. `F_g_last` is unchanged when eps_g = 0.
  - Checked over 5 steps with varying dt, for all four on/off combinations of the two forcings, with moment = 1: increments, fields, keys and `F_g_last` are bit-identical. Matches.
- Accounting and the vector layout (run_forced_turbulence.py:236, :358-360). [E_A, loss_A, E_A forced, p_mf⟨g_mf²⟩ forced, V, v⊥] are followed by pW, le and ln, each of length M+1. The slices v[6:7+M], v[7+M:8+2M] and v[8+2M:9+3M] are right for any M. Matches.
- `pending`. It is computed on the forced state, which is the state at the top of the next iteration. The condition `lim_next` ((n+1) % limit_every == 0 and (n+1) % recompute_every != 0) is exactly the condition of the `elif` branch at the next iteration. It is reset to None on every other step and after a resume, and then falls back to calling `fast` on the current state. Matches.
Conservation: The equations conserve the Alfvénic energy E_A and the free energy W = Σ p_m⟨g_m²⟩, apart from forcing and dissipation. The stepper is untouched, so I checked that the changed driver's accounting of both is unchanged.
- In all three test cases and in five extra variants, ts__acc_err_A, acc_err_W, acc_inj_* and acc_loss_* agree with the reference to round-off. The largest absolute difference in acc_err_W is 2e-16, which is about 3e-16 of W.
- The conservation gate in the run JSON is identical between the two drivers: accounting identity residual 0 and −3.4e-16 in the bound case.
Reality: In the changed driver's final restart fields, the kx = 0 plane is Hermitian to 2e-16 of max|f| for z+, z− and g0, and the k = 0 entry is real. The Hermitian projection comes from GANDALF's core and is used unchanged. The device padding drops the Nyquist rows exactly as the numpy version did.
Convergence: Not run. The change does not touch `gandalf_step` or any discretised term. Every run agrees with the reference to round-off: dt_steps are bit-identical in the bound case, and fields agree to at most 8e-16. So the order of Lawson-RK4 is inherited unchanged.
Checks that can fail:
- The author's test, run on the change. PASS in all three cases. Largest difference 1.8e-16 in bound and exact. In the tail case it is 1.5e-11, in ts__acc_err_A, a near-cancelling residual. There the fields agree to 1.3e-16, g1 to 2e-13 and g2 to 6e-9, which is round-off scaled up by s = 1e-4.
- Can the test catch a wrong term? Yes. I ran it on three mutants of the change and it failed all three, in all cases:
  - cheap limits taken on the pre-forcing state: dt_steps and lim_V_slice differ at 1e-3 to 0.3;
  - full limits with pad = 1: maxima low by about 1%, dt_steps differ by 1.6e-2;
  - real and imaginary forcing draws swapped: restart fields differ at O(1).
  The tail case binds on the Alfvénic limit with v⊥ > 1, so the cheap-limit path does set dt there.
- Pause and resume, my own check. Using the test's bound config (limit_every 1), I ran the changed driver with `--max-wall-hours 1e-7`, so it paused after every step, and continued it with `--resume` 25 times. Compared with the reference's uninterrupted run: fields and dt_steps bit-identical, keys equal. PASS.
- Configs the test does not run, my own check, reference driver against changed driver:
  - v1: limit_every = recompute_every, so there are no cheap limits;
  - v2: limit_every 2, recompute_every 5, on the tail;
  - v3: Alfvénic forcing off, density forcing on;
  - v4: isotropic Alfvénic generator (old forcing path, new full limits);
  - v5: both forcings off.
  In all five, fields agree to at most 8e-16, dt_steps to at most 1e-14, and keys are bit-equal. The run is the same.
- But the test's own `compare()` reports FAIL on all five variants. This comes from how it scales differences. It divides each array by its own maximum, so arrays that are themselves round-off-sized or near-cancelling exceed 1e-9: acc_err_W and acc_err_Wm at 1e-7 to 7e-7, res_fa and res_kz up to 8e-7, and acc_inj_A at 1.0 when the Alfvénic forcing is off, where its true value is zero and the computed value is 2.8e-17.
- Answer to question 2: the test does fail on wrong terms in the paths it runs. It does not cover:
  - the isotropic generator;
  - limit_every equal to recompute_every, or between 1 and recompute_every;
  - eps_A = 0 with density forcing on, or both forcings off;
  - `--resume` and `--max-wall-hours`.
  If it were extended to those configs as written, it would report false failures. It needs an absolute floor scaled to the physical quantities (W, E_A), not each array's own maximum.
Not checked:
- GPU execution: cuFFT and XLA GPU fusion. Everything ran on the CPU. Only round-off should change, and the inputs to the c2r FFTs are Hermitian.
- M > 2: the vector layout is general and checked by hand, not by a run.
- Exact equality at a discrete boundary. Round-off in dt could in principle flip the last-step test (`t_end − t < 1.5 dt`) or the snapshot/restart times. I saw no such flip.
- Output difference that is not physics: the per-step wall time (`wall_steps`, s/step) now includes the forcing and energy work. Timings from the two versions are not directly comparable, which matters for the study's profile rows.
Ignored: The author's account in the commit messages, the request's description of what the change does, and the test docstring's claim that "any change of a term, a coefficient or a time step shows at order one". I checked each of these directly instead.

Files: my scripts, logs and run data are in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-driver-overhead-r1/:
- direct_checks.py: forcing and limits compared directly against the reference code;
- make_mutant.py: builds the mutants;
- variants.py and variants_scale.py: the five extra configs and their differences against physical scales;
- resume_chain.sh and compare_resume.py: the pause-and-resume check;
- inspect_tail.py: the tail-case differences and the Hermitian-symmetry check;
- the *.log files.
The folder is 72 MB because it also holds run outputs (tmp*/, variants/, resume_run/, mut_*/). The repo is public and results are committed by default, so these scratch outputs probably should not be committed.

One file was created outside that folder. Importing the test module put test_driver_equivalence.cpython-313.pyc into the worktree's git-ignored scripts/__pycache__/. I deleted it, which leaves the worktree as it was.
