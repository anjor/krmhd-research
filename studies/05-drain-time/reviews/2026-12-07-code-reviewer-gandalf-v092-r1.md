# Code reviewer: P1's driver on GANDALF v0.9.2 (round 1 of 2)

## Request

Round 1 of 2. Branch `gandalf-v0.9.2` of this repository (worktree `/var/folders/xv/zygc0k2d0ld7547qvntds4gm0000gn/T/tmp.qFXacOczU4/krmhd-v092`; commits 30d5633 and 0259ca5 on bf50605) moves the 512³ runs to GANDALF v0.9.2 and keeps v0.8.1 for everything at 256³ and below. It adds `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py`, which runs P1's driver (`paper/phase-velocity-slices/scripts/run_forced_turbulence.py`) on v0.8.1 and on v0.9.2 on the same 32³ configs and compares the fields, and it records the split in `lab/compute.md`. The PR draft is `studies/05-drain-time/code/gandalf-v0.9.2-pr.md` on the branch. Three Modal apps were deployed from a GANDALF clone at v0.9.2 (`gandalf-krmhd-v092-b200x1`, `-x2`, `-x4`). A scratch v0.9.2 environment is at `/private/tmp/claude-501/s/921319572661/scratchpad/venv092` and the GANDALF clone at `/private/tmp/claude-501/s/921319572661/scratchpad/gandalf`.

The equations are KRMHD as P1's driver integrates them (Alfvénic Elsasser fields and the compressive Hermite hierarchy with the Λ closure, hyper-resistivity η(k⊥/k_max)^{2r}, hypercollisions ν(m/M)^n, white-in-time forcing), as in `paper/phase-velocity-slices/configs/forced_beta0p3_m64.yaml`.

Questions:
1. Does P1's driver on GANDALF v0.9.2 integrate the same equations with the same scheme as on v0.8.1, for the configs this lab runs (M = 2 controls and tails, β_i = 0.3 streaming runs with M up to 64, Λ = √5 and 6.22)? Read the v0.8.1→v0.9.2 changes in GANDALF that the driver touches.
2. Can the cross-version check fail on a wrong solver, and does it cover what a 512³ run would use (the time-step limits, the forcing, the closure, the hypercollisions at large M)?
3. Is anything in the branch, or in using v0.9.2 only for 512³, wrong for the runs it will carry?

Put your scripts in `studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r1/`. You have 15 minutes.

## Report

VERDICT: REFUTED
Round: 1
Change: Commits 30d5633 and 0259ca5 on bf50605 (branch gandalf-v0.9.2). They add `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py`, which runs P1's driver at 32³ under GANDALF v0.8.1 and v0.9.2 and requires the final z+, z- and g to agree to 1e-9 relative. They add the version split (v0.8.1 up to 256³, v0.9.2 on the new b200x1/x2/x4 deployments for 512³) to `lab/compute.md`, and they add the PR draft. The driver and the lock file are unchanged. The solver change under review is the GANDALF move v0.8.1 → v0.9.2: the slice-basis rewrite of lawson_rk4 (#195), the in-place slice path (#186), the cond(P) guard, and the chunked batched inverse FFT (#219).

The refutation is narrow. The GANDALF move passed every check I ran. The one failure is a factor in the new check script's time-stepping-error estimate, which the PR draft quotes.
- File and line: `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py` line 127, `R = 16 / 15 * rel(A0h, A0, k)`. The docstring at line 18 calls this "the Richardson estimate of v0.8.1's time-stepping error".
- The factor: 16/15 = 2^p/(2^p − 1) with p = 4. The scheme is not fourth order. z± use midpoint RK2, and g only sees Φ and Ψ at second order.
- What I measured: z± converge at order 2.02–2.10 with η = ν = 0. With P1's hyper-resistivity (η = 300, r = 2) the order is 1.09–1.23, with identical numbers on both versions.
- The fix: the factor should be 4/3 at second order, or about 2 at the measured first order. So every "time-stepping error" in the script output and in the PR draft (lines 19–22, and the "about 1.6 × 10⁻³" in its argument) is too small by a factor of 1.25 to 1.9.
- What it does not affect: PASS/FAIL. The pass bar is RTOL = 1e-9, and R is only printed.

Terms (GANDALF v0.8.1 → v0.9.2, for the functions the driver calls):
- lawson_rk4 in the slice basis: ∂g/∂t = −{Φ, g} − √β_i(∂z + {Ψ,·})(T g). With T = P diag(λ) P⁻¹ this becomes h_j advected by Φ + √β_i λ_j Ψ, with the streaming integrating factor exp(−i√β_i k_z λ_j dt). I read `_slice_advection_rhs` and `_lawson_rk4_step`.
  - The bracket sign and coefficient are right: c_j = √β λ_j.
  - The k = 0 mode is zeroed and the 2/3 mask is applied.
  - Hyper-collisions exp(−ν(m/M)^n dt) for m ≥ 2 are folded into the rows of P on back-projection. That equals applying them after the back-projection, as v0.8.1 does.
  - Hyper-resistivity exp(−η(k⊥²/k⊥max²)^r dt) uses k⊥max at index (N−1)//3, as before.
- Measured, one step every 2e-3 for 10 steps, 16³, M = 64, Λ = 6.22, β = 0.3, ν = 30√0.5√0.3 with n = 6, η = 300 with r = 2, g weighted towards large m:
  - z± are bitwise equal to v0.8.1, and g differs by 2.6e-14 relative.
  - At Λ = √5: z± bitwise, g 6.7e-15.
- The in-place path (HERMITE_IN_PLACE_ENTRIES = 0, which is what a 512³ M = 64 step takes on a GPU) is bitwise equal to the all-at-once path. I confirmed that the patch switches `advance_in_place`.
- The chunked inverse FFT path (IRFFTN_MAX_ENTRIES = 2N³, the #219 code) differs from the unchunked one by 1.3e-15.
- `_krmhd_rhs_jit` (η = ν = 0), `poisson_bracket_3d` and `compute_streaming_matrix` at M = 64, Λ = 6.22: z± RHS, the bracket and T are bitwise equal across versions, and the g RHS differs by 4.6e-16.
- cond(P) is 1.097 at Λ = 6.22 and 1.384 at Λ = √5 (M = 64). The eigenvalues are real, so neither the #207 guard nor the complex-eigensystem ValueError fires.
- The gandalf_step dispatch for lawson_rk4 has no new default that changes behaviour. hermite_chunk = None and mesh = None, as the driver calls it.

Conservation: With η = ν = 0 the equations conserve E_A = Σ k⊥²(|z+|² + |z−|²)/4 and W = Σ p_m|g_m|². I checked on v0.9.2 at M = 64 to t = 0.02 with dt = 1e-3, 5e-4 and 2.5e-4.
- dW/W = −1.6e-7, −5.2e-9, −1.6e-10, falling fast with dt. The numbers are the same at Λ = √5.
- dE_A/E_A = +1.1e-5, +2.9e-7, −2.3e-7. This last value is not monotone and I did not chase it. z± are bitwise equal to v0.8.1, so this behaviour is v0.8.1's and is not part of the change.

Reality: In every mode at M = 64, Im g(k = 0) = 0 exactly, and the k_x = 0 plane is Hermitian to 1.4e-15. The Nyquist planes lie outside the 2/3 band and are masked. P is real, so each slice stays the transform of a real field.

Convergence: 16³, M = 64, t = 0.04, dt = 2e-3, 1e-3, 5e-4 and 2.5e-4. I report successive differences and the order between them.
- With η = 300 and ν as configured: z+ 8.2e-3, 3.5e-3, 1.6e-3 (orders 1.23, 1.09); g 2.3e-2, 9.8e-3, 4.7e-3 (1.22, 1.06). v0.8.1 gives identical numbers.
- With η = ν = 0: z+ orders 2.10 and 2.02; g order 2.45 at the smallest pair. g at dt = 2e-3 was unstable for this rough state.
- So the scheme is second order without dissipation. The post-step exponential dissipation cuts it to about first order on both versions. That is inherited, not introduced by this change, but it is why the 16/15 factor is wrong.

Checks that can fail:
- The branch's cross-version check: its round-off bar catches any coefficient change against v0.8.1. Planted η × 1.01 and doubled density ε failed it, per the PR, and I agree with the logic. Two weaknesses:
  - It covers M ≤ 8 only, dt_rule "bound" only, the all-at-once path only, and no chunked FFT.
  - It prints the GANDALF versions but does not assert them. If `--new-python` points at a v0.8.1 environment it passes with zero differences. I recommend asserting va == "0.8.1" and vb == "0.9.2".
- My M = 64 cross-version step check can catch a wrong coefficient. A planted ν × 1.01 gives a g difference of 9.2e-4, against 2.6e-14 for the real code. It passed at Λ = 6.22 and at Λ = √5, all-at-once and in place, and with the chunked FFT. This closes the large-M, hyper-collision, Λ and in-place gaps in the branch's check.
- The forcing is covered by the branch's check: z± are bitwise equal in the forced runs, so the same draws are used. The time-step limits are lab code (h1lib/p1lib). Their only GANDALF input is T, which is bitwise equal across versions. The scheme is unchanged to round-off, so `P.LAWSON_RK4_LIMIT` stays valid. That includes dt_rule "exact", which forced_beta0p3_m64.yaml uses.

Not checked:
- Anything on a GPU: float64 cuFFT on a B200, whether the #219 workaround is right on the device, the deployments' contents. I was not to run Modal.
- The mesh path. The driver does not build a mesh.
- A 512³ run.
- The E_A error at dt = 2.5e-4 (above).

An observation I did not verify on a GPU: on one B200 at 512³ the slice step never reaches 2³¹ real entries in one inverse FFT.
- At M = 2 the batch is 3 × 512³ ≈ 4.0e8.
- From M ≥ 15, 14 g-buffers exceed device memory, so the step runs in place with one slice per FFT.
- h1lib's padded limits use single 1024³ = 2³⁰ transforms.

So the 512³ M = 2 smoke on v0.9.2 will not exercise #219. Using v0.9.2 for it is harmless, because the two versions agree to round-off.

Ignored: The commit messages, the PR draft's statement that #195 is "the same scheme, results equal to v0.8.1 to round-off", and its planted-bug results. I checked these claims myself and did not use them as evidence. I also ignored the deployment statements in compute.md: which apps are v0.9.1 or v0.9.2, and the memory sizes.

Everything is in /Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-07-code-reviewer-gandalf-v092-r1/:
- step_compare.py, step_compare_sqrt5.py and compare.py: the cross-version and path checks.
- rhs_compare.py: the RHS, bracket and T check.
- conv.py and conv2.py: convergence. Logs: conv_old_diss.log, conv_new_diss.log, conv_new_ideal.log.
- conserve.py: the invariants.
- The .npz outputs, at 16³.
