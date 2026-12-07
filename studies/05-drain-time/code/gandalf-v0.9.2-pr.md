Approved at the 05-drain-time check-in of 7 December 2026 (2), decision 4(a): move the 512³ path to GANDALF v0.9.2, the first release whose GPU inverse FFT is right at 2³¹ or more real output entries (GANDALF #219), and keep v0.8.1 for the study's runs at 256³ and below.

What changes:
- `pyproject.toml` and `uv.lock` are unchanged: the repository keeps v0.8.1. Every run up to 256³ uses it, along with the laptop analyses, P1's derivation suites, the A100 and B200 deployments in use, and the accepted claims (C1, C2, P1's results). Moving the lock would put all of those on another version. A uv project locks one version of a package, and a 512³ run takes GANDALF from its Modal image and the driver from this repository, so the 512³ path does not need v0.9.2 in the lock.
- `lab/compute.md`: names the two versions and the v0.9.2 deployments, gives their deploy commands, and says not to use the v0.9.1 deployments (`gandalf-krmhd-b200x1`, `-b200x4`), which have the #219 bug. It also notes that P1's driver does not yet build a device mesh.
- `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py` (new): runs P1's driver under v0.8.1 and v0.9.2 and compares the final fields. It covers four 32³ cases (M = 2 from rest, two tails, and β_i = 0.3 at M = 8) and, with `--m64-state`, 10 steps of P1's 64³ β_i = 0.3, M = 64 run (Λ = 6.22, dt_rule exact) from one of its saved states, also through the in-place slice step and the chunked inverse FFT that a 512³ step takes on a GPU. It fails when the environments are not GANDALF 0.8.1 and 0.9.2, and when a GPU-path variant does not take its path.
- On Modal, deployed from a GANDALF clone at v0.9.2 with JAX 0.9.1 and `jax[cuda13]` (as `gandalf-krmhd-b200x4` was): `gandalf-krmhd-v092-b200x1` (one B200, 64 GiB host), `-b200x2` (two B200s, 160 GiB) and `-b200x4` (four B200s, 160 GiB). Two measurements have run on them (below).

GANDALF's API, v0.8.1 against v0.9.2, for what P1's scripts call:
- `gandalf_step`, `KRMHDState`, `poisson_bracket_3d`, `force_alfven_modes`, `force_hermite_moments`, `gaussian_white_noise_fourier`, `gaussian_white_noise_fourier_perp_lowkz`, `_mode_to_wavenumber`, `compute_streaming_matrix`, `KRMHDFields` and `_krmhd_rhs_jit` all exist with the same arguments.
- `_gaussian_white_noise_fourier_perp_lowkz_jit`, the private core that the new driver traces, is unchanged byte for byte.
- `_gaussian_white_noise_fourier_jit` (the isotropic generator) now casts its scale to the noise dtype, which changes nothing in float64.
- #195 advances `lawson_rk4` in the slice basis. Its pull request says this is the same scheme, with results equal to v0.8.1 to round-off. It now raises `ValueError` when the streaming eigensystem is complex (Λ < 1). P1's configs use Λ = √5 and Λ = 6.22.
- #207 refuses an eigenvector matrix with cond(P) > 10³. At M = 64 and Λ = 6.22, cond(P) = 1.10.

The check (all outputs below from the committed script at a4a0109; on the laptop's CPU, in float64; v0.9.2 in a separate uv environment with JAX 0.9.1 and numpy 2.4.3, the same as the repository's; the M = 64 case from `paper/phase-velocity-slices/data/P1_forced-beta0p3-m64_20261018_144656/snap_003.npz`):

```
PASS case bound (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.5e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.6e-04); g: forced 4.5e-16, unforced 1.1e-15 (time-stepping error 7.4e-04)
PASS case tail (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 8.2e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 9.3e-04); g: forced 1.1e-15, unforced 1.2e-15 (time-stepping error 1.6e-03)
PASS case tail-alfven-off (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.6e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.6e-04); g: forced 4.3e-16, unforced 1.0e-15 (time-stepping error 1.7e-03)
PASS case streaming (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.5e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.6e-04); g: forced 7.4e-16, unforced 1.1e-15 (time-stepping error 1.3e-03)
PASS case m64 (64^3, M = 64, Lambda = 6.22, dt_rule exact, from snap_003.npz; GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 8.0e-05); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 3.5e-05); g: forced 1.6e-15, unforced 1.7e-15 (time-stepping error 2.1e-04)
  plain v0.9.2 run: 0 in-place decisions, largest inverse-FFT batch 65
PASS case m64-in-place (GANDALF 0.9.2, KH.HERMITE_IN_PLACE_ENTRIES = 0, against v0.8.1's forced run): zp 0.0e+00; zm 0.0e+00; g 1.6e-15; 1 in-place decisions, largest inverse-FFT batch 1
PASS case m64-fft-chunk (GANDALF 0.9.2, KS.IRFFTN_MAX_ENTRIES = 2 * 64**3, against v0.8.1's forced run): zp 0.0e+00; zm 0.0e+00; g 1.6e-15; 0 in-place decisions, largest inverse-FFT batch 2
exit 0
```

The bar is 10⁻⁹ relative, as in `test_driver_equivalence.py`, because #195 states that the scheme is the same to round-off. The time-stepping error printed beside it is v0.8.1's own, measured without the forcing at dt and dt/2, as R = 2 d(dt/2, dt): the first-order Richardson estimate. The scheme is second order without dissipation and 1.06–1.23 with P1's hyper-resistivity, on both versions (code reviewer, round 1). A first version of the check judged the difference against four times that error, which it then estimated with a fourth-order factor (16/15 instead of 2) at about 1.6 × 10⁻³. With η planted 1.01 times too large in the v0.9.2 runs, that version passed: the planted bug gave differences of 1.3–3.4 × 10⁻⁴. So it could not see a 1% change in η, and the bar is now round-off.

The probe in the M = 64 case counts the steps GANDALF traces in place and records the largest batch handed to the inverse FFT. The plain v0.9.2 run takes neither path (no in-place decision, a batch of 65), the in-place variant traces its step in place (batches of 1), and the chunked variant splits the batch into groups of 2.

Planted bugs, each in a scratch copy of the check (scripts and configs copied), in the v0.9.2 runs only:

```
η × 1.01 in the v0.9.2 runs (cases bound, streaming and m64):
FAIL case bound (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 1.3e-04, unforced 3.3e-04 (time-stepping error 7.5e-04)  <- over; zm: forced 1.7e-04, unforced 3.1e-04 (time-stepping error 7.6e-04)  <- over; g: forced 2.1e-04, unforced 3.4e-04 (time-stepping error 7.4e-04)  <- over
FAIL case streaming (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 1.3e-04, unforced 3.3e-04 (time-stepping error 7.5e-04)  <- over; zm: forced 1.7e-04, unforced 3.1e-04 (time-stepping error 7.6e-04)  <- over; g: forced 2.2e-04, unforced 3.5e-04 (time-stepping error 1.3e-03)  <- over
FAIL case m64 (64^3, M = 64, Lambda = 6.22, dt_rule exact, from snap_003.npz; GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 2.3e-05, unforced 2.1e-05 (time-stepping error 8.0e-05)  <- over; zm: forced 1.8e-05, unforced 1.7e-05 (time-stepping error 3.5e-05)  <- over; g: forced 1.2e-04, unforced 1.2e-04 (time-stepping error 2.1e-04)  <- over
  plain v0.9.2 run: 0 in-place decisions, largest inverse-FFT batch 65
FAIL case m64-in-place (GANDALF 0.9.2, KH.HERMITE_IN_PLACE_ENTRIES = 0, against v0.8.1's forced run): zp 2.3e-05; zm 1.8e-05; g 1.2e-04; 1 in-place decisions, largest inverse-FFT batch 1
FAIL case m64-fft-chunk (GANDALF 0.9.2, KS.IRFFTN_MAX_ENTRIES = 2 * 64**3, against v0.8.1's forced run): zp 2.3e-05; zm 1.8e-05; g 1.2e-04; 0 in-place decisions, largest inverse-FFT batch 2
exit 1

The expected new version set to 0.9.1 (case bound):
FAIL case bound (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.5e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.6e-04); g: forced 4.5e-16, unforced 1.1e-15 (time-stepping error 7.4e-04)  <- versions 0.8.1 and 0.9.2, expected 0.8.1 and 0.9.1
exit 1

Each variant's constant set so that its path is not taken (HERMITE_IN_PLACE_ENTRIES = 2**62, IRFFTN_MAX_ENTRIES = 2**31 - 1):
PASS case bound (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.5e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 7.6e-04); g: forced 4.5e-16, unforced 1.1e-15 (time-stepping error 7.4e-04)
PASS case m64 (64^3, M = 64, Lambda = 6.22, dt_rule exact, from snap_003.npz; GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 8.0e-05); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 3.5e-05); g: forced 1.6e-15, unforced 1.7e-15 (time-stepping error 2.1e-04)
  plain v0.9.2 run: 0 in-place decisions, largest inverse-FFT batch 65
FAIL case m64-in-place (GANDALF 0.9.2, KH.HERMITE_IN_PLACE_ENTRIES = 2**62, against v0.8.1's forced run): zp 0.0e+00; zm 0.0e+00; g 1.6e-15; 0 in-place decisions, largest inverse-FFT batch 65  <- path not taken
FAIL case m64-fft-chunk (GANDALF 0.9.2, KS.IRFFTN_MAX_ENTRIES = 2**31 - 1, against v0.8.1's forced run): zp 0.0e+00; zm 0.0e+00; g 1.6e-15; 0 in-place decisions, largest inverse-FFT batch 65  <- path not taken
exit 1
```

What stays on v0.8.1: the repository's environment, `gandalf-krmhd`, `gandalf-krmhd-b200-cu13`, and every run of study 05 and of P1 up to 256³.

Not in this pull request: a device mesh in P1's driver. Until it builds one (`Mesh(jax.devices(), ("slices",))`, g split along k_z before the first step, `mesh=` passed to `gandalf_step`, as in GANDALF's `docs/multi_gpu_slices.md`), the driver uses one GPU of a multi-GPU deployment, and 512³ at M = 64 does not fit on one B200. That change to the driver needs its own check and code review.

Code review (labstack's code reviewer, two rounds, records in `studies/05-drain-time/reviews/`):
- Round 1, REFUTED (`2026-12-07-code-reviewer-gandalf-v092-r1.md`), on one point: the check printed its time-stepping error with a fourth-order Richardson factor, while the scheme is second order without dissipation and about first order with P1's hyper-resistivity. It found the GANDALF move itself equal to round-off at M = 64, Λ = 6.22 and √5, in place and with the chunked FFT. Fixed in a4a0109, which also asserts the versions and adds the M = 64 case and its probe.
- Round 2, SUPPORTED (`2026-12-07-code-reviewer-gandalf-v092-r2.md`). It reran the committed check, measured the order on the M = 64 case (1.52, 1.16, 1.00 for z+, z−, g), and planted ν × 1.01 and Λ × 1.01, which fail by 4.6 and 4.9 decades. It asked for a comparison on the GPU, which the CPU check cannot make.

Measured on the new deployments (rows in `studies/05-drain-time/runs.md`, journal of 7 December):
1. `05_timing-n512-v092_20261207_200119`: the 512³ M = 2 stretch of `studies/05-drain-time/configs/timing_n512.yaml` on `gandalf-krmhd-v092-b200x1`, against the same stretch on v0.8.1 (`05_timing-n512-new_20261207_105512`, same driver, config, start state and seeds). The restart files at t = 0.1 agree: z± equal (0.0), g 3.7 × 10⁻¹⁵, the same 828 steps. A step takes 0.338 s against 0.440 on v0.8.1, at the same device peak of 55.2 GiB.
2. `05_bench-n512-m64-v092_20261207_200142`: GANDALF's `scripts/multidevice_benchmark.py` at v0.9.2, 512³ M = 64, in place, on `gandalf-krmhd-v092-b200x4`: 1,471.9 ms a step on two B200s and 820.0 ms on four, as #218 measured on v0.9.1.

Neither engages #219's chunked FFT: at 512³ on one B200 the M = 2 batch is 3 · 512³ < 2³¹, and the M = 64 step runs in place, one slice per transform.
