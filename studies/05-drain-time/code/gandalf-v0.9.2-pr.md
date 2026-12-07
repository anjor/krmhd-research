Approved at the 05-drain-time check-in of 7 December 2026 (2), decision 4(a): move the 512³ path to GANDALF v0.9.2, the first release whose GPU inverse FFT is right at 2³¹ or more real output entries (GANDALF #219), and keep v0.8.1 for the study's runs at 256³ and below.

What changes:
- `pyproject.toml` and `uv.lock` are unchanged: the repository keeps v0.8.1. Every run up to 256³ uses it, along with the laptop analyses, P1's derivation suites, the A100 and B200 deployments in use, and the accepted claims (C1, C2, P1's results). Moving the lock would put all of those on another version. A uv project locks one version of a package, and a 512³ run takes GANDALF from its Modal image and the driver from this repository, so the 512³ path does not need v0.9.2 in the lock.
- `lab/compute.md`: names the two versions and the v0.9.2 deployments, gives their deploy commands, and says not to use the v0.9.1 deployments (`gandalf-krmhd-b200x1`, `-b200x4`), which have the #219 bug. It also notes that P1's driver does not yet build a device mesh.
- `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py` (new): runs P1's driver at 32³ under v0.8.1 and v0.9.2 and compares the final fields.
- On Modal, deployed from a GANDALF clone at v0.9.2 with JAX 0.9.1 and `jax[cuda13]` (as `gandalf-krmhd-b200x4` was): `gandalf-krmhd-v092-b200x1` (one B200, 64 GiB host), `-b200x2` (two B200s, 160 GiB) and `-b200x4` (four B200s, 160 GiB). Nothing has run on them.

GANDALF's API, v0.8.1 against v0.9.2, for what P1's scripts call:
- `gandalf_step`, `KRMHDState`, `poisson_bracket_3d`, `force_alfven_modes`, `force_hermite_moments`, `gaussian_white_noise_fourier`, `gaussian_white_noise_fourier_perp_lowkz`, `_mode_to_wavenumber`, `compute_streaming_matrix`, `KRMHDFields` and `_krmhd_rhs_jit` all exist with the same arguments.
- `_gaussian_white_noise_fourier_perp_lowkz_jit`, the private core that the new driver traces, is unchanged byte for byte.
- `_gaussian_white_noise_fourier_jit` (the isotropic generator) now casts its scale to the noise dtype, which changes nothing in float64.
- #195 advances `lawson_rk4` in the slice basis. Its pull request says this is the same scheme, with results equal to v0.8.1 to round-off. It now raises `ValueError` when the streaming eigensystem is complex (Λ < 1). P1's configs use Λ = √5 and Λ = 6.22.
- #207 refuses an eigenvector matrix with cond(P) > 10³. At M = 64 and Λ = 6.22, cond(P) = 1.10.

The check (on the laptop's CPU, in float64; v0.9.2 in a separate uv environment with JAX 0.9.1 and numpy 2.4.3, the same as the repository's):

```
PASS case bound (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.0e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.1e-04); g: forced 4.5e-16, unforced 1.1e-15 (time-stepping error 3.9e-04)
PASS case tail (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.4e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.9e-04); g: forced 1.1e-15, unforced 1.2e-15 (time-stepping error 8.4e-04)
PASS case tail-alfven-off (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.0e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.1e-04); g: forced 4.3e-16, unforced 1.0e-15 (time-stepping error 8.9e-04)
PASS case streaming (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.0e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.1e-04); g: forced 7.4e-16, unforced 1.1e-15 (time-stepping error 7.0e-04)
exit 0
```

The bar is 10⁻⁹ relative, as in `test_driver_equivalence.py`, because #195 states that the scheme is the same to round-off. The time-stepping error printed beside it is v0.8.1's own, measured without the forcing at dt and dt/2. A first version of the check judged the difference against four times that error, which is about 1.6 × 10⁻³. With η planted 1.01 times too large in the v0.9.2 runs, that version passed: the planted bug gave differences of 1.3–3.4 × 10⁻⁴. So it could not see a 1% change in η, and the bar is now round-off.

Planted bugs, each in a scratch copy of the check, in the v0.9.2 runs only (cases bound and streaming):

```
η × 1.01 in the v0.9.2 runs:
FAIL case bound (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 1.3e-04, unforced 3.3e-04 (time-stepping error 4.0e-04)  <- over; zm: forced 1.7e-04, unforced 3.1e-04 (time-stepping error 4.1e-04)  <- over; g: forced 2.1e-04, unforced 3.4e-04 (time-stepping error 3.9e-04)  <- over
FAIL case streaming (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 1.3e-04, unforced 3.3e-04 (time-stepping error 4.0e-04)  <- over; zm: forced 1.7e-04, unforced 3.1e-04 (time-stepping error 4.1e-04)  <- over; g: forced 2.2e-04, unforced 3.5e-04 (time-stepping error 7.0e-04)  <- over
exit 1

Density forcing's eps doubled in the v0.9.2 runs:
FAIL case bound (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.0e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.1e-04); g: forced 4.1e-01, unforced 1.1e-15 (time-stepping error 3.9e-04)  <- over
FAIL case streaming (GANDALF 0.9.2 against 0.8.1, limit 1e-09): zp: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.0e-04); zm: forced 0.0e+00, unforced 0.0e+00 (time-stepping error 4.1e-04); g: forced 4.1e-01, unforced 1.1e-15 (time-stepping error 7.0e-04)  <- over
exit 1
```

What stays on v0.8.1: the repository's environment, `gandalf-krmhd`, `gandalf-krmhd-b200-cu13`, and every run of study 05 and of P1 up to 256³.

Not in this pull request: a device mesh in P1's driver. Until it builds one (`Mesh(jax.devices(), ("slices",))`, g split along k_z before the first step, `mesh=` passed to `gandalf_step`, as in GANDALF's `docs/multi_gpu_slices.md`), the driver uses one GPU of a multi-GPU deployment, and 512³ at M = 64 does not fit on one B200. That change to the driver needs its own check and code review.

Next measurements on the new deployments (not run; each needs its intent and a row in `studies/05-drain-time/runs.md` first):
1. The 512³ M = 2 smoke of `configs/timing_n512.yaml` on v0.9.2, one B200, from the padded 256³ state. On v0.8.1 it took 0.12 h: about $1.
   `uv run python studies/05-drain-time/code/modal_once.py gandalf-krmhd-v092-b200x1 studies/05-drain-time/configs/timing_n512.yaml 05-timing/n512-v092`
2. The 512³, M = 64 solver step on v0.9.2, two and four B200s, with GANDALF's benchmark from the clone at v0.9.2. In #218 on v0.9.1 it took 1,471 ms on two and 819 ms on four, in place. On two GPUs it costs about 10% less per step in GPU-hours. About 6 minutes of four B200s: about $3.
   `cd <GANDALF clone at v0.9.2> && uv run --project <this repository> python scripts/modal_submit.py script --app gandalf-krmhd-v092-b200x4 --project-dir . --include scripts/multidevice_benchmark.py --script scripts/multidevice_benchmark.py --output-subdir multigpu_v092_n512_m64 --env JAX_PLATFORMS=cuda,XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 --args "--n 512 --M 64 --devices 2 4 --steps 5 --rounds 3 --out {output_dir}"`
