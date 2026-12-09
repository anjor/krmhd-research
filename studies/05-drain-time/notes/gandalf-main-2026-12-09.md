# GANDALF's main on 9 December 2026: what this repo needs to update

Asked at the check-in of 9 December: "see the latest changes to gandalf and assess what we need to update in this repo."

## What changed

There has been no release since v0.9.2 (5 December). On 9 December, 13 pull requests were merged into main (#224–#240), from an efficiency pass. They are unreleased. Open issues: #241 (leftover small defects), #233 (v_A ignored by the step), #215 (in-place IMEX memory).

- **Fixes.**
  - #224: `initialize_hermite_moments` now uses the default complex dtype. The values are unchanged.
  - #228 (issue #226): the |k|-band Alfvén forcing (`gandalf_forcing_fourier`, `force_alfven_modes_gandalf`) forced the k⊥ = 0 modes (0, 0, ±n_z) at about 1e10. It now leaves them out.
  - #240 (issue #234) fixes several defects:
    - `energy()` found the Nyquist plane wrongly at Lx ≠ 2π;
    - `spectral_pad_and_ifft` counted the Nyquist plane twice;
    - the specific-mode forcing accepted k⊥ = 0 and drew in single precision;
    - `compute_streaming_matrix` returned a writable cached array.
- **Speed and memory.**
  - #229 keeps g moment-major inside the step kernels (lawson_rk4 at 64³, M = 32: 7% faster on the M1 Pro).
  - #231 fuses the Elsasser nonlinearity (fewer FFTs a step).
  - #232 makes checkpoint writes faster.
  - #237 lets the IMEX schemes split over several GPUs; before this only lawson_rk4 could.
  - #238 cuts the in-place imex_ars343 memory.
- **API.**
  - #225 deletes about 1,800 lines of unused library code.
  - #236 and #239 refactor the solver: one scheme dispatch, and the kernels take only the arguments they read.
  - #240 makes some breaking changes:
    - `initialize_alfven_wave` arguments are renamed;
    - `initialize_hermite_moments` drops `v_th`, and its arguments after M become keyword-only;
    - `initial_condition` becomes a typed union;
    - `KRMHDState.time` becomes a pytree leaf.

## What it means for our results: nothing to redo

- **Forcing (#226/#228).** All 130 configs of P1 and Study 05 force with the `perp_lowkz` generator (k⊥ L/2π in [n_min, n_max]). It never touches k⊥ = 0. The run records say so: `alfven_entries_kperp0: 0` and `density_entries_kperp0: 0` (for example `P1_forced-beta0p3-m64_20261018_144656.json` and `P1_forced-s0dt_20261126_195653.json`). The one config that uses the |k|-band generator is a code-reviewer variant, not a run.
  - The affected path is `shared/alfven_forcing.py`, whose default mode is `gandalf_shell`. Studies 02 and 03 used it, and both are closed.
  - Those runs carried k⊥ = 0 Φ modes of about 1e10 that the forcing kept pushing. These modes have no perpendicular gradient, so the brackets, the energies (weighted by k⊥²) and the dissipation never saw them. Anything that read φ or A∥ directly did see them: max|φ|, real-space fields, field-line following.
- **`energy()` and `spectral_pad_and_ifft` (#240).** Our box has L = 1, so the old `energy()` never found a Nyquist plane. For a dealiased state that plane is zero anyway. The PR states that dealiased states are bitwise unchanged under both fixes.
- **The other fixes.**
  - We use no specific-mode forcing.
  - `initialize_hermite_moments` appears only in Study 02 and `shared/hermite_seed.py`, and its values are unchanged.
  - Our callers of `compute_streaming_matrix` copy it with `np.array` or never write to it.
  - #241's single-precision band noise changes only the noise realisation. Our driver accounts the increment it actually adds.
  - #241's symmetry tolerance matters only for Λ above about 1e5. Ours are at most about 39.

## What a bump past v0.9.2 would break

Nothing breaks while we stay pinned: v0.8.1 up to 256³ and v0.9.2 at 512³. A future release would break the following:

- **P1's driver.** `paper/phase-velocity-slices/scripts/p1lib.py`, which `run_forced_turbulence.py` imports, calls the private `_krmhd_rhs_jit(KRMHDFields(...), kx, ky, kz, mask, 0.0, 1.0, beta, 0.0, Lam, …)` positionally (lines 826 and 832). #239 removes v_A and ν from that signature, and #229 makes `KRMHDFields.g` moment-major. Both break the call. The public `krmhd_rhs` keeps its signature, so it is the place to port to.
- **About a dozen of P1's derivation checks** call private internals (`_krmhd_rhs_jit`, `KRMHDFields`, `_fields_from_state`, `_IMEX_GAMMA`, `_gandalf_step_imex222_jit`, `imex_solve`, `factor_imex_operator`): `derivations/dynamics/dcore.py`, `d02_frozen_line.py`, `derivations/truncated/t7a_cfl_slices.py`, `t7b_imex_order.py`, and `derivations/review/…/c00_core.py`, `c01_…`, `c05_imex.py`, `c07_imex.py`. `build_implicit_operator`, used in `t2`, `t4`, `t6` and `c09`, needs checking too.
- **`shared/hermite_seed.py`** passes keywords, so it survives the keyword-only change. Study 02's scripts would need checking only if they were run again.

## What it would buy

All of our configs use lawson_rk4. The gains that apply to it are #229, #231 and #232, so perhaps 10–30% a step; this is not measured on GPUs for our case. #237 and #238 are IMEX-only.

The gains matter for the parked 512³ runs, not for 64³–256³ work. The 512³ M = 64 run also needs P1's driver to build a device mesh, as `STATE.md` records.

## Recommendation

1. Change nothing now. Keep v0.8.1 for everything up to 256³, including the scalar runs proposed in decision 3 of `check-ins/2026-12-08-2.md`. P1's runs, its numbers check and its derivation checks are all on v0.8.1, and you are reviewing it. Main is unreleased.
2. When a release is wanted, for 512³ or for speed, the bump is one branch and one PR:
   - port `p1lib.py`'s two RHS calls to the public `krmhd_rhs`, and the derivation checks off the private internals;
   - run `paper/phase-velocity-slices/scripts/test_gandalf_cross_version.py` against v0.8.1;
   - redeploy the Modal apps at the release;
   - update `lab/compute.md`.

   Cost: about one session, plus a code-reviewer round.
3. Optional, small: make `shared/alfven_forcing.py` refuse `gandalf_shell` at our pin, or mask k⊥ = 0, so that no new study picks up the 1e10 modes. It is code outside a study, so it needs a branch and a PR. No live study uses it.
