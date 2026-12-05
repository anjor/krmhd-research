# Run log

| Run ID | Started | Config | Commit | Hardware | Hours | Outcome | Raw output |
|---|---|---|---|---|---|---|---|
| 05_smoke-n512-s0_20261205_083916 | 2026-12-05 08:39 | `configs/smoke_n512_s0.yaml` | ea9e0f8 | Modal B200 (gandalf-krmhd-b200-cu13) | 0.03 | fail: segmentation fault (return code −11) about 2 min in, after the set-up print and before the first step; no traceback | Modal volume gandalf-results, `05-drain-time/smoke-n512-s0/` |
| 05_smoke-n512-m16_20261205_083916 | 2026-12-05 08:39 | `configs/smoke_n512_m16.yaml` | ea9e0f8 | Modal B200 (gandalf-krmhd-b200-cu13) | 0.03 | fail: segmentation fault (return code −11) about 2 min in, at the same point as the M = 2 test | Modal volume gandalf-results, `05-drain-time/smoke-n512-m16/` |
| 05_diag-n512-s0_20261205_084340 | 2026-12-05 08:43 | `configs/smoke_n512_s0.yaml` (PYTHONFAULTHANDLER=1) | 19e070b | Modal B200 (gandalf-krmhd-b200-cu13) | 0.09 | fail, as intended: segmentation fault located in scipy ARPACK eigsh, called by p1lib.advection_operator_norm through h1lib.exact_slice_radius (dt_rule exact) before the first step | Modal volume gandalf-results, `05-drain-time/diag-n512-s0/` |
| 05_diag-n512-s0-rest_20261205_084340 | 2026-12-05 08:43 | `configs/smoke_n512_s0_rest.yaml` (PYTHONFAULTHANDLER=1) | 19e070b | Modal B200 (gandalf-krmhd-b200-cu13) | 0.11 | fail at step 400, the first exact slice-radius recompute, in the same ARPACK fault; before it, 400 steps at 0.41 s/step with device peak 44.3 GiB | Modal volume gandalf-results, `05-drain-time/diag-n512-s0-rest/` |
