# 05_timing-n512-v092_20261207_200119

512³ M = 2 timing stretch (`configs/timing_n512.yaml`, t = 0 → 0.1 from the padded 256³ state) on GANDALF v0.9.2, one B200 (`gandalf-krmhd-v092-b200x1`), main's driver (7997beb). Raw output: Modal volume gandalf-results, `05-drain-time/timing/n512-v092/P1_timing-n512_20261207_200140/`.

Driver's summary: pass; 828 steps, 8,280 a τ_A; dt 1.14–1.26 × 10⁻⁴; 0.328 s a step over the run (0.3375 over steps 400–800, from the log's wall clock: 151 s at step 400, 286 s at step 800); device peak 55.2 GiB; wall 310.8 s in the driver, 331 s in the container.

Against 05_timing-n512-new_20261207_105512 (v0.8.1, `gandalf-krmhd-b200-cu13`, the same driver, config, start state and seeds): 0.440 ± 0.003 s a step over steps 400–800, 828 steps, device peak 55.2 GiB.

Restart files at t = 0.1 compared on Modal's CPU (`code/compare_restarts_modal.py`, call fc-01M991WAQPPX3P69PDT8AY26XQ):

```
t: 0.1 against 0.1; n: 828 against 828
zp: relative difference 0.000e+00 (||ref|| 1.317697e+07)
zm: relative difference 0.000e+00 (||ref|| 1.161387e+07)
g: relative difference 3.667e-15 (||ref|| 3.167925e+07)
```
