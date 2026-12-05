#!/usr/bin/env python
"""Estimated device memory, time step and cost of the 512^3 options, scaled from P1's measured runs.

Inputs, all measured (paper/phase-velocity-slices/data/<run>/<run>.json, `extra`):
  - 256^3, M = 64 on one B200: 0.825 s/step, 81.1 GiB device memory (docs/run_log.md; out of memory on 80 GB cards);
    64^3, M = 768: 14.0 GiB device peak (paper/phase-velocity-slices/.loop/STATE.md, 2026-11-11);
  - the time-step limits of the beta_i = 0.3 series: dt = min(0.8 dt_slice, 0.4 dt_alfven), with
    dt_alfven = (L/N)/v_perp,max and dt_slice proportional to 1/(N sqrt(M)) (h1lib.make_fast_limits).
Rules (assumptions, stated so they can be checked):
  - memory and the cost of a step are proportional to (M + 1) "field units" plus 2 for z+- (the step time), at fixed N;
    memory per moment at 512^3 is 8 times that at 256^3, and the step time 8 * 9/8 times (FFT N^3 log N);
  - v_perp,max at 512^3 continues its 128^3 -> 256^3 growth (5.37 -> 6.41) by the same factor;
  - 60 tau_A per run (10 for the new small scales to fill in, a 50 tau_A window as in the series), or 40 (a 30 tau_A
    window, block errors about 1.3 times larger);
  - one B200 at $6.25-7.50 an hour (lab/compute.md); multi-GPU overhead not included.
Prints one row per option. Usage, from the repository root: uv run python studies/05-drain-time/analysis/cost_512.py
"""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "paper" / "phase-velocity-slices" / "data"
R128 = "P1_forced-beta0p3-n128_20261018_184515"
R256 = "P1_forced-beta0p3-n256_20261031_115113"
MEM_256_M64 = 81.1           # GiB, 256^3, M = 64
MEM_64_M768 = 14.0           # GiB, 64^3, M = 768
PRICE = (6.25, 7.50)         # $ per B200-hour
# measured at 512^3 on one B200 (run 05_diag-n512-s0-rest_20261205_084340, from rest, 400 steps, M = 2):
MEAS_512_S0 = dict(s_per_step=0.41, mem=44.3)


def extra(run: str) -> dict:
    return json.load(open(DATA / run / f"{run}.json"))["extra"]


def main() -> None:
    e128, e256 = extra(R128), extra(R256)
    L256 = e256["dt_limits_last"]
    # memory per moment at 512^3: two estimates (256^3 M = 64 and 64^3 M = 768), scaled by N^3
    per_m = [MEM_256_M64 / 65 * 8, MEM_64_M768 / 769 * 512]
    # seconds per field unit per step at 512^3 on one B200
    unit = e256["s_per_step"] / (65 + 2) * 8 * 9 / 8
    vp512 = L256["v_perp_max"] * L256["v_perp_max"] / e128["dt_limits_last"]["v_perp_max"]
    dtA = 0.4 * (1 / 512) / vp512
    print(f"memory per Hermite moment at 512^3: {per_m[0]:.1f} GiB (from 256^3) or {per_m[1]:.1f} GiB (from 64^3, M = 768)")
    print(f"step time per field unit at 512^3 on a B200: {unit:.3f} s; v_perp,max at 512^3 ~ {vp512:.2f}; "
          f"0.4 dt_alfven = {dtA:.2e}")
    print("option                          M   memory GiB   dt        steps/tau_A  s/step  B200-h (60 tau_A)  $ (60)        $ (40)")
    for name, M, s in (("streaming, as the series", 64, 0.3 ** 0.5), ("streaming, smallest faithful M", 32, 0.3 ** 0.5),
                       ("streaming, fits one B200?", 16, 0.3 ** 0.5), ("passive-scalar control", 2, 1e-4)):
        mem = [p * (M + 1) for p in per_m]
        dts = 0.8 * L256["dt_slice_exact"] / 2 * (64 / M) ** 0.5 if s > 0.01 else float("inf")
        dt = min(dts, dtA)
        steps = 1 / dt
        sps = unit * (M + 1 + 2)
        h60 = 60 * steps * sps / 3600
        print(f"{name:30s} {M:3d}  {min(mem):4.0f}-{max(mem):4.0f}   {dt:.2e}  {steps:9.0f}  {sps:6.2f}  {h60:10.0f}"
              f"        {h60 * PRICE[0]:6.0f}-{h60 * PRICE[1]:<6.0f}  {h60 * 40 / 60 * PRICE[0]:5.0f}-{h60 * 40 / 60 * PRICE[1]:.0f}")
    h = 60 / dtA * MEAS_512_S0["s_per_step"] / 3600
    print(f"passive-scalar control, measured at 512^3: {MEAS_512_S0['s_per_step']} s/step, {MEAS_512_S0['mem']} GiB "
          f"({MEAS_512_S0['mem'] / 5:.1f} GiB per field); 60 tau_A: {h:.0f} B200-h, ${h * PRICE[0]:.0f}-{h * PRICE[1]:.0f}; "
          f"40 tau_A: ${h * 40 / 60 * PRICE[0]:.0f}-{h * 40 / 60 * PRICE[1]:.0f}")
    # cheaper points of the same series at 256^3 and 128^3 (passive-scalar control) and the eta scan at 256^3, M = 64
    for name, N, M, tau, ref in (("passive-scalar control, 256^3", 256, 2, 60, e256), ("passive-scalar control, 128^3", 128, 2, 60, e128),
                                 ("eta scan point, 256^3, M = 64", 256, 64, 40, e256)):
        L = ref["dt_limits_last"]
        dts = 0.8 * L["dt_slice_exact"] if M == 64 else float("inf")
        dt = min(dts, 0.4 * L["dt_alfven"])
        sps = ref["s_per_step"] / 67 * (M + 3)
        if N == 128:
            sps = max(sps, 0.05)   # small grids are not compute-bound (64^3, M = 2 took 0.055 s/step)
        h = tau / dt * sps / 3600
        print(f"{name:32s} dt {dt:.2e}, {sps:.3f} s/step, {tau} tau_A: {h:5.1f} B200-h, ${h * PRICE[0]:.0f}-{h * PRICE[1]:.0f}")


if __name__ == "__main__":
    main()
