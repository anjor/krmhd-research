"""Cost of a 512^3 passive-scalar control (M = 2, 90 or 60 tau_A, one B200), from the measured whole-run wall times.

Inputs (measured, 6 December 2026): the 128^3 and 256^3 controls' steps and wall times (data/controls/*/<run>.json,
'extra': n_steps, wall_s, s_per_step = the timed GANDALF step only) and the 512^3 timed step of 5 December (0.41 s,
journal 2026-12-05, from rest). Rules: the steps per tau_A grow from 256^3 to 512^3 by the 128^3 -> 256^3 factor;
the whole-run wall per step is the timed step times the overhead factor measured at 128^3 and at 256^3 (the range).
B200 at $6.25-7.50 an hour (lab/compute.md).
"""
import json
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
RUNS = {128: "P1_control-s0-n128_20261206_005703", 256: "P1_control-s0-n256_20261206_005701"}
T512_TIMED = 0.41
e = {N: json.loads((STUDY / f"data/controls/{r}/{r}.json").read_text())["extra"] for N, r in RUNS.items()}
spt = {N: e[N]["n_steps"] / 90.0 for N in e}
ovh = {N: e[N]["wall_s"] / e[N]["n_steps"] / e[N]["s_per_step"] for N in e}
for N in e:
    print(f"{N}^3: {spt[N]:.0f} steps/tau_A, timed {e[N]['s_per_step']:.4f} s/step, whole run {e[N]['wall_s'] / e[N]['n_steps']:.4f} s/step "
          f"(overhead x{ovh[N]:.2f}), {e[N]['wall_s'] / 3600:.2f} h for 90 tau_A")
s512 = spt[256] * spt[256] / spt[128]
for tau in (90, 60):
    h = [s512 * tau * T512_TIMED * o / 3600 for o in sorted(ovh.values())]
    print(f"512^3, {tau} tau_A: {s512:.0f} steps/tau_A, {h[0]:.0f}-{h[1]:.0f} B200-hours, ${h[0] * 6.25:,.0f}-{h[1] * 7.50:,.0f}")
