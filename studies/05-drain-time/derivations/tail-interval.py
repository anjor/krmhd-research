"""The 95% interval of r that 10 forcing-off tails of 4 tau_A per control can give at 128^3 and 256^3, under the pass
rule of the check-in of 6 December (decision 1(a)), with the errors known on 7 December.

As derivations/tail-count.py: sigma_r / r = sqrt( e_S^2 / (3<gamma>)^2 + e_st^2 ), with, for route A' (the ratio of
tail means T_ps sum D_i(3) / sum W0_i(0)), e_S^2 = x^2/n + e_T^2. Changes from tail-count.py:
  x    the per-tail relative scatter of T_ps D(3)/W0(0) over the 20 tails at 64^3 (runs/pilot-tails-n64-20), not 5;
  e_T  the relative error of T_ps at each N from the critic's round 2 (reviews/2026-12-07-critic-tps-controls-r2.md):
       0.11/2.64 at 128^3 and 0.15/3.17 at 256^3 (jackknife with >= 8 blocks or ACF, upper values);
  the half-width is t_{0.975, dof} sigma_r for a jackknife over 10 blocks of 1 tail (dof 9) or 5 blocks of 2 (dof 4),
  where tail-count.py's "about +-0.15 and +-0.17" took 1.96 sigma_r.
x is assumed to hold at every N, as before.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

STUDY = Path(__file__).resolve().parents[1]
tails = json.loads((STUDY / "runs/pilot-tails-n64-20/tail_sink.json").read_text())
blocks = {v["N"]: v for v in json.loads((STUDY / "runs/age_fit_blocks.json").read_text()).values()}
x = tails["per_tail"]["T_ps D(3)/W0(0)"]["rel_scatter"]
T_ps = {64: (2.043, 0.06), 128: (2.636, 0.11), 256: (3.174, 0.15)}
n = 10

print(f"per-tail scatter of route A' over 20 tails at 64^3: x = {x:.3f}")
for N in (128, 256):
    g, e_st = blocks[N]["mean_gamma"], blocks[N]["err"] / blocks[N]["mean_gamma"]
    e_T = T_ps[N][1] / T_ps[N][0]
    s = float(np.sqrt((x ** 2 / n + e_T ** 2) / (3 * g) ** 2 + e_st ** 2))
    parts = (f"tails {np.sqrt(x ** 2 / n) / (3 * g):.3f}, T_ps {e_T / (3 * g):.3f}, streaming {e_st:.3f}")
    hw = {k: float(student_t.ppf(0.975, k)) * s for k in (9, 4)}
    print(f"{N}^3: <gamma>_st = {g:.3f}, e_T = {e_T:.3f}; sigma_r = {s:.3f} ({parts}); 95% half-width "
          f"{hw[9]:.3f} (10 blocks of 1), {hw[4]:.3f} (5 blocks of 2), {1.96 * s:.3f} (normal)")
