"""Referee C3 r1: sensitivity of r_dir at 64^3 to the window over which T (= <W>/<inj>) is taken on each side.
gamma enters as -ln(T)/3 on each side (route A'), so a change T -> T' shifts gamma by -ln(T'/T)/3."""
import numpy as np, sys
from pathlib import Path
D = Path("/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data")
def ts(name):
    z = np.load(D / name / f"{name}.npz"); return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
def T(name, lo, hi, s0=False):
    s = ts(name); t = s["t"]; sel = (t >= lo) & (t <= hi)
    W = s["pWm"][sel][:, 0] if s0 else s["pWm"][sel].sum(1)
    dt = s["acc_sum_dt"][sel]; inj = s["acc_inj_g"][sel]
    return float(np.sum(W * dt) / dt.sum() / (inj.sum() / dt.sum())), float(t[0]), float(t[-1])
for nm, s0 in (("P1_forced-s0dt_20261126_195653", True), ("P1_forced-beta0p3-m64_20261018_144656", False),
               ("P1_forced-beta0p3-m192_20261110_110132", False)):
    s = ts(nm); tend = float(s["t"][-1])
    for lo, hi in ((3, 103), (tend - 50, tend), (20, 65), (20, 60), (10, 105)):
        print(nm[:28], f"t={lo:.0f}-{hi:.0f}", "T = %.3f" % T(nm, lo, hi, s0)[0], "(run t end %.1f)" % tend)
