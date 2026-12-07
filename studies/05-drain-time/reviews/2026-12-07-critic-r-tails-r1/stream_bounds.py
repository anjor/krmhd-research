"""Critic r1: does the streaming <gamma>_0-3 at 128^3 and 256^3 move when the fit's parameter bounds are relaxed?"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT = Path("/Users/anjor/repos/anjor/krmhd-research")
sys.path.insert(0, str(ROOT / "paper/phase-velocity-slices/analysis"))
sys.path.insert(0, str(ROOT / "paper/phase-velocity-slices/scripts"))
import h1_age_model as AM, p1lib as P
acc = P.load_config(str(ROOT / "paper/phase-velocity-slices/configs/h1_acceptance.yaml"))
for rid in ["P1_forced-beta0p3-n128_20261018_184515", "P1_forced-beta0p3-n256_20261031_115113"]:
    d = AM.load(rid, acc); t, Eb = AM.green(d); mf = np.arange(1, d["M"] // 2 + 1); q = d["q"]
    def resid(prm):
        W, D = AM.steady(t, Eb, AM.gamma_of(t, prm)); return np.log(D[mf] / W[mf]) - np.log(q[mf])
    th = np.linspace(0, 3, 3001)
    for ub in ([3, 3, 20], [50, 50, 2000]):
        f = least_squares(resid, x0=[0.35, 0.65, 1.0], bounds=([0, 0, 0.01], ub))
        print(d["N"], ub, np.round(f.x, 4), "<gamma>_0-3 =", round(float(np.trapezoid(AM.gamma_of(th, f.x), th) / 3), 4), "cost", f.cost)
    # linear model gamma = a + b theta, as an alternate form
    def resid_lin(p):
        g = np.maximum(p[0] + p[1] * t, 0)
        W, D = AM.steady(t, Eb, g); return np.log(D[mf] / W[mf]) - np.log(q[mf])
    f = least_squares(resid_lin, x0=[0.1, 0.1])
    print(d["N"], "linear", np.round(f.x, 4), "<gamma>_0-3 =", round(f.x[0] + 1.5 * f.x[1], 4), "cost", f.cost)
