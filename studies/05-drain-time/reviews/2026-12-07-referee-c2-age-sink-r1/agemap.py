"""Referee check: sensitivity of the streaming <gamma> over ages 0-3 to the m -> age map. The streaming speed s in
P1's linear Green's functions is scaled by f, which rescales every model age by 1/f; gamma(theta) is refitted to the
measured D_perp(m)/W(m), 1 <= m <= M/2, and its mean over 0-3 recomputed. Reads saved diagnostics only."""
import sys, math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT = Path("/Users/anjor/repos/anjor/krmhd-research")
sys.path.insert(0, str(ROOT / "paper/phase-velocity-slices/analysis"))
sys.path.insert(0, str(ROOT / "paper/phase-velocity-slices/scripts"))
import h1_age_model as AM
import p1lib as P
RUNS = {128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113",
        64: "P1_forced-beta0p3-m64_20261018_144656"}
acc = P.load_config(str(ROOT / "paper/phase-velocity-slices/configs/h1_acceptance.yaml"))
for N in [int(a) for a in sys.argv[1:]]:
    d0 = AM.load(RUNS[N], acc)
    for f in [0.8, 1.0, 1.25]:
        d = dict(d0); d["beta"] = d0["beta"] * f * f
        t, Eb = AM.green(d)
        mf = np.arange(1, d["M"] // 2 + 1)
        res = lambda p: np.log(AM.steady(t, Eb, AM.gamma_of(t, p))[1][mf] / AM.steady(t, Eb, AM.gamma_of(t, p))[0][mf]) - np.log(d["q"][mf])
        fit = least_squares(res, x0=[0.3, 0.6, 1.0], bounds=([0, 0, 0.01], [10, 10, 100]))
        th = np.linspace(0, 3, 3001)
        mg = np.trapezoid(AM.gamma_of(th, fit.x), th) / 3
        print(f"N={N} f={f}: params {np.round(fit.x,3)}, rms_ln {np.sqrt(np.mean(fit.fun**2)):.3f}, <gamma>_0-3 = {mg:.4f}", flush=True)
