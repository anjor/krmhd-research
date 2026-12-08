"""Sensitivity of <gamma_perp> (route A', pooled T_st for M = 192) to the rate-window half-width and the age grid."""
import glob, sys
import numpy as np
sys.path.insert(0, ".")
import recompute as rc
S5 = rc.S5
T192 = [rc.tail(d) for d in sorted(glob.glob(str(S5 / "data/stails-m192/P1_*"))) + sorted(glob.glob(str(S5 / "data/stails-m192x/P1_*")))]
T64 = [rc.tail(d) for d in sorted(glob.glob(str(S5 / "data/stails-n64/P1_*")))]
for H in (0.025, 0.05, 0.1):
    for step in (0.02, 0.1):
        rc.H = H; rc.AG = np.round(np.arange(0, 3.0 + 1e-9, step), 10)
        a, b = rc.est(T192, 1.8782), rc.est(T64, 1.6026)
        print(f"H={H} grid={step}: g192 A' {a['gA']:.4f} (nu {-a['Inu']:.4f}), g64 A' {b['gA']:.4f} (nu {-b['Inu']:.4f}), Delta {b['gA']-a['gA']:+.4f}")
