"""Critic: the error of T_ps = <W0>/eps on P1's s = 0 run by block size and by integrated autocorrelation time."""
from pathlib import Path

import numpy as np

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research")
SRC = ROOT / "paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653"
z = np.load(SRC / f"{SRC.name}.npz")
t, W0 = z["ts__t"], z["ts__pWm"][:, 0]
inj, D0, sdt = z["ts__acc_inj_g"], z["ts__acc_loss_eta"][:, 0], z["ts__acc_sum_dt"]
# resample W0 on a uniform grid
for t0 in (3.019, 10.0, 20.0):
    tg = np.arange(t0, 103.0, 0.05)
    w = np.interp(tg, t, W0)
    eps = inj[t > t0].sum() / sdt[t > t0].sum()
    T = w.mean() / eps
    x = w - w.mean()
    n = len(x)
    ac = np.array([np.mean(x[:n - k] * x[k:]) for k in range(0, 400)]) / x.var()
    out = []
    for kmax in (40, 100, 200, 300):   # 2, 5, 10, 15 tau_A windows of summation
        tint = 0.05 * (0.5 + ac[1:kmax].sum())
        out.append(f"sum to {kmax * 0.05:.0f}: tau_int {tint:.2f}, e_T {w.std() / w.mean() * np.sqrt(2 * tint / (103 - t0)):.3f}")
    print(f"t > {t0}: eps {eps:.5f}, <W0> {w.mean():.4f}, T_ps {T:.4f}, W0 std/mean {w.std() / w.mean():.3f}; first zero of acf at {0.05 * np.argmax(ac < 0):.1f}")
    print("   " + "; ".join(out))
    for L in (5, 10, 20, 25, 33):
        nb = int((103 - t0) // L)
        if nb < 3:
            continue
        bm = [w[(tg >= t0 + i * L) & (tg < t0 + (i + 1) * L)].mean() for i in range(nb)]
        bm = np.array(bm) / eps
        print(f"   block {L} tau_A x {nb}: rel se of T_ps {bm.std(ddof=1) / np.sqrt(nb) / bm.mean():.4f}  (abs {bm.std(ddof=1) / np.sqrt(nb):.3f})")
