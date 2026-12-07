"""Critic round 2, part c: sensitivity of the 4-block W_0/eps check to the block edges (first sample >= t_end-50 vs
t_end-50 exactly), and the spikiness of the per-interval injection into g_0."""
import numpy as np
from pathlib import Path

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data/controls")
for run in ["P1_control-s0-n128_20261206_005703", "P1_control-s0-n256_20261206_005701"]:
    z = np.load(ROOT / run / f"{run}.npz")
    t = z["ts__t"]; dts = z["ts__acc_sum_dt"]; W0 = z["ts__pWm"][:, 0]; inj = z["ts__acc_inj_g"]; loss = z["ts__acc_loss_eta"][:, 0]
    print(run)
    r = inj[1:] / dts[1:]
    print(f"  per-interval injection rate: mean {r.mean():.3f} std {r.std():.3f} min {r.min():.3f} max {r.max():.3f}")
    for a in (t[-1] - 50.0, t[int(np.argmax(t >= t[-1] - 50.0))], t[-1] - 50.0 + 0.1, t[-1] - 50.0 - 0.1):
        e = np.linspace(a, t[-1], 5); v = []; u = []
        for lo, hi in zip(e[:-1], e[1:]):
            m = (t > lo + 1e-9) & (t <= hi + 1e-9); idx = np.where(m)[0]; dd = dts[m]
            wb = np.sum(0.5 * (W0[idx - 1] + W0[idx]) * dd) / dd.sum()
            v.append(wb / (inj[m].sum() / dd.sum())); u.append(wb / (loss[m].sum() / dd.sum()))
        v = np.array(v); u = np.array(u)
        print(f"  start {a:.3f}: W/eps {np.round(v, 3).tolist()} ptp/mean {np.ptp(v) / v.mean():.3f};  W/D ptp/mean {np.ptp(u) / u.mean():.3f}")
