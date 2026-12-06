"""Critic: error of T_ps = <W0>/<Dperp0> on the final 50 tau_A. Blocking (Flyvbjerg-Petersen) on the linearised ratio
series, 4-block SE, window sensitivity (50 vs 75), and the scalar's rise from g = 0."""
from pathlib import Path

import numpy as np

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data/controls")
RUNS = ["P1_control-s0-n128_20261206_005703", "P1_control-s0-n256_20261206_005701"]


def series(z):
    t = z["ts__t"]; dts = z["ts__acc_sum_dt"]
    W0 = z["ts__pWm"][:, 0]
    # per-interval quantities: interval i closes at sample i (i >= 1)
    Wi = 0.5 * (W0[1:] + W0[:-1]); Di = z["ts__acc_loss_eta"][1:, 0]; Ii = z["ts__acc_inj_g"][1:]; dti = dts[1:]
    return t, Wi, Di, Ii, dti


def tps(t, Wi, Di, Ii, dti, lo, hi):
    m = (t[1:] > lo + 1e-9) & (t[1:] <= hi + 1e-9)
    W = np.sum(Wi[m] * dti[m]) / dti[m].sum(); D = Di[m].sum() / dti[m].sum(); I = Ii[m].sum() / dti[m].sum()
    return W / D, W / I, W, D


for run in RUNS:
    z = np.load(ROOT / run / f"{run}.npz")
    t, Wi, Di, Ii, dti = series(z)
    print("=" * 90); print(run)
    for width in (50.0, 75.0):
        lo = t[-1] - width
        T1, T2, W, D = tps(t, Wi, Di, Ii, dti, lo, t[-1])
        print(f"  width {width:4.0f}: T_ps W/D {T1:.4f}, W/eps {T2:.4f}")
    # blocking on fixed-length bins: bin the window into n0 = 400 equal-time bins (0.125 tau_A), form per-bin W and D,
    # then linearised ratio x_b = W_b/W - D_b/D; mean of x over bins times T is the ratio error to first order.
    lo = t[-1] - 50.0
    T1, _, Wm, Dm = tps(t, Wi, Di, Ii, dti, lo, t[-1])
    nb0 = 400
    edges = np.linspace(lo, t[-1], nb0 + 1)
    Wb = np.zeros(nb0); Db = np.zeros(nb0); Ib = np.zeros(nb0)
    for k in range(nb0):
        _, _, Wb[k], Db[k] = tps(t, Wi, Di, Ii, dti, edges[k], edges[k + 1])
    x = Wb / Wm - Db / Dm
    print(f"  blocking of linearised ratio x (rel. error of T_ps), bin length -> se:")
    y = x.copy(); L = 50.0 / nb0
    while len(y) >= 4:
        se = y.std(ddof=1) / np.sqrt(len(y))
        print(f"    block {L:6.2f} tau_A, n {len(y):4d}: rel se {se:.4f}  abs {se * T1:.4f}")
        if len(y) % 2: y = y[:-1]
        y = 0.5 * (y[0::2] + y[1::2]); L *= 2
    # same blocking for W0 alone
    y = Wb / Wm - 1; L = 50.0 / nb0
    out = []
    while len(y) >= 4:
        out.append(f"{L:.2f}:{y.std(ddof=1) / np.sqrt(len(y)):.3f}")
        if len(y) % 2: y = y[:-1]
        y = 0.5 * (y[0::2] + y[1::2]); L *= 2
    print("    W0 alone rel se by block length:", " ".join(out))
    # correlation of block W and block D at 12.5 tau_A blocks
    e4 = np.linspace(lo, t[-1], 5)
    b = np.array([tps(t, Wi, Di, Ii, dti, e4[k], e4[k + 1]) for k in range(4)])
    print(f"    4 blocks: corr(W_b, D_b) {np.corrcoef(b[:, 2], b[:, 3])[0, 1]:+.2f}; T_b {np.round(b[:, 0], 3)}; se {b[:, 0].std(ddof=1) / 2:.4f}")
    # sliding-window distribution of T_ps over 50 tau_A windows using whole run after t = 15 (overlapping, so not
    # independent; shows spread of 50-tau_A estimates)
    vals = [tps(t, Wi, Di, Ii, dti, s0, s0 + 50.0)[0] for s0 in np.arange(15.0, 40.01, 1.0)]
    print(f"    T_ps on 50-tau_A windows starting 15..40: min {min(vals):.3f} max {max(vals):.3f}")
    # rise from g=0: W0 at early times; fit 1 - exp(-t/tau) to the first 10 tau_A via time to reach (1-1/e) of window mean
    W0 = z["ts__pWm"][:, 0]
    for tq in (0.5, 1, 2, 3, 4, 5, 6, 8, 10, 15):
        k = np.argmin(abs(t - tq))
        print(f"    t={t[k]:5.2f}: W0 {W0[k]:.4f}  ({W0[k] / Wm:.2f} of window mean)")
