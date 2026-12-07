"""Critic round 2, part b: error statistics (jackknife, blocking plateau, Sokal-window tau), budget over the transient
(checks that pWm[:,0] is the quantity the loss and injection accumulators close on), k_perp truncation geometry."""
import numpy as np
from pathlib import Path

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data/controls")
RUNS = ["P1_control-s0-n128_20261206_005703", "P1_control-s0-n256_20261206_005701"]


def sokal(x, dt, c=5.0):
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]
    tau = 1.0
    for k in range(1, n):
        tau = 1 + 2 * ac[1:k + 1].sum()
        if k >= c * tau:
            break
    return dt * tau


for run in RUNS:
    z = np.load(ROOT / run / f"{run}.npz")
    t = z["ts__t"]; dts = z["ts__acc_sum_dt"]
    W0 = z["ts__pWm"][:, 0]; Wm0 = z["ts__Wm"][:, 0]
    lossE = z["ts__acc_loss_eta"][:, 0]; lossN = z["ts__acc_loss_nu"][:, 0]; inj = z["ts__acc_inj_g"]
    print("=" * 80); print(run)
    for t1 in (2.0, 5.0, 10.0):
        i1 = int(np.argmin(abs(t - t1)))
        net = (inj[1:i1 + 1] - lossE[1:i1 + 1] - lossN[1:i1 + 1]).sum()
        print(f"  budget 0..{t[i1]:.2f}: int(inj-loss) {net:.5f}; pWm0 change {W0[i1] - W0[0]:.5f}; Wm0 change {Wm0[i1] - Wm0[0]:.5f}; W0(0)={W0[0]:.2e}")
    i0 = int(np.argmax(t >= t[-1] - 50.0)); Tw = t[-1] - t[i0]
    # jackknife over nb blocks of the whole-window ratio
    for nb in (4, 5, 6, 8, 10, 12, 16, 20):
        e = np.linspace(t[i0], t[-1], nb + 1); Wi = []; Di = []; Ii = []; Ti = []
        for lo, hi in zip(e[:-1], e[1:]):
            m = (t > lo + 1e-9) & (t <= hi + 1e-9); idx = np.where(m)[0]; dd = dts[m]
            Wi.append(np.sum(0.5 * (W0[idx - 1] + W0[idx]) * dd)); Di.append(lossE[m].sum()); Ii.append(inj[m].sum()); Ti.append(dd.sum())
        Wi, Di, Ii, Ti = map(np.array, (Wi, Di, Ii, Ti))
        full1 = Wi.sum() / Di.sum(); full2 = Wi.sum() / Ii.sum()
        jk1 = np.array([(Wi.sum() - Wi[k]) / (Di.sum() - Di[k]) for k in range(nb)])
        jk2 = np.array([(Wi.sum() - Wi[k]) / (Ii.sum() - Ii[k]) for k in range(nb)])
        se1 = np.sqrt((nb - 1) / nb * ((jk1 - jk1.mean()) ** 2).sum()); se2 = np.sqrt((nb - 1) / nb * ((jk2 - jk2.mean()) ** 2).sum())
        print(f"  nb {nb:2d} (block {Tw / nb:5.2f} tau_A): jackknife se T_ps(W/D) {se1:.4f} ({se1 / full1:.3f}); W/eps {se2:.4f} ({se2 / full2:.3f})")
    tu = np.linspace(t[i0], t[-1], 5001); du = tu[1] - tu[0]
    Wu = np.interp(tu, t, W0); tm = 0.5 * (t[1:] + t[:-1])
    Du = np.interp(tu, tm, lossE[1:] / dts[1:])
    Wbar = Wu.mean(); Dbar = Du.mean()
    x = Wu / Wbar - Du / Dbar
    for c in (3.0, 5.0, 8.0):
        tx = sokal(x, du, c); tW = sokal(Wu, du, c)
        print(f"  Sokal c={c}: tau_int ratio-lin {tx:.2f}, W0 {tW:.2f}; rel se T_ps {x.std() * np.sqrt(2 * tx / Tw):.4f}")
    # cross-correlation lag of D behind W
    a = Wu - Wbar; b = Du - Dbar; lags = np.arange(0, int(8 / du)); cc = [np.mean(a[:len(a) - L] * b[L:]) for L in lags]
    print(f"  D_perp0 lags W0 by {lags[int(np.argmax(cc))] * du:.2f} tau_A (max cross-corr)")
    # k_perp truncation geometry
    nmax = int(z["nmax"]); EAk = z["ts__EAk"][i0:].mean(0); Wk = z["ts__Wmk"][i0:, :, 0].mean(0)
    print(f"  nmax {nmax}; shells {len(EAk)}; E_A shells nmax-3..nmax+3 {np.array2string(EAk[nmax - 3:nmax + 4], precision=2)}; max shell with E_A>0: {np.max(np.where(EAk > 0)[0])}")
    print(f"  W0 shells nmax-3..nmax+3 {np.array2string(Wk[nmax - 3:nmax + 4], precision=2)}")
    for lo in (nmax // 2, int(0.75 * nmax), nmax - 5):
        print(f"    frac in n>={lo}: E_A {EAk[lo:].sum() / EAk.sum():.2e}, W0 {Wk[lo:].sum() / Wk.sum():.2e}")
