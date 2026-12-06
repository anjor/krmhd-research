"""Critic: eps and T_ps from P1's s = 0 forced run, independently; W0 at the tail start states."""
import glob
from pathlib import Path

import numpy as np

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research")
SRC = ROOT / "paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653"
z = np.load(SRC / f"{SRC.name}.npz")
ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
t = ts["t"]
print("forced run t range", t[0], t[-1], len(t))
W0 = ts["pWm"][:, 0]
print("W1/W0 mean", np.mean(ts["pWm"][:, 1] / W0[:]), "Wm vs pWm:", ts["Wm"][-1], ts["pWm"][-1])

# injection of g: accumulated per sample interval
dt_acc = ts["acc_sum_dt"]
for t0 in (3.019, 10.0, 20.0):
    m = t > t0
    eps = ts["acc_inj_g"][m].sum() / dt_acc[m].sum()
    Dm0 = ts["acc_loss_eta"][m, 0].sum() / dt_acc[m].sum()
    Dall = (ts["acc_loss_eta"][m].sum() + ts["acc_loss_nu"][m].sum()) / dt_acc[m].sum()
    # time-weighted mean of W0 (samples roughly uniform)
    w = np.diff(t)[m[1:]]
    W0m = np.sum(0.5 * (W0[1:] + W0[:-1])[m[1:]] * w) / w.sum()
    Wtot = ts["pWm"].sum(1)
    Wm = np.sum(0.5 * (Wtot[1:] + Wtot[:-1])[m[1:]] * w) / w.sum()
    print(f"t>{t0}: eps_g = {eps:.5f}, D_perp,0 = {Dm0:.5f}, D_all = {Dall:.5f}, <W0> = {W0m:.5f}, "
          f"T_ps=<W0>/eps = {W0m / eps:.4f}, <W0>/D0 = {W0m / Dm0:.4f}, <W>/eps = {Wm / eps:.4f}")
    # block errors of T_ps
    tt = t[1:][m[1:]]
    for nb in (4, 5, 10):
        edges = np.linspace(tt[0], tt[-1], nb + 1)
        Tb = []
        for a, b in zip(edges[:-1], edges[1:]):
            mm = (t > a) & (t <= b)
            ww = np.diff(t)[mm[1:]]
            Wb = np.sum(0.5 * (W0[1:] + W0[:-1])[mm[1:]] * ww) / ww.sum()
            eb = ts["acc_inj_g"][mm].sum() / dt_acc[mm].sum()
            Tb.append(Wb / eb)
        Tb = np.array(Tb)
        print(f"   {nb} blocks: T_ps blocks {np.round(Tb, 3)}, mean {Tb.mean():.4f}, se {Tb.std(ddof=1) / np.sqrt(nb):.4f}, "
              f"(max-min)/mean {(Tb.max() - Tb.min()) / Tb.mean():.3f}")
# autocorrelation time of W0
m = t > 3.019
x = W0[m] - W0[m].mean()
dtm = np.median(np.diff(t[m]))
ac = np.correlate(x, x, "full")[len(x) - 1:] / (x.var() * np.arange(len(x), 0, -1))
k0 = np.argmax(ac < 0)
tint = dtm * (0.5 + ac[1:k0].sum())
print(f"W0 std/mean {W0[m].std() / W0[m].mean():.3f}, integrated autocorr time {tint:.2f} tau_A, "
      f"n_eff over {t[m][-1] - t[m][0]:.0f} tau_A = {(t[m][-1] - t[m][0]) / (2 * tint):.1f}; "
      f"se of T_ps from it {W0[m].std() / W0[m].mean() / np.sqrt((t[m][-1] - t[m][0]) / (2 * tint)):.4f} rel")

# start states
for k in (3, 7, 11, 15):
    s = np.load(SRC / f"snap_{k:03d}.npz")
    ti = float(s["t"])
    i = np.argmin(abs(t - ti))
    print(f"snap {k}: t = {ti:.3f}, forced-run W0 at nearest sample t={t[i]:.3f}: {W0[i]:.5f}")
print(f"final: W0 at t={t[-1]:.3f}: {W0[-1]:.5f}")
for d in sorted(glob.glob(str(ROOT / "studies/05-drain-time/data/pilot/P1_pilot-tail-n64-t*/"))):
    d = Path(d)
    zz = np.load(d / f"{d.name}.npz")
    print(d.name, "tail W0(0) =", f"{zz['ts__pWm'][0, 0]:.5f}", "t0 =", zz["ts__t"][0])
