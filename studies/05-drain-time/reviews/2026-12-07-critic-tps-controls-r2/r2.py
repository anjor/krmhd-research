"""Critic round 2: T_ps, its error, the gates and the scalar's steady state for the two s~0 controls.
Independent of P1/h1lib and of the study's scripts. Reads raw ts__* arrays only."""
import numpy as np
from pathlib import Path

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data/controls")
RUNS = ["P1_control-s0-n128_20261206_005703", "P1_control-s0-n256_20261206_005701"]


def tavg(t, y, i0, i1=None):
    tt, yy = t[i0:i1], y[i0:i1]
    dtt = np.diff(tt).reshape((-1,) + (1,) * (yy.ndim - 1)); return np.sum(0.5 * (yy[1:] + yy[:-1]) * dtt, axis=0) / (tt[-1] - tt[0])


def tau_int(x, dt):
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]
    k = np.argmax(ac < 0) if np.any(ac < 0) else n
    return dt * (1 + 2 * ac[1:k].sum())


for run in RUNS:
    z = np.load(ROOT / run / f"{run}.npz")
    t = z["ts__t"]; dts = z["ts__acc_sum_dt"]; M = int(z["M"]); nmax = int(z["nmax"])
    print("=" * 90); print(run, "N", int(z["N"]), "M", M, "nmax", nmax, "t", t[0], t[-1], "p", z["p"], "u", z["u"])
    print("  max|acc_sum_dt[1:]-diff t| =", np.abs(dts[1:] - np.diff(t)).max())
    W0 = z["ts__pWm"][:, 0]; Wtot = z["ts__pWm"].sum(1); W0k = z["ts__Wmk"][:, :, 0].sum(1)
    print("  max rel |sum_k Wmk0/pWm0 - 1| over t>1:", np.abs(W0k[t > 1] / W0[t > 1] - 1).max(),
          " |Wm0/pWm0-1|:", np.abs(z["ts__Wm"][t > 1, 0] / W0[t > 1] - 1).max())
    lossE = z["ts__acc_loss_eta"][:, 0]; lossN = z["ts__acc_loss_nu"][:, 0]; inj = z["ts__acc_inj_g"]
    for width in (50.0, 75.0):
        i0 = int(np.argmax(t >= t[-1] - width)); s = slice(i0 + 1, None); Tw = t[-1] - t[i0]
        Wm = tavg(t, W0, i0); Wkm = tavg(t, W0k, i0)
        Dp = lossE[s].sum() / Tw; Dn = lossN[s].sum() / Tw; eps = inj[s].sum() / Tw; dW = (W0[-1] - W0[i0]) / Tw
        print(f"  width {width}: t0={t[i0]:.3f} Tw={Tw:.3f}  <W0>={Wm:.5f} <W0k>={Wkm:.5f} Dperp0={Dp:.5f} Dnu0={Dn:.2e} eps={eps:.5f} dW0/dt={dW:+.2e}")
        print(f"     budget residual (eps-Dp-Dn-dW)/eps = {(eps - Dp - Dn - dW) / eps:+.2e};  share g1,g2 = {tavg(t, Wtot - W0, i0) / tavg(t, Wtot, i0):.1e}")
        T1 = Wm / Dp; T2 = Wkm / eps
        print(f"     T_ps route1 = {T1:.4f}, route2 = {T2:.4f}, diff {T2 / T1 - 1:+.4f}")
        for nb in (4, 5, 8, 10):
            e = np.linspace(t[i0], t[-1], nb + 1); r1 = []; r2 = []; ea = []
            for lo, hi in zip(e[:-1], e[1:]):
                m = (t > lo + 1e-9) & (t <= hi + 1e-9); idx = np.where(m)[0]; dd = dts[m]
                wb = np.sum(0.5 * (W0[idx - 1] + W0[idx]) * dd) / dd.sum()
                r1.append(wb / (lossE[m].sum() / dd.sum())); r2.append(wb / (inj[m].sum() / dd.sum()))
                ea.append(np.sum(0.5 * (z["ts__E"][idx - 1] + z["ts__E"][idx]) * dd) / dd.sum())
            r1, r2, ea = map(np.array, (r1, r2, ea))
            print(f"     {nb:2d} blk: T_ps {np.round(r1, 3).tolist()} se {r1.std(ddof=1) / np.sqrt(nb):.4f} ptp/mean {np.ptp(r1) / r1.mean():.3f} | "
                  f"W/eps se {r2.std(ddof=1) / np.sqrt(nb):.4f} ptp/mean {np.ptp(r2) / r2.mean():.3f} | E_A ptp/mean {np.ptp(ea) / ea.mean():.3f}")
        # ACF on uniform grid; linearised ratio series
        tu = np.linspace(t[i0], t[-1], 4001); du = tu[1] - tu[0]
        Wu = np.interp(tu, t, W0)
        rate = lossE[1:] / dts[1:]; tm = 0.5 * (t[1:] + t[:-1]); Du = np.interp(tu, tm, rate)
        Iu = np.interp(tu, tm, inj[1:] / dts[1:])
        x = Wu / Wm - Du / Dp; tx = tau_int(x, du)
        y = Wu / Wm - Iu / eps; ty = tau_int(y, du)
        tW = tau_int(Wu, du); tD = tau_int(Du, du)
        print(f"     ACF: tau_int W0 {tW:.2f}, Dperp0 {tD:.2f}, ratio-lin {tx:.2f} -> rel se T_ps {x.std() * np.sqrt(2 * tx / Tw):.4f} (abs {x.std() * np.sqrt(2 * tx / Tw) * T1:.4f}); "
              f"W/eps lin tau {ty:.2f} rel se {y.std() * np.sqrt(2 * ty / Tw):.4f}; std/mean W0 {Wu.std() / Wu.mean():.3f}")
    # gates on width 50
    i0 = int(np.argmax(t >= t[-1] - 50.0)); s = slice(i0 + 1, None); Tw = t[-1] - t[i0]
    injA = z["ts__acc_inj_A"][s].sum(); injg = inj[s].sum()
    print(f"  GATE cons: |errA|/injA {abs(z['ts__acc_err_A'][s].sum()) / injA:.2e}, |errW|/injg {abs(z['ts__acc_err_W'][s].sum()) / injg:.2e}")
    lossA = z["ts__acc_loss_A"][s].sum(); lossg = z["ts__acc_loss_eta"][s].sum() + z["ts__acc_loss_nu"][s].sum()
    dEA = z["ts__E"][-1] - z["ts__E"][i0]; dWt = Wtot[-1] - Wtot[i0]
    print(f"  GATE bal (no dE): E_A {abs(injA - lossA) / injA:.4f}, W {abs(injg - lossg) / injg:.4f};  with dE/dt: E_A {abs(injA - lossA - dEA) / injA:.4f}, W {abs(injg - lossg - dWt) / injg:.4f}")
    for name, y in (("E_A", z["ts__E"]), ("W", Wtot), ("W0", W0)):
        mw = tavg(t, y, i0); sw = np.sqrt(tavg(t, (y - mw) ** 2, i0)); yy = y[i0:]
        print(f"  GATE steady {name}: sample std/mean {yy.std() / yy.mean():.4f} (ddof1 {yy.std(ddof=1) / yy.mean():.4f}), time-wtd {sw / mw:.4f}")
    EAk = tavg(t, z["ts__EAk"], i0); Wk = tavg(t, z["ts__Wmk"].sum(2), i0)
    print(f"  GATE kperp: E_A frac n>=nmax {EAk[nmax:].sum() / EAk.sum():.2e}, W {Wk[nmax:].sum() / Wk.sum():.2e}; shells {len(EAk)}")
    pW = tavg(t, z["ts__pWm"], i0); mm = np.arange(len(pW))
    print(f"  GATE Hermite: frac m>3M/4 ({mm[mm > 0.75 * M]}) {pW[mm > 0.75 * M].sum() / pW.sum():.2e}; pWm {pW}")
    # steady state of scalar
    print("  5-tau bins: W0 / Dperp0 rate / eps / T_ps-bin")
    for lo in np.arange(0, 90, 5.0):
        m = (t > lo) & (t <= lo + 5); idx = np.where(m)[0]; dd = dts[m]
        wb = np.sum(0.5 * (W0[idx - 1] + W0[idx]) * dd) / dd.sum(); db = lossE[m].sum() / dd.sum(); ib = inj[m].sum() / dd.sum()
        print(f"    {lo:4.0f}-{lo + 5:3.0f}: W0 {wb:.4f} D {db:.4f} eps {ib:.4f} W/D {wb / db:.3f}")
    tt = t[i0:]; pf = np.polyfit(tt - tt.mean(), W0[i0:], 1)
    print(f"  W0 linear trend over window: slope {pf[0]:+.2e}/tau_A -> change over 50 = {pf[0] * 50 / pf[1]:+.3f} of mean")
    m1 = (t > t[i0]) & (t <= t[i0] + 25); m2 = t > t[i0] + 25
    print(f"  halves T_ps: {tavg(t[m1], W0[m1], 0) / (lossE[m1].sum() / dts[m1].sum()):.3f}, {tavg(t[m2], W0[m2], 0) / (lossE[m2].sum() / dts[m2].sum()):.3f}")
