"""Critic recompute of T_ps, gates and steady state for the two s~0 controls. Independent of P1/h1lib code."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data/controls")
RUNS = ["P1_control-s0-n128_20261206_005703", "P1_control-s0-n256_20261206_005701"]
WIDTH = 50.0


def tavg(t, y, i0):
    tt, yy = t[i0:], y[i0:]
    return np.sum(0.5 * (yy[1:] + yy[:-1]) * np.diff(tt)) / (tt[-1] - tt[0])


def acf_tau(x, dt):
    """Integrated autocorrelation time (tau_A), sum to first zero crossing."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0]
    k = np.argmax(ac < 0) if np.any(ac < 0) else n
    return dt * (1 + 2 * ac[1:k].sum()), ac


for run in RUNS:
    z = np.load(ROOT / run / f"{run}.npz")
    t = z["ts__t"]
    dts = z["ts__acc_sum_dt"]
    print("=" * 100)
    print(run, "N", int(z["N"]), "M", int(z["M"]), "nmax", int(z["nmax"]), "samples", len(t), "t", t[0], t[-1])
    print("  max|acc_sum_dt[1:] - diff(t)|", np.abs(dts[1:] - np.diff(t)).max(), " acc_sum_dt[0]", dts[0])
    i0 = int(np.argmax(t >= t[-1] - WIDTH))
    # choose first sample at or after t_end - width
    s = np.zeros(len(t), bool); s[i0 + 1:] = True
    Tw = t[-1] - t[i0]
    print(f"  window t[{i0}] = {t[i0]:.4f} .. {t[-1]:.4f}, Tw = {Tw:.4f}, sum dt = {dts[s].sum():.4f}")

    W0 = z["ts__pWm"][:, 0]
    W0b = z["ts__Wm"][:, 0]
    W0k = z["ts__Wmk"][:, :, 0].sum(1)
    Wtot = z["ts__pWm"].sum(1)
    print("  W0 sources max rel diff: pWm vs Wm", np.max(np.abs(W0 / W0b - 1)), " pWm vs sum Wmk", np.max(np.abs(W0k / W0 - 1)))
    print("  share of g1,g2 in window (time avg)", tavg(t, Wtot - W0, i0) / tavg(t, Wtot, i0))

    W0m = tavg(t, W0, i0)
    W0km = tavg(t, W0k, i0)
    Dp0 = z["ts__acc_loss_eta"][s, 0].sum() / Tw
    Dn0 = z["ts__acc_loss_nu"][s, 0].sum() / Tw
    Dp_all = z["ts__acc_loss_eta"][s].sum() / Tw
    Dn_all = z["ts__acc_loss_nu"][s].sum() / Tw
    eps = z["ts__acc_inj_g"][s].sum() / Tw
    dW0 = (W0[-1] - W0[i0]) / Tw
    print(f"  <W0> = {W0m:.5f}  (from Wmk {W0km:.5f});  D_perp0 = {Dp0:.5f}, D_nu0 = {Dn0:.3e}, D_perp(all m) = {Dp_all:.5f}, D_nu(all) = {Dn_all:.3e}")
    print(f"  eps_g = {eps:.5f}, dW0/dt over window = {dW0:+.5f}, budget residual (eps - Dp0 - Dn0 - dW0)/eps = {(eps - Dp0 - Dn0 - dW0) / eps:+.2e}")
    T1 = W0m / Dp0
    T2 = W0km / eps
    print(f"  T_ps route1 <W0>/<Dperp0> = {T1:.4f}   route2 <W0k>/<eps> = {T2:.4f}   rel diff {T2 / T1 - 1:+.4f}")
    # instantaneous loss rate from sampled Dperp
    Dps = z["ts__Dperp"][:, 0]
    print(f"  sampled Dperp[:,0] time avg {tavg(t, Dps, i0):.5f} (vs accumulated {Dp0:.5f})")

    # block statistics
    for nb in (2, 4, 5, 8, 10):
        edges = np.linspace(t[i0], t[-1], nb + 1)
        r1, r2, wb, db, ib = [], [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (t > lo + 1e-9) & (t <= hi + 1e-9)
            idx = np.where(m)[0]
            dd = dts[m]
            wm = np.sum(0.5 * (W0[idx - 1] + W0[idx]) * dd) / dd.sum()
            dpm = z["ts__acc_loss_eta"][m, 0].sum() / dd.sum()
            im = z["ts__acc_inj_g"][m].sum() / dd.sum()
            wb.append(wm); db.append(dpm); ib.append(im); r1.append(wm / dpm); r2.append(wm / im)
        r1, r2, wb, db, ib = map(np.array, (r1, r2, wb, db, ib))
        se1 = r1.std(ddof=1) / np.sqrt(nb)
        se2 = r2.std(ddof=1) / np.sqrt(nb)
        print(f"  {nb:2d} blocks: W/D {np.round(r1, 3).tolist()} mean {r1.mean():.4f} se {se1:.4f} ({se1 / T1:.3f} rel); "
              f"(max-min)/mean {np.ptp(r1) / r1.mean():.3f}")
        print(f"            W/inj {np.round(r2, 3).tolist()} mean {r2.mean():.4f} se {se2:.4f} ({se2 / T2:.3f} rel); (max-min)/mean {np.ptp(r2) / r2.mean():.3f}")
        if nb == 4:
            print(f"            block W0 {np.round(wb, 4).tolist()} (max-min)/mean {np.ptp(wb) / wb.mean():.3f}; "
                  f"D_perp0 {np.round(db, 4).tolist()} (max-min)/mean {np.ptp(db) / db.mean():.3f}; inj {np.round(ib, 4).tolist()} (max-min)/mean {np.ptp(ib) / ib.mean():.3f}")
            EAb = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (t > lo + 1e-9) & (t <= hi + 1e-9); idx = np.where(m)[0]; dd = dts[m]
                EAb.append(np.sum(0.5 * (z["ts__E"][idx - 1] + z["ts__E"][idx]) * dd) / dd.sum())
            EAb = np.array(EAb)
            print(f"            block E_A {np.round(EAb, 4).tolist()} (max-min)/mean {np.ptp(EAb) / EAb.mean():.3f}")

    # autocorrelation-based error: resample to uniform grid
    tu = np.linspace(t[i0], t[-1], 2501)
    du = tu[1] - tu[0]
    Wu = np.interp(tu, t, W0)
    tauW, _ = acf_tau(Wu, du)
    # loss rate per sample interval
    rate = z["ts__acc_loss_eta"][1:, 0] / dts[1:]
    tm = 0.5 * (t[1:] + t[:-1])
    Du = np.interp(tu, tm, rate)
    tauD, _ = acf_tau(Du, du)
    neffW = Tw / (2 * tauW)
    neffD = Tw / (2 * tauD)
    seW = Wu.std() / np.sqrt(neffW) / Wu.mean()
    seD = Du.std() / np.sqrt(neffD) / Du.mean()
    # ratio: delta-method with correlated series; just compute series of x = W - T*D linearisation
    x = Wu / W0m - Du / Dp0
    taux, _ = acf_tau(x, du)
    sex = x.std() / np.sqrt(Tw / (2 * taux))
    print(f"  ACF: tau_int(W0) = {tauW:.2f}, tau_int(Dperp0 rate) = {tauD:.2f} tau_A; rel se W0 {seW:.3f}, Dperp0 {seD:.3f}; "
          f"rel se of ratio (linearised, tau_int {taux:.2f}) {sex:.3f}  -> abs {sex * T1:.3f}")
    print(f"  std/mean of W0 in window (samples) {Wu.std() / Wu.mean():.3f}, of instantaneous Dperp0 {Du.std() / Du.mean():.3f}")

    # gates
    injA = z["ts__acc_inj_A"][s].sum(); injg = z["ts__acc_inj_g"][s].sum()
    errA = z["ts__acc_err_A"][s].sum(); errW = z["ts__acc_err_W"][s].sum()
    lossA = z["ts__acc_loss_A"][s].sum()
    lossg = z["ts__acc_loss_eta"][s].sum() + z["ts__acc_loss_nu"][s].sum()
    print(f"  GATE conservation: |errA|/injA = {abs(errA) / injA:.2e}, |errW|/injg = {abs(errW) / injg:.2e}  (limit 0.01)")
    print(f"  GATE balance: E_A |inj-diss|/inj = {abs(injA - lossA) / injA:.4f}, W = {abs(injg - lossg) / injg:.4f}  (limit 0.05)")
    E = z["ts__E"]
    for name, y in (("E_A", E), ("W", Wtot)):
        yy = y[i0:]
        # sample std and time-weighted std
        mw = tavg(t, y, i0); vw = tavg(t, (y - mw) ** 2, i0)
        print(f"  GATE steady {name}: sample std/mean {yy.std() / yy.mean():.4f}, time-weighted {np.sqrt(vw) / mw:.4f}  (limit 0.15)")
    nmax = int(z["nmax"])
    EAk = np.array([tavg(t, z["ts__EAk"][:, k], i0) for k in range(z["ts__EAk"].shape[1])])
    Wk = np.array([tavg(t, z["ts__Wmk"][:, k, :].sum(1), i0) for k in range(z["ts__Wmk"].shape[1])])
    print(f"  GATE kperp: E_A frac shells n>=nmax({nmax}) = {EAk[nmax:].sum() / EAk.sum():.2e}, W = {Wk[nmax:].sum() / Wk.sum():.2e}  (limit 1e-3); n shells {len(EAk)}")
    # also per-time max
    fA = z["ts__EAk"][i0:, nmax:].sum(1) / z["ts__EAk"][i0:].sum(1)
    fW = z["ts__Wmk"][i0:, nmax:, :].sum((1, 2)) / z["ts__Wmk"][i0:].sum((1, 2))
    print(f"        max over window samples: E_A {fA.max():.2e}, W {fW.max():.2e}")
    M = int(z["M"])
    pWm = np.array([tavg(t, z["ts__pWm"][:, m], i0) for m in range(z["ts__pWm"].shape[1])])
    mm = np.arange(len(pWm))
    print(f"  GATE Hermite: W frac at m > 3M/4 = {pWm[mm > 0.75 * M].sum() / pWm.sum():.2e} (limit 0.02); pWm avg {pWm}")

    # steady state of the scalar: evolution
    print("  W0 and Dperp0 (rate) and eps_g in 5 tau_A bins:")
    for lo in np.arange(0, 90, 5.0):
        m = (t > lo) & (t <= lo + 5)
        idx = np.where(m)[0]; dd = dts[m]
        wm = np.sum(0.5 * (W0[idx - 1] + W0[idx]) * dd) / dd.sum()
        print(f"    {lo:4.0f}-{lo + 5:3.0f}: W0 {wm:.4f}  Dp0 {z['ts__acc_loss_eta'][m, 0].sum() / dd.sum():.4f}  eps {z['ts__acc_inj_g'][m].sum() / dd.sum():.4f}  E_A {np.mean(E[idx]):.4f}")
    # linear trend of W0 over the window
    tt = t[i0:]; ww = W0[i0:]
    p = np.polyfit(tt - tt.mean(), ww, 1)
    print(f"  W0 linear trend over window: slope {p[0]:+.5f}/tau_A, total change over window {p[0] * Tw / W0m:+.3f} of mean")
    h = t[i0] + Tw / 2
    a1 = tavg(t[: np.argmax(t >= h) + 1], W0[: np.argmax(t >= h) + 1], i0)
    a2 = tavg(t, W0, np.argmax(t >= h))
    print(f"  W0 first half {a1:.4f}, second half {a2:.4f}")
