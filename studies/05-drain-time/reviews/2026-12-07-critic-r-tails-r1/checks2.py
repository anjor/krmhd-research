"""Critic r1: gates from raw series, window sensitivity of route A, control autocorrelation of W0 and D0."""
from __future__ import annotations

import glob

import numpy as np

ROOT = "/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time"
A = 3.0
EPS = {128: 0.30502, 256: 0.29691}
GS = {128: 0.37190119728313603, 256: 0.27984005483514485}


def load(f):
    z = np.load(f)
    return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}, z


for N in (128, 256):
    files = sorted(glob.glob(f"{ROOT}/data/tails-n{N}/P1_tail-n{N}-t*/*.npz"))
    print(f"=== N = {N}")
    worst = dict(cA=0, cW=0, cW0=0, kA=0, kW=0, m=0)
    rows = {hw: [] for hw in (0.05, 0.1, 0.2, 0.3)}
    ages = {a: [] for a in (2.8, 3.0, 3.2)}
    for f in files:
        ts, z = load(f)
        t = ts["t"] - ts["t"][0]
        s = np.arange(len(t)) > 0
        injA = ts["acc_inj_A"][s].sum()
        errA = ts["acc_err_A"][s].sum()
        errW = ts["acc_err_W"][s].sum()
        lossW = ts["acc_loss_eta"][s].sum() + ts["acc_loss_nu"][s].sum()
        W = ts["pWm"].sum(1)
        worst["cA"] = max(worst["cA"], abs(errA) / injA)
        worst["cW"] = max(worst["cW"], abs(errW) / lossW)
        worst["cW0"] = max(worst["cW0"], abs(errW) / W[0])
        nmax = int(z["nmax"])
        nperp = z["nperp"]
        outer = nperp >= nmax
        fA = (ts["EAk"][:, outer].sum(1) / ts["EAk"].sum(1)).max()
        Wk = ts["Wmk"].sum(2)
        fW = (Wk[:, outer].sum(1) / Wk.sum(1)).max()
        worst["kA"] = max(worst["kA"], fA)
        worst["kW"] = max(worst["kW"], fW)
        M = int(z["M"])
        mm = np.arange(ts["pWm"].shape[1])
        fm = (ts["pWm"][:, mm > 0.75 * M].sum(1) / ts["pWm"].sum(1)).max()
        worst["m"] = max(worst["m"], fm)
        for hw in rows:
            sel = (t >= A - hw - 1e-9) & (t <= A + hw + 1e-9)
            sel[0] = False
            rows[hw].append(ts["acc_loss_eta"][sel, 0].sum() / ts["acc_sum_dt"][sel].sum())
        for a in ages:
            sel = (t >= a - 0.1 - 1e-9) & (t <= a + 0.1 + 1e-9)
            ages[a].append(ts["acc_loss_eta"][sel, 0].sum() / ts["acc_sum_dt"][sel].sum())
    print(f"  nmax {nmax}, nperp range {nperp.min()}-{nperp.max()}, M {M}")
    print("  worst over 10 tails: E_A err/inj {cA:.2e}; W err/W loss {cW:.2e}; W err/W(0) {cW0:.2e}; "
          "outer-shell E_A {kA:.2e}, W {kW:.2e} (max over time); W at m>3M/4 {m:.2e}".format(**worst))
    for hw, v in rows.items():
        g = -np.log(np.mean(v) / EPS[N]) / A
        print(f"  route A, half-width {hw}: <gamma> = {g:.4f}, r = {g / GS[N]:.3f}")
    for a, v in ages.items():
        g = -np.log(np.mean(v) / EPS[N]) / a
        print(f"  route A at age {a}: -lnS/a = {g:.4f}")
    # control autocorrelation
    c = glob.glob(f"{ROOT}/data/controls/P1_control-s0-n{N}_*/*.npz")[0]
    ts, _ = load(c)
    t = ts["t"]
    sel = (t >= 40) & (t <= 90)
    tg = np.arange(40, 90, 0.05)
    for name, y in [("W0", ts["pWm"][:, 0]),
                    ("D0", ts["acc_loss_eta"][:, 0] / np.where(ts["acc_sum_dt"] > 0, ts["acc_sum_dt"], np.nan))]:
        yy = np.interp(tg, t[sel], y[sel])
        yy = yy - yy.mean()
        ac = np.correlate(yy, yy, "full")[len(yy) - 1:] / (yy.var() * np.arange(len(yy), 0, -1))
        lags = np.arange(len(ac)) * 0.05
        first0 = lags[np.argmax(ac < 0)]
        tint = np.trapezoid(ac[lags <= first0], lags[lags <= first0])
        print(f"  control {name}: autocorr at 5 tau_A {np.interp(5, lags, ac):.3f}, at 10 {np.interp(10, lags, ac):.3f}; "
              f"first zero {first0:.2f}, integrated time to first zero {tint:.2f} tau_A")
    # control W0 at the tail start times vs tail W0(0)
    W0c = [np.interp(tt, t, ts["pWm"][:, 0]) for tt in range(45, 95, 5)]
    print("  control W0 at 45..90:", np.round(W0c, 4).tolist())
