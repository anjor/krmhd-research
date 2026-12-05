"""Critic r2: c_T(N), k_d(N) and block errors from the raw npz, own code (acc_sum_dt as the time base)."""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
DATA = REPO / "paper/phase-velocity-slices/data"
RUNS = {64: "P1_forced-beta0p3-m64_20261018_144656", 96: "P1_forced-beta0p3-n96_20261019_200712",
        128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113"}


def window_stats(t, sdt, pWm, loss, kout, uout, lo, hi):
    """Return (1/T, tau_nl) on samples lo..hi (inclusive). Rectangle-free: trapezoid W, loss/dt over increments."""
    tt = t[lo:hi + 1]
    w = np.zeros_like(tt); d = np.diff(tt); w[:-1] += d / 2; w[1:] += d / 2
    W = (w[:, None] * pWm[lo:hi + 1]).sum(0) / w.sum()
    D = loss[lo + 1:hi + 1].sum(0) / sdt[lo + 1:hi + 1].sum()
    invT = np.median((D / W)[2:17])
    tau = 1.0 / ((w @ kout[lo:hi + 1] / w.sum()) * (w @ uout[lo:hi + 1] / w.sum()))
    return invT, tau


out = {}
for N, r in RUNS.items():
    z = np.load(DATA / r / f"{r}.npz")
    t = z["ts__t"]; sdt = z["ts__acc_sum_dt"]; pWm = z["ts__pWm"]; loss = z["ts__acc_loss_eta"]
    kout = z["ts__kperp_out"]; uout = z["ts__u_out"]; EAk = z["ts__EAk"]
    b = t[-1]
    lo = int(np.searchsorted(t, b - 50 - 1e-9)); hi = len(t) - 1
    # check the time base: acc_sum_dt vs diff(t)
    dmax = float(np.max(np.abs(sdt[lo + 1:hi + 1] - np.diff(t[lo:hi + 1]))))
    invT, tau = window_stats(t, sdt, pWm, loss, kout, uout, lo, hi)
    c = 1 / invT / tau
    tt = t[lo:]; w = np.zeros_like(tt); d = np.diff(tt); w[:-1] += d / 2; w[1:] += d / 2
    EA = (w[:, None] * EAk[lo:]).sum(0) / w.sum()
    n = np.arange(EA.size, dtype=float); Dk = n ** 4 * EA
    kd = float((n * Dk).sum() / Dk.sum())
    res = dict(N=N, t0=float(t[lo]), t1=float(b), dt_mismatch=dmax, c_T=float(c), kd=kd)
    for nb in (3, 4, 5, 6, 8):
        edges = np.linspace(t[lo], b, nb + 1)
        idx = [int(np.argmin(np.abs(t - e))) for e in edges]
        blk = np.array([window_stats(t, sdt, pWm, loss, kout, uout, idx[k], idx[k + 1]) for k in range(nb)])
        iv = blk[:, 0]; cb = 1 / blk[:, 0] / blk[:, 1]
        res[f"rel_invT_{nb}"] = float(iv.std(ddof=1) / np.sqrt(nb) / iv.mean())
        res[f"sig_cT_tau_{nb}"] = float(cb.std(ddof=1) / np.sqrt(nb))
    out[N] = res
    print(N, {k: round(v, 4) for k, v in res.items()})
json.dump(out, open(Path(__file__).with_name("errs.json"), "w"), indent=1)
