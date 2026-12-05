"""Critic recompute: c_T(N), k_d(N), block errors from raw npz; then the crossover fit and alternatives."""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
DATA = REPO / "paper/phase-velocity-slices/data"
RUNS = {64: "P1_forced-beta0p3-m64_20261018_144656", 96: "P1_forced-beta0p3-n96_20261019_200712",
        128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113"}


def trap_w(t):
    w = np.zeros_like(t); d = np.diff(t); w[:-1] += d / 2; w[1:] += d / 2
    return w


def cT_on(t, dacc, pWm, loss, kout, uout, a, b):
    """c_T over [a, b]: W trapezoid in samples, D = accumulated loss / accumulated dt over (a, b]."""
    s = (t >= a - 1e-9) & (t <= b + 1e-9)
    w = trap_w(t[s])
    W = w @ pWm[s] / w.sum()
    s2 = s.copy(); s2[np.argmax(s)] = False      # increments after the first sample
    D = loss[s2].sum(0) / dacc[s2].sum()
    q = (D / W)[2:17]
    T = 1 / np.median(q)
    tau = 1 / ((w @ kout[s] / w.sum()) * (w @ uout[s] / w.sum()))
    return T, tau, T / tau, 1 / np.median(q)


out = {}
for N, r in RUNS.items():
    with np.load(DATA / r / f"{r}.npz") as z:
        t = z["ts__t"]; dacc = z["ts__acc_sum_dt"]; pWm = z["ts__pWm"]; loss = z["ts__acc_loss_eta"]
        kout = z["ts__kperp_out"]; uout = z["ts__u_out"]; EAk = z["ts__EAk"]
    b = t[-1]; a = b - 50.0
    T, tau, c, _ = cT_on(t, dacc, pWm, loss, kout, uout, a, b)
    s = t >= a
    EA = trap_w(t[s]) @ EAk[s] / trap_w(t[s]).sum()
    n = np.arange(len(EA), dtype=float)
    D = n ** 4 * EA
    kd = float((n * D).sum() / D.sum())
    res = dict(N=N, window=[float(a), float(b)], T=T, tau=tau, c_T=c, kd=kd)
    for nb in (4, 5, 8):
        e = np.linspace(a, b, nb + 1)
        blk = np.array([cT_on(t, dacc, pWm, loss, kout, uout, e[i], e[i + 1]) for i in range(nb)])
        # sigma of c_T including tau_nl per block, and sigma from 1/T only (relative se of mean of block 1/T) * c
        res[f"sig_cT_{nb}"] = float(blk[:, 2].std(ddof=1) / np.sqrt(nb))
        res[f"sig_invT_{nb}"] = float(c * blk[:, 3].std(ddof=1) / np.sqrt(nb) / blk[:, 3].mean())
        res[f"blocks_cT_{nb}"] = blk[:, 2].round(2).tolist()
    out[N] = res
    print(N, {k: (np.round(v, 4) if not isinstance(v, list) else v) for k, v in res.items()})
json.dump(out, open(Path(__file__).with_name("recompute.json"), "w"), indent=1, default=float)
