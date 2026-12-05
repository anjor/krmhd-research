"""Critic: block errors of T/tau_nl for several block counts, and m_* vs T^2 under other fit ranges."""
import json
from pathlib import Path
import numpy as np
DATA = Path("/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data")
RUNS = {64: "P1_forced-beta0p3-m64_20261018_144656", 96: "P1_forced-beta0p3-n96_20261019_200712",
        128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113"}
sig_given = np.array(json.load(open(DATA / "h1_resolution_n.json"))["0.3"]["T_of_N"]["sigma"])
out = {}
for (N, run), sg in zip(RUNS.items(), sig_given):
    z = np.load(DATA / run / f"{run}.npz")
    t = z["ts__t"]; i0 = np.where(t >= t[-1] - 50)[0][0]
    idx = np.arange(i0 + 1, len(t)); d = z["ts__acc_sum_dt"][idx]
    loss = z["ts__acc_loss_eta"][idx]; pW = z["ts__pWm"]
    Wmid = 0.5 * (pW[idx - 1] + pW[idx])
    ko = 0.5 * (z["ts__kperp_out"][idx - 1] + z["ts__kperp_out"][idx]); uo = 0.5 * (z["ts__u_out"][idx - 1] + z["ts__u_out"][idx])
    tau = 1 / ((d * ko).sum() / d.sum() * (d * uo).sum() / d.sum())
    Tfull = 1 / np.median((loss.sum(0) / d.sum() / ((d[:, None] * Wmid).sum(0) / d.sum()))[2:17])
    line = f"N={N}: c_T {Tfull/tau:.3f}, given sigma {sg:.3f};"
    for nb in (4, 5, 8, 10):
        edges = np.linspace(t[i0], t[-1], nb + 1)
        b = np.clip(np.searchsorted(edges, t[idx], side="left") - 1, 0, nb - 1)
        invT = []; cb = []
        for k in range(nb):
            s = b == k; dd = d[s]
            Wb = (dd[:, None] * Wmid[s]).sum(0) / dd.sum(); Db = loss[s].sum(0) / dd.sum()
            iT = np.median((Db / Wb)[2:17]); invT.append(iT)
            tb = 1 / ((dd * ko[s]).sum() / dd.sum() * (dd * uo[s]).sum() / dd.sum()); cb.append(1 / iT / tb)
        invT = np.array(invT); cb = np.array(cb)
        rel = invT.std(ddof=1) / np.sqrt(nb) / invT.mean()
        line += f" nb={nb}: sig(1/T) {rel*Tfull/tau:.3f}, sig(c_T blocks) {cb.std(ddof=1)/np.sqrt(nb):.3f};"
    print(line)
    W = (d[:, None] * Wmid).sum(0) / d.sum()
    out[N] = (Tfull, W)
m = np.arange(65)
for lo, hi in ((2, 32), (2, 24), (2, 40), (4, 32), (4, 24)):
    ms = {}
    for N, (T, W) in out.items():
        sel = (m >= lo) & (m <= hi); x = np.sqrt(2.0 * m[sel])
        ms[N] = (-1 / np.polyfit(x, np.log(W[sel] * x), 1)[0]) ** 2 / 2
    q = {N: (ms[N] / ms[64]) / (out[N][0] / out[64][0]) ** 2 for N in (96, 128, 256)}
    print(f"fit {lo}..{hi}: m_* " + " ".join(f"{ms[N]:.1f}" for N in out) + "; q=" + " ".join(f"{q[N]:.3f}" for N in q))
# curvature of ln[W sqrt(2m)] vs sqrt(2m) over 2..32 at each N: local slopes in thirds
for N, (T, W) in out.items():
    sl = []
    for lo, hi in ((2, 8), (8, 18), (18, 32)):
        sel = (m >= lo) & (m <= hi); x = np.sqrt(2.0 * m[sel]); sl.append((-1 / np.polyfit(x, np.log(W[sel] * x), 1)[0]) ** 2 / 2)
    print(f"N={N}: local m_* over 2-8, 8-18, 18-32: " + " ".join(f"{v:.1f}" for v in sl))
