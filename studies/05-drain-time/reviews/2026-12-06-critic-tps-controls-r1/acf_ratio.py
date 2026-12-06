"""Critic: integrated autocorrelation time of the linearised T_ps ratio series x = W_b/<W> - D_b/<D> on 0.125 tau_A
bins built from the accumulated loss (no interpolation), with Sokal's self-consistent window (c = 5) and with a fixed
maximum lag; SE = sqrt(2 tau_int var / T). Compare with blocking and the 4-block SE."""
from pathlib import Path

import numpy as np

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/data/controls")
RUNS = ["P1_control-s0-n128_20261206_005703", "P1_control-s0-n256_20261206_005701"]

for run in RUNS:
    z = np.load(ROOT / run / f"{run}.npz")
    t = z["ts__t"]; dts = z["ts__acc_sum_dt"]; W0 = z["ts__pWm"][:, 0]
    Wi = 0.5 * (W0[1:] + W0[:-1]); Di = z["ts__acc_loss_eta"][1:, 0]; dti = dts[1:]; tc = t[1:]
    lo = t[-1] - 50.0
    nb = 400; edges = np.linspace(lo, t[-1], nb + 1); h = 50.0 / nb
    k = np.clip(np.searchsorted(edges, tc - 1e-9) - 1, -1, nb)
    Wb = np.zeros(nb); Db = np.zeros(nb); Tb = np.zeros(nb)
    for j in range(nb):
        m = k == j
        Wb[j] = (Wi[m] * dti[m]).sum(); Db[j] = Di[m].sum(); Tb[j] = dti[m].sum()
    Wm = Wb.sum() / Tb.sum(); Dm = Db.sum() / Tb.sum()
    x = (Wb / Tb) / Wm - (Db / Tb) / Dm
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]
    var = x.var()
    out = []
    for c in (4.0, 5.0, 6.0):
        tau = 0.5
        for M in range(1, n):
            tau = 0.5 + ac[1:M + 1].sum()
            if M >= c * tau:
                break
        se = np.sqrt(2 * tau * h * var / 50.0)
        out.append(f"Sokal c={c:.0f}: tau_int {tau * h:.2f} tau_A, rel se {se:.4f}, abs {se * Wm / Dm:.4f}")
    for L in (2.0, 5.0, 10.0):
        M = int(L / h)
        tau = 0.5 + ac[1:M + 1].sum()
        se = np.sqrt(2 * tau * h * var / 50.0)
        out.append(f"max lag {L:4.1f}: tau_int {tau * h:.2f} tau_A, rel se {se:.4f}, abs {se * Wm / Dm:.4f}")
    print(run, f"T_ps {Wm / Dm:.4f}")
    for o in out:
        print("   ", o)
