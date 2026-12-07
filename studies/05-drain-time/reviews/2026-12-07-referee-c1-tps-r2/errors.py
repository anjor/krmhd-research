"""Referee round 2 check for C1: T_ps = <W_0>/<D_perp,0> on several windows, with block-jackknife errors (4, 8, 10
blocks) and a delta-method ACF error on y(t) = W_0(t) - T_ps D_perp,0(t); 10 tau_A block values of T_ps; and the
injection rate eps_g against its nominal 0.3. Usage: uv run python <this>
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

RUNS = {
    64: "paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653",
    128: "studies/05-drain-time/data/controls/P1_control-s0-n128_20261206_005703",
    256: "studies/05-drain-time/data/controls/P1_control-s0-n256_20261206_005701",
}


def acf_tau(y: np.ndarray, dt: float) -> float:
    y = y - y.mean(); n = len(y)
    f = np.fft.rfft(y, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:n] / (y.var() * np.arange(n, 0, -1))
    z = np.argmax(a < 0) if np.any(a < 0) else n
    return float(dt * (0.5 + a[1:z].sum()))


def window(t, dts, W, D, eps, t0, t1):
    sel = (t > t0 + 1e-9) & (t <= t1 + 1e-9)
    w = dts[sel]; Tw = w.sum()
    Wm = (w * W[sel]).sum() / Tw; Dm = D[sel].sum() / Tw; em = eps[sel].sum() / Tw
    return sel, Wm, Dm, em, Tw


for N, d in RUNS.items():
    p = Path(d)
    z = np.load(p / f"{p.name}.npz")
    t, dts = z["ts__t"], z["ts__acc_sum_dt"]
    W = z["ts__pWm"][:, 0]; D = z["ts__acc_loss_eta"][:, 0]; eps = z["ts__acc_inj_g"]
    tend = t[-1]
    widths = [50, 75, 100] if N == 64 else [50, 75]
    print(f"N={N}, t_end={tend:.1f}")
    for wd in widths:
        sel, Wm, Dm, em, Tw = window(t, dts, W, D, eps, tend - wd, tend)
        T = Wm / Dm
        out = [f"  width {wd}: T_ps={T:.4f} W0/eps={Wm/em:.4f} eps_g={em:.4f}"]
        for nb in (4, 8, 10):
            edges = np.linspace(tend - wd, tend, nb + 1)
            Wb = []; Db = []
            for i in range(nb):
                s, a_, b_, _, tw = window(t, dts, W, D, eps, edges[i], edges[i + 1])
                Wb.append(a_ * tw); Db.append(b_ * tw)
            Wb = np.array(Wb); Db = np.array(Db)
            jk = np.array([(Wb.sum() - Wb[i]) / (Db.sum() - Db[i]) for i in range(nb)])
            se_jk = np.sqrt((nb - 1) / nb * ((jk - jk.mean()) ** 2).sum())
            se_bl = (Wb / Db).std(ddof=1) / np.sqrt(nb)
            out.append(f"jk{nb}={se_jk:.3f} blk{nb}={se_bl:.3f}")
        # delta-method ACF: y = W - T * Dinst, Dinst = per-sample loss / dt
        Dinst = D[sel] / dts[sel]
        dtm = float(np.median(dts[sel]))
        y = W[sel] - T * Dinst
        tc_y = acf_tau(y, dtm); tc_W = acf_tau(W[sel], dtm)
        se_y = y.std() / np.sqrt(Tw / (2 * tc_y)) / Dm
        se_W = W[sel].std() / np.sqrt(Tw / (2 * tc_W)) / Wm * T
        out.append(f"ACF(y)={se_y:.3f} (tau {tc_y:.2f}) ACF(W0)={se_W:.3f} (tau {tc_W:.2f})")
        print(" ".join(out))
    # 10 tau_A blocks of T_ps and W0 from t_end - 90 (or 100)
    span = 100 if N == 64 else 90
    edges = np.arange(tend - span, tend + 1e-6, 10.0)
    vals = []
    for i in range(len(edges) - 1):
        s, a_, b_, e_, tw = window(t, dts, W, D, eps, edges[i], edges[i + 1])
        vals.append(f"{edges[i]:.0f}:{a_/b_:.2f}/{a_:.3f}")
    print("  10-tau blocks t0:T_ps/W0  " + " ".join(vals))
