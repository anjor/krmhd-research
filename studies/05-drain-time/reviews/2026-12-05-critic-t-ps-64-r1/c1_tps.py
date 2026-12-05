"""Critic recomputation of T_ps = W0/D_perp,0 for P1_forced-s0dt from the raw npz, no P1 helpers."""
import numpy as np, json, sys
R = "/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/"
rid = "P1_forced-s0dt_20261126_195653"
z = np.load(R + rid + "/" + rid + ".npz")
t = z["ts__t"]; sdt = z["ts__acc_sum_dt"]
print("t0,t1,n", t[0], t[-1], len(t), "sum dt check", np.allclose(np.diff(t), sdt[1:]), sdt[0])
pW = z["ts__pWm"]; Wm = z["ts__Wm"]
print("pWm vs Wm ratio at end", pW[-1] / Wm[-1], "p", z["p"])
le = z["ts__acc_loss_eta"]; inj = z["ts__acc_inj_g"]; Dp = z["ts__Dperp"]
# early time series of W0
for tt in [0, 0.5, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30]:
    i = np.argmin(abs(t - tt)); print(f"t={t[i]:6.2f} W0={pW[i,0]:.4f} Dperp_inst={Dp[i,0]:.4f}")
def tps(t0, t1):
    i0 = np.searchsorted(t, t0); i1 = np.searchsorted(t, t1, side="right") - 1
    # samples i0..i1, intervals (i0,i0+1]..(i1-1,i1]
    d = np.diff(t[i0:i1+1])
    W0 = np.sum(d * 0.5 * (pW[i0:i1, 0] + pW[i0+1:i1+1, 0])) / d.sum()
    D0 = le[i0+1:i1+1, 0].sum() / d.sum()
    eps = inj[i0+1:i1+1].sum() / d.sum()
    Dinst = np.sum(d * 0.5 * (Dp[i0:i1, 0] + Dp[i0+1:i1+1, 0])) / d.sum()
    dW = (pW[i1, 0] - pW[i0, 0]) / d.sum()
    return W0, D0, eps, Dinst, dW, t[i0], t[i1]
for (a, b) in [(3.019, 103), (10, 103), (20, 103), (28.01, 103), (53, 103)]:
    W0, D0, eps, Di, dW, ta, tb = tps(a, b)
    print(f"[{ta:.2f},{tb:.2f}] W0={W0:.5f} D0={D0:.5f} T_ps={W0/D0:.4f} eps={eps:.5f} W0/eps={W0/eps:.4f} D_inst={Di:.5f} dW/dt={dW:.2e}")
# four blocks over final 100
edges = np.linspace(t[-1] - 100, t[-1], 5)
Tb = []
for b in range(4):
    W0, D0, eps, Di, dW, ta, tb = tps(edges[b] - 1e-9, edges[b+1] + 1e-9)
    Tb.append(W0 / D0); print(f"block [{ta:.2f},{tb:.2f}] T={W0/D0:.4f} W0/eps={W0/eps:.4f}")
Tb = np.array(Tb); print("mean", Tb.mean(), "sd/2", Tb.std(ddof=1) / 2, "range", Tb.min(), Tb.max())
# also 8 and 2 blocks, and blocks of the ratio of means vs mean of ratios
for nb in [2, 5, 8, 10]:
    e = np.linspace(t[-1] - 100, t[-1], nb + 1)
    T = np.array([(lambda r: r[0] / r[1])(tps(e[k] - 1e-9, e[k+1] + 1e-9)) for k in range(nb)])
    print(nb, "blocks: se", T.std(ddof=1) / np.sqrt(nb), "mean", T.mean())
# autocorrelation of W0 and of the T-like series over [3,103] uniform grid
tu = np.linspace(3.02, 103, 5001); y = np.interp(tu, t, pW[:, 0]); y -= y.mean()
ac = np.correlate(y, y, "full")[len(y)-1:]; ac /= ac[0]; st = np.argmax(ac <= 0)
print("tau_int W0", np.trapezoid(ac[:st], dx=tu[1]-tu[0]))
