"""Critic: T = 1/median_{2<=m<=16}(D_perp(m)/W(m)) of the streaming runs from raw npz (no P1 helpers), block errors,
the m = 0 value, flow statistics, and T_ps of the s0 control on matched windows."""
import numpy as np
R = "/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/"
def load(rid):
    z = np.load(R + rid + "/" + rid + ".npz"); return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
def avg(ts, a, b):
    t = ts["t"]; i0 = np.searchsorted(t, a - 1e-9); i1 = np.searchsorted(t, b + 1e-9) - 1
    d = np.diff(t[i0:i1+1]); L = d.sum()
    W = np.tensordot(d, 0.5 * (ts["pWm"][i0:i1] + ts["pWm"][i0+1:i1+1]), axes=(0, 0)) / L
    D = ts["acc_loss_eta"][i0+1:i1+1].sum(0) / L
    eps = ts["acc_inj_g"][i0+1:i1+1].sum() / L
    EA = np.sum(d * 0.5 * (ts["E"][i0:i1] + ts["E"][i0+1:i1+1])) / L
    epsA = ts["acc_inj_A"][i0+1:i1+1].sum() / L
    return W, D, eps, EA, epsA, t[i0], t[i1]
def T_of(W, D):
    m = np.arange(len(W)); return 1 / np.median((D / W)[(m >= 2) & (m <= 16)])
s0 = load("P1_forced-s0dt_20261126_195653")
def Tps(a, b):
    W, D, *_ = avg(s0, a, b); return W[0] / D[0]
def blocks_se(f, a, b, nb):
    e = np.linspace(a, b, nb + 1); v = np.array([f(e[k], e[k+1]) for k in range(nb)])
    return v, v.std(ddof=1) / np.sqrt(nb) / v.mean()
Tps_full = Tps(3.019, 103); _, rse_ps = blocks_se(Tps, 3.019, 103, 4)
print(f"s0: T_ps[3,103]={Tps_full:.4f} rel se {rse_ps:.4f}")
W, D, eps, EA, epsA, a, b = avg(s0, 3.019, 103); print(f"s0 flow: E_A={EA:.4f} eps_A={epsA:.4f} eps_g={eps:.4f}")
for rid, win in [("P1_forced-beta1_20261015_122613", (3.0, 53.0)), ("P1_forced-beta0p3-m64_20261018_144656", (16.0, 66.0))]:
    ts = load(rid); t = ts["t"]; a0 = t[np.searchsorted(t, t[-1] - (win[1]-win[0]) - 1e-12)]
    W, D, eps, EA, epsA, ta, tb = avg(ts, a0, t[-1])
    T = T_of(W, D); T0 = W[0] / D[0]
    print(f"\n{rid} window [{ta:.3f},{tb:.3f}] T={T:.4f} 1/T={1/T:.5f}  W0/D0 (m=0)={T0:.4f}  W/eps_total={W.sum()/eps:.4f}"
          f"  E_A={EA:.4f} eps_A={epsA:.4f} eps_g={eps:.4f}")
    for nb in [2, 4, 5, 8]:
        v, rse = blocks_se(lambda x, y: 1 / T_of(*avg(ts, x, y)[:2]), a0, t[-1], nb)
        print(f"  {nb} blocks of 1/T: {np.round(v,4)} rel se {rse:.4f}")
    r = T / Tps_full; sig = r * np.hypot(rse_ps, blocks_se(lambda x, y: 1 / T_of(*avg(ts, x, y)[:2]), a0, t[-1], 4)[1])
    print(f"  T/T_ps = {r:.4f} +- {sig:.4f}   (m=0 version: W0/D0 over T_ps = {T0/Tps_full:.4f})")
    # T_ps on a window of the same length and position (relative to t=0 hand-off)
    tm = Tps(ta, min(tb, 103)); print(f"  T_ps on same t-window [{ta:.2f},{tb:.2f}] = {tm:.4f}; T/T_ps there = {T/tm:.4f}")
    # also sink rate at small m
    q = D / W; print("  D/W m=0..4,8,16:", np.round(q[[0,1,2,3,4,8,16]], 4))
# s0 sliding 50-tau windows
for a in [3, 16, 28, 40, 53]:
    print(f"T_ps[{a},{a+50}] = {Tps(a, a+50):.4f}")
