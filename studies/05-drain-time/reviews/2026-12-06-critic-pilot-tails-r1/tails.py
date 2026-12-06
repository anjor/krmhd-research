"""Critic: per-tail D(3)/eps, T_ps D(3)/W0(0), scatter, <gamma_scalar> by routes A and A', from the raw tail npz.

Independent of code/tail_sink.py: D(tau) is taken from the accumulated loss differenced over a window
(total loss in [tau-h, tau+h] / elapsed time), and the sink is checked against dW0/dt.
"""
import glob
from pathlib import Path

import numpy as np

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research")
EPS, TPS, TPS_ERR, A = 0.30519, 2.043, 0.06, 3.0
G_ST, G_ST_ERR = 0.5113931340804346, 0.018359734561053064

runs = sorted(glob.glob(str(ROOT / "studies/05-drain-time/data/pilot/P1_pilot-tail-n64-t*/")))
rows = []
for d in runs:
    d = Path(d)
    z = np.load(d / f"{d.name}.npz")
    t = z["ts__t"] - z["ts__t"][0]
    W0 = z["ts__pWm"][:, 0]
    loss0 = np.cumsum(z["ts__acc_loss_eta"][:, 0])          # accumulated perpendicular loss of m = 0 (energy)
    lossnu0 = np.cumsum(z["ts__acc_loss_nu"][:, 0])
    inj = np.cumsum(z["ts__acc_inj_g"])
    errW0 = np.cumsum(z["ts__acc_err_Wm"][:, 0])
    tacc = np.cumsum(z["ts__acc_sum_dt"])
    assert np.allclose(tacc, t, atol=1e-9), "acc_sum_dt does not tile t"
    # budget of W0: W0(t) - W0(0) + loss0 + lossnu0 - inj  (the remainder is transfer to m=1 plus stepping error)
    resid = W0 - W0[0] + loss0 + lossnu0 - inj
    i3 = np.argmin(abs(t - 3))
    # D over windows: (loss(t_b) - loss(t_a))/(t_b - t_a), with the window [3-h, 3+h]
    def Dwin(c, h):
        a, b = np.argmin(abs(t - (c - h))), np.argmin(abs(t - (c + h)))
        return (loss0[b] - loss0[a]) / (t[b] - t[a])
    D3 = {h: Dwin(3.0, h) for h in (0.05, 0.1, 0.2, 0.5)}
    D0 = (loss0[np.argmin(abs(t - 0.2))] - 0) / t[np.argmin(abs(t - 0.2))]
    # instantaneous dW0/dt at 3 from a local fit of W0 (independent sink check)
    m = abs(t - 3) <= 0.1
    dW = -np.polyfit(t[m], W0[m], 1)[0]
    rows.append(dict(name=d.name[:26], W00=W0[0], D3=D3, D0=D0, dW=dW, W3=np.interp(3, t, W0),
                     resid=resid[i3] / W0[0], inj=inj[-1], nu=lossnu0[-1], errW=errW0[-1], W1=z["ts__pWm"][i3, 1] / W0[i3],
                     tend=t[-1], dt=np.median(np.diff(t))))

print(f"{'tail':28s} W0(0)   D(0..0.2)/eps D(3)/eps[h=.05 .1 .2 .5]   -dW0/dt(3)/eps  T_ps D3/W00   budget resid/W0(0) at 3, inj, nu, W1/W0")
for r in rows:
    print(f"{r['name']:28s} {r['W00']:.4f}  {r['D0'] / EPS:.4f}   " + " ".join(f"{r['D3'][h] / EPS:.4f}" for h in (0.05, 0.1, 0.2, 0.5))
          + f"   {r['dW'] / EPS:.4f}   {TPS * r['D3'][0.1] / r['W00']:.4f}   {r['resid']:.1e} {r['inj']:.1e} {r['nu']:.1e} {r['W1']:.1e}  tend {r['tend']:.2f} dt {r['dt']:.4f}")

for h in (0.1, 0.05, 0.2, 0.5):
    DA = np.array([r["D3"][h] for r in rows])
    W00 = np.array([r["W00"] for r in rows])
    n = len(DA)
    xA = DA / EPS
    xAp = TPS * DA / W00
    print(f"\nh = {h}: D(3)/eps {np.round(xA, 4)} mean {xA.mean():.4f} rel scatter {xA.std(ddof=1) / xA.mean():.4f}")
    print(f"        T_ps D(3)/W0(0) {np.round(xAp, 4)} mean {xAp.mean():.4f} rel scatter {xAp.std(ddof=1) / xAp.mean():.4f}")
    gA = -np.log(xA.mean()) / A
    # delta-method error for route A: rel error of mean / A
    eA_delta = xA.std(ddof=1) / np.sqrt(n) / xA.mean() / A
    jkA = np.array([-np.log(np.delete(xA, i).mean()) / A for i in range(n)])
    eA_jk = np.sqrt((n - 1) / n * np.sum((jkA - jkA.mean()) ** 2))
    gAp = -np.log(TPS * DA.sum() / W00.sum()) / A
    # delta-method for the ratio of means: var(R)/R^2 = (1/n)(cvD^2 + cvW^2 - 2 rho cvD cvW)
    cvD, cvW = DA.std(ddof=1) / DA.mean(), W00.std(ddof=1) / W00.mean()
    rho = np.corrcoef(DA, W00)[0, 1]
    eR = np.sqrt((cvD ** 2 + cvW ** 2 - 2 * rho * cvD * cvW) / n)
    jkAp = np.array([-np.log(TPS * np.delete(DA, i).sum() / np.delete(W00, i).sum()) / A for i in range(n)])
    eAp_jk = np.sqrt((n - 1) / n * np.sum((jkAp - jkAp.mean()) ** 2))
    eAp = np.hypot(eAp_jk, TPS_ERR / TPS / A)
    print(f"  route A : <g> = {gA:.4f}  err jk {eA_jk:.4f}, delta {eA_delta:.4f};  r = {gA / G_ST:.4f} +- {gA / G_ST * np.hypot(eA_jk / gA, G_ST_ERR / G_ST):.4f}")
    print(f"  route A': <g> = {gAp:.4f}  err jk {eAp_jk:.4f} (+T_ps -> {eAp:.4f}), delta (ratio) {eR / A:.4f};  rho(D3,W00) = {rho:.3f}, "
          f"cvD {cvD:.3f} cvW {cvW:.3f};  r = {gAp / G_ST:.4f} +- {gAp / G_ST * np.hypot(eAp / gAp, G_ST_ERR / G_ST):.4f}")
    # ratio-estimator per-tail scatter used by tail-count: std of T_ps D/W00 vs the proper ratio-estimator residual scatter
    R = DA.sum() / W00.sum()
    res = (DA - R * W00) / DA.mean()
    print(f"  ratio-estimator residual scatter (D_i - R W_i)/<D>: {res.std(ddof=1):.4f}  vs scatter of the per-tail ratios {xAp.std(ddof=1) / xAp.mean():.4f}")
