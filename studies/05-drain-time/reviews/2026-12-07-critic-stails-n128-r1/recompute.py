"""Critic recompute: <gamma_perp> over ages 0-3 for the 128^3 streaming tails, by step 8 directly (not step 9),
with ensemble sums, several bin choices, and an S(0)-normalised variant; plus parent eps/T_st and per-tail values."""
import glob, json
import numpy as np
R = "/Users/anjor/repos/anjor/krmhd-research/"
P = R + "paper/phase-velocity-slices/data/P1_forced-beta0p3-n128_20261018_184515/P1_forced-beta0p3-n128_20261018_184515.npz"
z = np.load(P)
t = z["ts__t"]; dt = z["ts__acc_sum_dt"]; inj = z["ts__acc_inj_g"]; W = z["ts__pWm"].sum(1)
print("parent t range", t[0], t[-1], "n", len(t))
for lo, hi in [(t[-1]-50, t[-1]), (15, 65), (0, 20), (20, 40), (40, 60), (60, 80), (80, t[-1])]:
    s = (t > lo) & (t <= hi)
    e = inj[s].sum()/dt[s].sum(); Wb = np.sum(W[s]*dt[s])/dt[s].sum()
    print(f"parent window {lo:6.1f}-{hi:6.1f}: eps={e:.4f} <W>={Wb:.4f} T={Wb/e:.3f}")
# parent W at the tails' start times
for ts0 in [20, 30, 40, 50, 60]:
    i = np.argmin(abs(t-ts0)); print("parent W at", ts0, t[i], W[i])
eps_win = inj[t >= t[-1]-50].sum()/dt[t >= t[-1]-50].sum()
Tst = np.sum((W*dt)[t >= t[-1]-50])/dt[t >= t[-1]-50].sum()/eps_win
tails = []
for f in sorted(glob.glob(R + "studies/05-drain-time/data/stails-n128/P1_*/P1_*.npz")):
    q = np.load(f); tt = q["ts__t"] - q["ts__t"][0]; d = q["ts__acc_sum_dt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        Dp = q["ts__acc_loss_eta"].sum(1)/d; Dn = q["ts__acc_loss_nu"].sum(1)/d
    # time-centre of each interval
    tc = np.concatenate([[np.nan], 0.5*(tt[1:]+tt[:-1])])
    tails.append(dict(name=f.split("/")[-2], t=tt, tc=tc, Dp=Dp, Dn=Dn, W=q["ts__pWm"].sum(1),
                      errW=np.nansum(abs(q["ts__acc_err_W"][1:])), loss=np.nansum(q["ts__acc_loss_eta"][1:])+np.nansum(q["ts__acc_loss_nu"][1:]),
                      Wdrop=q["ts__pWm"].sum(1)[0]-q["ts__pWm"].sum(1)[-1]))
for s in tails:
    print(s["name"], "W0", round(s["W"][0], 4), "W0/(eps T)", round(s["W"][0]/(eps_win*Tst), 3),
          "Dtot first/eps", round((s["Dp"][1]+s["Dn"][1])/eps_win, 3), "budget |err|/loss", s["errW"]/s["loss"],
          "Wdrop vs loss", s["Wdrop"], s["loss"])
def interp_mean(key, grid, ts, usec=True):
    # each tail's rate interpolated (piecewise-constant over its interval) onto a fine grid, ensemble mean
    out = []
    for s in ts:
        tt = s["t"]; x = s[key]
        idx = np.searchsorted(tt, grid, side="right")  # interval closing at tt[idx]
        idx = np.clip(idx, 1, len(tt)-1)
        out.append(x[idx])
    return np.mean(out, axis=0)
def gperp(ts, eps, norm0=False, h=0.0):
    g = np.linspace(1e-6, 3.0, 3001)
    Dp = interp_mean("Dp", g, ts); Dn = interp_mean("Dn", g, ts)
    # smooth over +-h by running mean if requested
    if h > 0:
        k = int(round(h/(g[1]-g[0]))); ker = np.ones(2*k+1)/(2*k+1)
        Dp = np.convolve(np.pad(Dp, k, mode="edge"), ker, "valid"); Dn = np.convolve(np.pad(Dn, k, mode="edge"), ker, "valid")
    Stot = (Dp+Dn)/eps
    # step 8 integrated: int gamma_perp = -int dDp/(Dp+Dn); with S(0)=1 assumed, gamma_perp integral is independent of eps!
    I8 = -np.sum(np.diff(Dp)/(0.5*(Dp[1:]+Dp[:-1])+0.5*(Dn[1:]+Dn[:-1])))
    # step 9: -ln S(3) + int dC/S
    I9 = -np.log(Stot[-1]) + np.sum(np.diff(Dn)/(0.5*(Dp[1:]+Dp[:-1])+0.5*(Dn[1:]+Dn[:-1])))
    I9n = I9 + np.log(Stot[0])
    return I8/3, I9/3, I9n/3, Stot[0], Stot[-1]
for label, epsx in [("A (parent eps)", eps_win), ("A' (sum W0/(n T))", np.mean([s["W"][0] for s in tails])/Tst)]:
    for h in [0.0, 0.05, 0.1]:
        g8, g9, g9n, S0, S3 = gperp(tails, epsx, h=h)
        print(f"{label} smooth h={h}: step8 {g8:.4f}  step9 {g9:.4f}  step9/S(0) {g9n:.4f}  S(0) {S0:.3f} S(3) {S3:.4f}")
    # jackknife leave-one-tail-out on step 9 and step 8
    n = len(tails); v9 = []; v8 = []
    for k in range(n):
        sub = [s for j, s in enumerate(tails) if j != k]
        e = epsx if label.startswith("A ") else np.mean([s["W"][0] for s in sub])/Tst
        a = gperp(sub, e); v8.append(a[0]); v9.append(a[1])
    v8 = np.array(v8); v9 = np.array(v9)
    print("  jk err step9", np.sqrt((n-1)/n*np.sum((v9-v9.mean())**2)), " step8", np.sqrt((n-1)/n*np.sum((v8-v8.mean())**2)))
# per-tail step 9 with per-tail eps_eff = W0_i/T
print("per-tail:")
for s in tails:
    a = gperp([s], s["W"][0]/Tst); b = gperp([s], eps_win)
    print(f"  {s['name'][:20]} step8 {a[0]:.4f} step9(own W0) {a[1]:.4f} S0(own) {a[3]:.3f}  step9(eps) {b[1]:.4f} S0(eps) {b[3]:.3f}")
# route W: int_0^3 S = (W(0)-W(3))/eps ; compare with int of (Dp+Dn)/eps
W0 = np.mean([s["W"][0] for s in tails]); W3 = np.mean([np.interp(3.0, s["t"], s["W"]) for s in tails])
print("W0mean", W0, "W3mean", W3, "eps*T", eps_win*Tst)
