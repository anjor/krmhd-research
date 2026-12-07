"""Critic: is S(0) != 1 a restart artefact or the sampled states? Compare each tail's first-bin loss rate with the
forced parent's loss rate at the same instant, and the parent's D/W there against 1/T_st."""
import glob
import numpy as np
R = "/Users/anjor/repos/anjor/krmhd-research/"
z = np.load(R + "paper/phase-velocity-slices/data/P1_forced-beta0p3-n128_20261018_184515/P1_forced-beta0p3-n128_20261018_184515.npz")
t = z["ts__t"]; dt = z["ts__acc_sum_dt"]
D = (z["ts__acc_loss_eta"].sum(1)+z["ts__acc_loss_nu"].sum(1))/np.where(dt > 0, dt, np.nan)
W = z["ts__pWm"].sum(1)
s = t >= t[-1]-50; eps = z["ts__acc_inj_g"][s].sum()/dt[s].sum(); T = np.sum(W[s]*dt[s])/dt[s].sum()/eps
print("parent: eps", eps, "T_st", T, "<D>/eps", np.sum(D[s]*dt[s])/dt[s].sum()/eps, "sample spacing", np.median(np.diff(t)))
for f in sorted(glob.glob(R + "studies/05-drain-time/data/stails-n128/P1_*/P1_*.npz")):
    q = np.load(f); tt = q["ts__t"]-q["ts__t"][0]; d = q["ts__acc_sum_dt"]
    Dt = (q["ts__acc_loss_eta"].sum(1)+q["ts__acc_loss_nu"].sum(1))/np.where(d > 0, d, np.nan)
    t0 = int(f.split("-t")[2][:3])
    m = (t > t0-0.06) & (t <= t0+0.06)
    print(f"t0={t0}: tail D first two/eps {Dt[1]/eps:.3f} {Dt[2]/eps:.3f} (ages {tt[1]:.3f},{tt[2]:.3f}); parent D/eps near t0 {np.round(D[m]/eps,3)} at {np.round(t[m],3)}; tail D0*T/W0 {Dt[1]*T/q['ts__pWm'].sum(1)[0]:.3f}")
# parent-wide: distribution of D(t)*T/W(t) and D/eps over the window, to size the per-state scatter of S(0)
x = (D*T/W)[s]; y = (D/eps)[s]
print("parent D*T/W over window: mean", np.nanmean(x), "std", np.nanstd(x), "; D/eps std", np.nanstd(y))
