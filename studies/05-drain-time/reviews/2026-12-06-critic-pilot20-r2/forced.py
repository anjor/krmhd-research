"""Forced-run check of block-jackknife adequacy, and the route-B jackknife jump at 18 tails, offset 3."""
import numpy as np, sys
sys.argv = ["x"]
exec(open("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-06-critic-pilot20-r2/check.py").read().split("tau = np.linspace(0, tmax, 301)")[0])
tau = np.linspace(0, tmax, 301)
z = np.load("/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653/P1_forced-s0dt_20261126_195653.npz")
t, W = z["ts__t"], z["ts__pWm"][:, 0]
ts = np.array(tags, float)
Wi = np.interp(ts, t, W)
print("W0 at start times from forced run vs tails' W0(0): max rel diff", np.abs(Wi / W0 - 1).max())
# autocovariance of W0 over t in [5, 103] on a 0.5 tau_A grid
g = np.arange(5, 103.0001, 0.5); w = np.interp(g, t, W); w = w - w.mean()
def C(lag):
    k = int(round(lag / 0.5)); return np.mean(w[: len(w) - k] * w[k:]) if k < len(w) else 0.0
for L in [0, 5, 10, 15, 20, 30, 40]:
    print(f"  C({L})/C(0) = {C(L)/C(0):+.3f}")
for maxlag in [5, 10, 20, 30, 1e9]:
    V = np.mean([[C(abs(a - b)) if abs(a - b) <= maxlag else 0.0 for b in ts] for a in ts])
    print(f"  rel se of mean W0 at 20 start times, autocov truncated at {maxlag}: {np.sqrt(max(V,0))/W.mean():.4f}")
for b in [1, 2, 4, 5]:
    blocks = [np.arange(n)[i:i + b] for i in range(0, n, b)]
    v = np.array([W0[np.setdiff1d(np.arange(n), bb)].mean() for bb in blocks]); m = len(v)
    print(f"  block-{b} jackknife rel se of mean W0(0): {np.sqrt((m-1)/m*((v-v.mean())**2).sum())/W0.mean():.4f}")
# route B leave-block-out values, 18 tails offset 3
idx_all = np.arange(2, n)
blocks = [idx_all[:3]] + [idx_all[i:i + 4] for i in range(3, len(idx_all), 4)]
for bb in blocks:
    ii = np.setdiff1d(idx_all, bb)
    Ws = np.array([np.interp(tau, T[i]["t"], T[i]["W"]) for i in ii])
    mg, Tb, p, fr = fitB(tau, Ws.sum(0) / Ws[:, 0].sum())
    print("  18/off3 drop", [tags[i] for i in bb], f"B={mg:.4f}", np.round(p, 3), f"Tps={Tb:.3f}", " Bfree=", round(est(ii, tau, 'Bfree'), 4), " A'=", round(est(ii, tau, 'Ap'), 4))
