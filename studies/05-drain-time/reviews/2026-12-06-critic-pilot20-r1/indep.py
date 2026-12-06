"""Critic: independence of tails, 18-tail subset, route agreement, and the forced run's eps, T_ps, W0 autocorrelation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import recompute as R  # noqa: E402  (re-runs the 20-tail computation on import)

T, tags, n = R.T, np.array(R.tags), R.n
EPS, TPS, TPS_E, GS, GS_E, A = R.EPS, R.TPS, R.TPS_E, R.GS, R.GS_E, R.A
DA = np.array([R.D_at(s, A, 0.1, "De") for s in T])
W00 = R.W00
Fs = R.Fs

print("\n==== forced run: eps, T_ps, autocorrelation of W0 and of D")
src = R.ROOT / "paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653"
z = np.load(src / f"{src.name}.npz")
t = z["ts__t"]; sdt = z["ts__acc_sum_dt"]
inj = z["ts__acc_inj_g"]; W0 = z["ts__pWm"][:, 0]; le = z["ts__acc_loss_eta"][:, 0]
print("forced run t range", t[0], t[-1], "samples", len(t))
for t0 in (0, 3, 5, 10):
    m = t > t0
    e = inj[m].sum() / sdt[m].sum()
    print(f"  t>{t0}: <inj_g> = {e:.5f}, <loss_eta0> = {le[m].sum()/sdt[m].sum():.5f}, <W0> = {np.average(W0[m], weights=None):.4f}, "
          f"<W0>/eps = {np.mean(W0[m])/e:.3f}")
# W0 at the tail start times vs tails' W0(0)
print("  W0 forced at tags vs tail W0(0):", [(int(g), round(float(np.interp(g, t, W0)), 4), round(float(w), 4)) for g, w in zip(tags, W00)][:6])
m = t > 5
tu = np.arange(5, t[-1], 0.1)
w = np.interp(tu, t, W0); w = w - w.mean()
rate = np.where(sdt > 0, le / np.where(sdt > 0, sdt, 1), np.nan)
dd = np.interp(tu, t[1:], rate[1:]); dd = dd - dd.mean()
for name, x in (("W0", w), ("D_eta0", dd)):
    ac = [np.sum(x[:len(x) - k] * x[k:]) / np.sum(x * x) for k in range(0, 160)]
    print(f"  ACF {name}: lag 1,2,3,5,7,10 tau_A:", [round(ac[int(l * 10)], 2) for l in (1, 2, 3, 5, 7, 10)],
          " integral time (to first zero):", round(0.1 * np.sum(ac[:next((i for i, a in enumerate(ac) if a < 0), len(ac))]), 2))

print("\n==== correlation between adjacent tails")
x = TPS * DA / W00            # the per-tail quantity behind route A'
y = DA / EPS                  # route A
for name, v in (("T_ps D(3)/W0(0)", x), ("D(3)/eps", y), ("W0(0)", W00)):
    vv = v - v.mean()
    # lag-1 over consecutive tags (5 tau_A spacing; last pair 3 tau_A)
    r1 = np.sum(vv[:-1] * vv[1:]) / np.sum(vv * vv)
    r2 = np.sum(vv[:-2] * vv[2:]) / np.sum(vv * vv)
    print(f"  {name:18s} lag-1 r = {r1:+.2f}, lag-2 r = {r2:+.2f}  (white-noise 1-sigma ~ {1/np.sqrt(n):.2f})")
# Correlation of the residual of the ratio estimator: e_i = D_i - R W_i (what A' error actually depends on)
Rr = DA.sum() / W00.sum()
e = DA - Rr * W00; e = e - e.mean()
print(f"  ratio-estimator residual D-RW lag-1 r = {np.sum(e[:-1]*e[1:])/np.sum(e*e):+.2f}, lag-2 {np.sum(e[:-2]*e[2:])/np.sum(e*e):+.2f}")

# random-shuffle null for lag-1 of residual
rng = np.random.default_rng(1)
null = []
for _ in range(20000):
    p = rng.permutation(e)
    null.append(np.sum(p[:-1] * p[1:]) / np.sum(p * p))
null = np.array(null)
obs = np.sum(e[:-1]*e[1:])/np.sum(e*e)
print(f"  permutation p(lag-1 >= obs) = {np.mean(null >= obs):.3f}, null 95% range {np.percentile(null,2.5):.2f}..{np.percentile(null,97.5):.2f}")

print("\n==== jackknife over single tails vs blocks of 2, 3, 4 adjacent tails (route A', A, B)")
gA, gAp = R.gA, R.gAp
def blocks(b):
    return [list(range(i, min(i + b, n))) for i in range(0, n, b)]
for b in (1, 2, 3, 4, 5):
    eA = R.jk(gA, [DA], blocks(b)); eAp = R.jk(gAp, [DA, W00], blocks(b))
    print(f"  block {b}: se route A = {eA:.4f}, route A' (no T_ps) = {eAp:.4f}, A' with T_ps = {np.hypot(eAp, TPS_E/TPS/A):.4f}")
# route B blocks of 2 and 4
for b in (2, 4):
    gb = np.array([R.fitB(np.delete(Fs, g, 0).mean(0))[0] for g in blocks(b)])
    k = len(gb)
    print(f"  block {b}: se route B = {np.sqrt((k-1)/k*np.sum((gb-gb.mean())**2)):.4f}")

print("\n==== bootstrap of route A' (single tails), and the spread of the per-tail quantity")
bs = []
for _ in range(20000):
    i = rng.integers(0, n, n)
    bs.append(gAp(DA[i], W00[i]))
bs = np.array(bs)
print(f"  bootstrap se A' = {bs.std():.4f};  naive se from per-tail x: std/sqrt(n) of -ln(x)/3 = {np.std(-np.log(x)/3, ddof=1)/np.sqrt(n):.4f}")

print("\n==== route agreement (paired jackknife of differences)")
gB_jk = np.array([R.fitB(np.delete(Fs, i, 0).mean(0))[0] for i in range(n)])
gA_jk = np.array([gA(np.delete(DA, i)) for i in range(n)])
gAp_jk = np.array([gAp(np.delete(DA, i), np.delete(W00, i)) for i in range(n)])
full = dict(A=gA(DA), Ap=gAp(DA, W00), B=R.fitB(Fs.mean(0))[0])
jkv = dict(A=gA_jk, Ap=gAp_jk, B=gB_jk)
for a, b in (("A", "Ap"), ("B", "Ap"), ("B", "A")):
    d = jkv[a] - jkv[b]
    se = np.sqrt((n - 1) / n * np.sum((d - d.mean()) ** 2))
    extra = (TPS_E / TPS / A) if "Ap" in (a, b) else 0.0
    print(f"  {a} - {b} = {full[a]-full[b]:+.4f} +- {se:.4f} (jk, tails) ; with T_ps err {np.hypot(se, extra):.4f}")

print("\n==== 18 tails: drop t010, t015")
keep = ~np.isin(tags, [10, 15])
D18, W18, F18 = DA[keep], W00[keep], Fs[keep]
a, ea = gA(D18), R.jk(gA, [D18])
ap, eap = gAp(D18, W18), np.hypot(R.jk(gAp, [D18, W18]), TPS_E / TPS / A)
mb = R.fitB(F18.mean(0))[0]
gb = np.array([R.fitB(np.delete(F18, i, 0).mean(0))[0] for i in range(len(D18))])
k = len(gb); eb = np.sqrt((k - 1) / k * np.sum((gb - gb.mean()) ** 2))
for nm, g, e_ in (("A", a, ea), ("A'", ap, eap), ("B", mb, eb)):
    r = g / GS; er = r * np.hypot(e_ / g, GS_E / GS)
    print(f"  route {nm}: <g> = {g:.4f} +- {e_:.4f}; r = {r:.3f} +- {er:.3f}")
# the change itself, against the leave-two-out spread
print("  per-tail x for t010, t015:", np.round(x[~keep], 3), " mean x of others", round(x[keep].mean(), 3), "sd", round(x[keep].std(ddof=1), 3))
# random leave-2-out distribution of route A shift
sh = []
for _ in range(5000):
    drop = rng.choice(n, 2, replace=False)
    sh.append(gA(np.delete(DA, drop)) - gA(DA))
sh = np.array(sh)
print(f"  route A shift from dropping t010,t015: {a - gA(DA):+.4f}; random leave-2-out shifts 95%: {np.percentile(sh,2.5):+.4f}..{np.percentile(sh,97.5):+.4f}")

print("\n==== route B fit quality and implied T_ps")
pB = R.fitB(Fs.mean(0))[1]
g0, g1, tc = pB
th = np.linspace(0, 120, 60001)
S = np.exp(-(g1 * th - (g1 - g0) * tc * (1 - np.exp(-th / tc))))
print(f"  fit params {np.round(pB,3)}; implied T_ps = int S = {np.trapezoid(S, th):.3f} (measured {TPS}); S_fit(3) = {np.exp(-(g1*3-(g1-g0)*tc*(1-np.exp(-3/tc)))):.4f}")
Fmod = R.Fmodel(pB, R.tau)
for tt in (0.5, 1, 2, 3, 5, 8, 12):
    print(f"   tau={tt}: F data {np.interp(tt, R.tau, Fs.mean(0)):.4f}  model {np.interp(tt, R.tau, Fmod):.4f}")
# fit restricted to tau <= 6
tau6 = R.tau[R.tau <= 6]
from scipy.optimize import least_squares
f6 = least_squares(lambda p: R.Fmodel(p, tau6) - Fs.mean(0)[R.tau <= 6], x0=pB, bounds=([0, 0, 0.01], [5, 5, 50]))
g0, g1, tc = f6.x
print(f"  fit to tau<=6 only: params {np.round(f6.x,3)}, <g> over 0-3 = {g1 - (g1-g0)*tc*(1-np.exp(-A/tc))/A:.4f}")
# fit in log space (weights late times)
fl = least_squares(lambda p: np.log(R.Fmodel(p, R.tau[1:])) - np.log(Fs.mean(0)[1:]), x0=pB, bounds=([0, 0, 0.01], [5, 5, 50]))
g0, g1, tc = fl.x
print(f"  fit in log F: params {np.round(fl.x,3)}, <g> over 0-3 = {g1 - (g1-g0)*tc*(1-np.exp(-A/tc))/A:.4f}")
