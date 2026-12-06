"""Critic round 2: independent recomputation of r by routes A, A', B with block jackknives."""
import glob, re, json, sys
import numpy as np
from scipy.optimize import least_squares

S = "/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/"
EPS, TPS, TPSE, GS, GSE, A = 0.30519, 2.043, 0.06, 0.5113931340804346, 0.018359734561053064, 3.0
dirs = sorted(glob.glob(S + "data/pilot/P1_pilot-tail-n64-t*_*/") + glob.glob(S + "data/pilot2/P1_pilot2-tail-n64-t*_*/"),
              key=lambda d: int(re.search(r"-t(\d{3})_", d).group(1)))
tags = [int(re.search(r"-t(\d{3})_", d).group(1)) for d in dirs]
T = []
for d in dirs:
    z = np.load(glob.glob(d + "*.npz")[0] if not glob.glob(d + "P1*.npz") else glob.glob(d + "P1*.npz")[0])
    t = z["ts__t"] - z["ts__t"][0]
    W = z["ts__pWm"][:, 0]
    rate = z["ts__acc_loss_eta"][1:, 0] / z["ts__acc_sum_dt"][1:]
    tm = 0.5 * (t[1:] + t[:-1])            # midpoint attribution
    T.append(dict(t=t, W=W, tm=tm, D=rate))

def D_at(s, age, hw=0.1):
    k = np.abs(s["tm"] - age) <= hw
    return s["D"][k].mean()

def D_fd(s, age, hw=0.1):
    t, W = s["t"], s["W"]
    return (np.interp(age - hw, t, W) - np.interp(age + hw, t, W)) / (2 * hw) if age > hw else (W[0] - np.interp(2 * hw, t, W)) / (2 * hw)

n = len(T)
D3 = np.array([D_at(s, A) for s in T]); D0 = np.array([D_at(s, 0.1) for s in T]); W0 = np.array([s["W"][0] for s in T])
D3f = np.array([D_fd(s, A) for s in T])
tmax = min(s["t"][-1] for s in T)

def Smod(th, p):
    g0, g1, tc = p
    return np.exp(-(g1 * th - (g1 - g0) * tc * (1 - np.exp(-th / tc))))

TH = np.linspace(0, 150, 60001)
def Fmod(tau, p):
    Sv = Smod(TH, p)
    c = np.concatenate([[0], np.cumsum(0.5 * (Sv[1:] + Sv[:-1]) * np.diff(TH))])
    tot = c[-1] + Sv[-1] / max(p[1], 1e-6)
    return (tot - np.interp(tau, TH, c)) / tot, tot

def fitB(tau, F, x0s=([0.3, 0.7, 1.0], [0.5, 0.5, 2.0], [0.6, 0.3, 0.5], [0.4, 1.0, 5.0])):
    k = F > 1e-3
    best = None
    for x0 in x0s:
        r = least_squares(lambda p: np.log(np.maximum(Fmod(tau[k], p)[0], 1e-300)) - np.log(F[k]), x0=x0,
                          bounds=([0, 0, 0.01], [5, 5, 50]))
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    mg = (p[1] * A - (p[1] - p[0]) * p[2] * (1 - np.exp(-A / p[2]))) / A
    return mg, Fmod(np.array([0.0]), p)[1], p, best

def est(idx, tau, which):
    if which == "A":
        return -np.log(D3[idx].mean() / EPS) / A
    if which == "Af":
        return -np.log(D3f[idx].mean() / EPS) / A
    if which == "Ap":
        return -np.log(TPS * D3[idx].sum() / W0[idx].sum()) / A
    if which == "Bfree":   # model-free: S(3) = sum D(3)/sum D(0+)
        return -np.log(D3[idx].sum() / D0[idx].sum()) / A
    if which == "B":
        Ws = np.array([np.interp(tau, T[i]["t"], T[i]["W"]) for i in idx])
        return fitB(tau, Ws.sum(0) / Ws[:, 0].sum())[0]

def jk(idx_all, blocks, f):
    v = np.array([f(np.setdiff1d(idx_all, b)) for b in blocks])
    m = len(v)
    return np.sqrt((m - 1) / m * ((v - v.mean()) ** 2).sum())

tau = np.linspace(0, tmax, 301)
out = {}
for label, idx_all in [("20", np.arange(n)), ("18", np.arange(2, n))]:
    nn = len(idx_all)
    res = {}
    for w in ["A", "Af", "Ap", "Bfree", "B"]:
        g = est(idx_all, tau, w)
        ses = {}
        for b in [1, 2, 3, 4, 5, 6] if w != "B" else [1, 4, 5]:
            blocks = [idx_all[i:i + b] for i in range(0, nn, b)]
            ses[b] = jk(idx_all, blocks, lambda ii: est(ii, tau, w))
        # block 4 with offsets
        offs = {}
        for o in [1, 2, 3]:
            blocks = [idx_all[:o]] + [idx_all[i:i + 4] for i in range(o, nn, 4)]
            offs[o] = jk(idx_all, blocks, lambda ii: est(ii, tau, w))
        se4 = ses[4] if w != "Ap" else np.hypot(ses[4], TPSE / TPS / A)
        r = g / GS; er = r * np.hypot(se4 / g, GSE / GS)
        res[w] = dict(g=g, r=r, r_err4=er, se=ses, se4_offsets=offs)
        print(label, w, f"g={g:.4f} r={r:.4f} +- {er:.4f}", {k: round(v, 4) for k, v in ses.items()}, "offsets", {k: round(v, 4) for k, v in offs.items()})
    # paired differences, block 4
    blocks = [idx_all[i:i + 4] for i in range(0, nn, 4)]
    for a_, b_ in [("B", "A"), ("B", "Ap"), ("Ap", "A"), ("Bfree", "Ap"), ("B", "Bfree")]:
        d = est(idx_all, tau, a_) - est(idx_all, tau, b_)
        se = jk(idx_all, blocks, lambda ii: est(ii, tau, a_) - est(ii, tau, b_))
        print(label, f"paired {a_}-{b_}: {d:+.4f} +- {se:.4f} ({d/se:+.1f} sigma)")
    out[label] = res

# Route B fit diagnostics (20)
Ws = np.array([np.interp(tau, s["t"], s["W"]) for s in T]); F = Ws.sum(0) / Ws[:, 0].sum()
mg, Tb, p, fr = fitB(tau, F)
k = F > 1e-3
print("B fit p", p, "mg", mg, "implied Tps", Tb, "  sumW0/sumD0+ =", W0.sum() / D0.sum(), " sumW0/(n eps)=", W0.mean() / EPS)
resid = np.log(Fmod(tau[k], p)[0]) - np.log(F[k])
print("B log resid rms", np.sqrt((resid ** 2).mean()), "max", np.abs(resid).max(), "tau range", tau[k][-1])
# fit-window sensitivity
for cut in [1e-2, 3e-3, 1e-3, 3e-4]:
    kk = F > cut
    rr = least_squares(lambda q: np.log(Fmod(tau[kk], q)[0]) - np.log(F[kk]), x0=p, bounds=([0, 0, 0.01], [5, 5, 50]))
    q = rr.x
    print(f"  cut {cut}: mg={(q[1]*A-(q[1]-q[0])*q[2]*(1-np.exp(-A/q[2])))/A:.4f}, p={np.round(q,3)}, Tps={Fmod(np.array([0.]), q)[1]:.3f}")
# model S(3) vs data-based S(3) under the fit's own normalisation
print("model S(3)", Smod(np.array([A]), p)[0], " data sumD3/sumD0+", D3.sum() / D0.sum(), " T_ps sumD3/sumW0", TPS * D3.sum() / W0.sum(), " sumD3/(n eps)", D3.mean() / EPS)
print("D0+/eps mean", D0.mean() / EPS, "W0/(eps Tps) mean", W0.mean() / (EPS * TPS))
json.dump({k: {w: {kk: (vv if not isinstance(vv, dict) else {str(a): b for a, b in vv.items()}) for kk, vv in d.items()} for w, d in v.items()} for k, v in out.items()},
          open(S + "reviews/2026-12-06-critic-pilot20-r2/check.json", "w"), indent=1, default=float)
