"""Critic recomputation of r from the 20 forcing-off tails at 64^3 (independent of code/tail_sink.py).

Loss rate of g0 two ways: (i) acc_loss_eta[:,0]/acc_sum_dt (exact per interval), (ii) -dW0/dt from pWm[:,0] (finite
difference), to check the diagnostic. S(3) evaluated with several averaging windows. Route B by a direct estimate
S(3)/S(0) = F'(3)/F'(0) and by my own fit of the 3-parameter gamma model done with an analytic survival integral.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid

ROOT = Path("/Users/anjor/repos/anjor/krmhd-research")
ST = ROOT / "studies/05-drain-time"
EPS, TPS, TPS_E = 0.30519, 2.043, 0.06
GS, GS_E = 0.5113931340804346, 0.018359734561053064
A = 3.0

dirs = sorted(glob.glob(str(ST / "data/pilot/P1_pilot-tail-n64-t*_*")) + glob.glob(str(ST / "data/pilot2/P1_pilot2-tail-n64-t*_*")),
              key=lambda p: int(re.search(r"-t(\d{3})_", p).group(1)))
dirs = [d for d in dirs if Path(d).is_dir()]
tags = [int(re.search(r"-t(\d{3})_", d).group(1)) for d in dirs]


def load(d):
    d = Path(d)
    z = np.load(d / f"{d.name}.npz")
    t = z["ts__t"] - z["ts__t"][0]
    W0 = z["ts__pWm"][:, 0]
    sdt = z["ts__acc_sum_dt"]
    De = z["ts__acc_loss_eta"][:, 0] / np.where(sdt > 0, sdt, np.nan)
    Dn = z["ts__acc_loss_nu"][:, 0] / np.where(sdt > 0, sdt, np.nan)
    injg = z["ts__acc_inj_g"] / np.where(sdt > 0, sdt, np.nan)
    # finite-difference loss over each interval, attributed to interval midpoint
    Dfd = -np.diff(W0) / np.diff(t)
    tm = 0.5 * (t[1:] + t[:-1])
    # energy balance E_A over tail
    injA = z["ts__acc_inj_A"].sum(); lossA = z["ts__acc_loss_A"].sum()
    EA = z["ts__E"]
    bal = abs(injA - lossA - (EA[-1] - EA[0])) / injA
    bal_noddt = abs(injA - lossA) / injA
    return dict(t=t, W0=W0, De=De, Dn=Dn, injg=injg, Dfd=Dfd, tm=tm, bal=bal, bal_noddt=bal_noddt,
                Wm=z["ts__Wm"][:, 0], W1=z["ts__pWm"][:, 1])


T = [load(d) for d in dirs]
n = len(T)
print("tails:", tags, n)

# diagnostic consistency: W0(t) vs W0(0) - int D_eta
for tag, s in zip(tags, T):
    cum = np.concatenate([[0], np.cumsum((s["De"][1:] + np.nan_to_num(s["Dn"][1:])) * np.diff(s["t"]))])
    rel = np.max(np.abs(s["W0"] - (s["W0"][0] - cum))) / s["W0"][0]
    if tag in (10, 15, 100, 103):
        print(f"t{tag:03d}: max |W0 - (W0(0)-int D)|/W0(0) = {rel:.2e}; max |D_nu0| = {np.nanmax(np.abs(s['Dn'])):.2e}; "
              f"max inj_g = {np.nanmax(np.abs(s['injg'])):.2e}; pWm vs Wm diff {np.max(np.abs(s['W0']-s['Wm']))/s['W0'][0]:.2e}; "
              f"E_A balance {s['bal']:.3f} (no dE) {s['bal_noddt']:.3f}")


def D_at(s, age, hw, which="De"):
    if which == "De":
        t, D = s["t"][1:], s["De"][1:]
        # interval rate belongs to (t_{k-1}, t_k]; use midpoint as its time
        tm = 0.5 * (s["t"][1:] + s["t"][:-1])
        return float(np.mean(D[np.abs(tm - age) <= hw]))
    # finite difference: W0(age-hw) - W0(age+hw) over 2 hw
    return float((np.interp(age - hw, s["t"], s["W0"]) - np.interp(age + hw, s["t"], s["W0"])) / (2 * hw))


def jk(fun, arrays, groups=None):
    N = len(arrays[0])
    groups = groups or [[i] for i in range(N)]
    vals = np.array([fun(*[np.delete(a, g, axis=0) for a in arrays]) for g in groups])
    k = len(groups)
    return float(np.sqrt((k - 1) / k * np.sum((vals - vals.mean()) ** 2)))


gA = lambda d: -np.log(d.mean() / EPS) / A
gAp = lambda d, w: -np.log(TPS * d.sum() / w.sum()) / A

W00 = np.array([s["W0"][0] for s in T])
res = {}
for which, hw in [("De", 0.1), ("De", 0.05), ("De", 0.25), ("fd", 0.1), ("fd", 0.25)]:
    DA = np.array([D_at(s, A, hw, which) for s in T])
    a, ea = gA(DA), jk(gA, [DA])
    ap, eap = gAp(DA, W00), np.hypot(jk(gAp, [DA, W00]), TPS_E / TPS / A)
    print(f"[{which} hw={hw}] route A <g>={a:.4f}+-{ea:.4f} r={a/GS:.3f}+-{a/GS*np.hypot(ea/a, GS_E/GS):.3f} | "
          f"route A' <g>={ap:.4f}+-{eap:.4f} r={ap/GS:.3f}+-{ap/GS*np.hypot(eap/ap, GS_E/GS):.3f}")
    res[f"{which}_{hw}"] = dict(A=a, eA=ea, Ap=ap, eAp=eap)

DA = np.array([D_at(s, A, 0.1, "De") for s in T])
print("per-tail S(3)=D(3)/eps:", np.round(DA / EPS, 3).tolist())
print("per-tail W0(0)/(eps Tps):", np.round(W00 / (EPS * TPS), 3).tolist())
print("per-tail D(3)/W0(0)*Tps:", np.round(TPS * DA / W00, 3).tolist())
print("corr(D(3), W0(0)) across tails:", np.corrcoef(DA, W00)[0, 1])

# ---- Route B, my own implementation
tau = np.linspace(0, 15.0, 301)
Fs = np.array([np.interp(tau, s["t"], s["W0"] / s["W0"][0]) for s in T])


def Fmodel(p, tau):
    g0, g1, tc = p
    th = np.linspace(0, 120, 60001)
    # analytic integral of gamma: int_0^th gamma = g1 th - (g1-g0) tc (1 - e^{-th/tc})
    S = np.exp(-(g1 * th - (g1 - g0) * tc * (1 - np.exp(-th / tc))))
    C = cumulative_trapezoid(S, th, initial=0)
    tail = C[-1] - C
    return np.interp(tau, th, tail) / tail[0]


def fitB(F):
    best = None
    for x0 in ([0.3, 0.7, 1.0], [0.6, 0.4, 2.0], [0.1, 1.0, 0.5], [1.0, 0.3, 3.0]):
        f = least_squares(lambda p: Fmodel(p, tau) - F, x0=x0, bounds=([0, 0, 0.01], [5, 5, 50]))
        if best is None or f.cost < best.cost:
            best = f
    g0, g1, tc = best.x
    mg = g1 - (g1 - g0) * tc * (1 - np.exp(-A / tc)) / A   # analytic mean over 0..A
    return mg, best.x, best.cost


Fm = Fs.mean(0)
mgB, pB, cB = fitB(Fm)
print(f"route B fit: params {np.round(pB,4)}, cost {cB:.2e}, <g>={mgB:.4f}")
jkB = np.array([fitB(np.delete(Fs, i, 0).mean(0))[0] for i in range(n)])
eB = float(np.sqrt((n - 1) / n * np.sum((jkB - jkB.mean()) ** 2)))
print(f"route B <g>={mgB:.4f}+-{eB:.4f} r={mgB/GS:.3f}+-{mgB/GS*np.hypot(eB/mgB, GS_E/GS):.3f}")

# Direct shape estimate (no model): S(3)/S(0) = F'(3)/F'(0) from tail mean of F
def dF(F, a, hw=0.1):
    return (np.interp(a - hw, tau, F) - np.interp(a + hw, tau, F)) / (2 * hw)
Ffine_t = np.linspace(0, 15, 3001)
Ffine = np.array([np.interp(Ffine_t, s["t"], s["W0"] / s["W0"][0]) for s in T]).mean(0)
d0 = (Ffine[0] - np.interp(0.2, Ffine_t, Ffine)) / 0.2
d3 = (np.interp(2.9, Ffine_t, Ffine) - np.interp(3.1, Ffine_t, Ffine)) / 0.2
print(f"model-free: -F'(0..0.2)={d0:.4f} (1/T_ps est {1/d0:.3f}), -F'(3)={d3:.4f}; <g>=-ln(ratio)/3 = {-np.log(d3/d0)/3:.4f}; "
      f"using 1/T_ps=1/{TPS}: {-np.log(d3*TPS)/3:.4f}")
# Fraction of initial content left at 3 and at 15
print("F(3) mean", np.interp(3, tau, Fm), "F(15) mean", Fm[-1])

json.dump(dict(tags=tags, res=res, B=dict(mg=mgB, e=eB, p=pB.tolist())), open(Path(__file__).parent / "recompute.json", "w"), indent=1)
