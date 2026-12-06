"""Is the constant-gamma branch of route B a lower-cost fit, or an optimiser artefact?"""
import numpy as np, sys
exec(open("/Users/anjor/repos/anjor/krmhd-research/studies/05-drain-time/reviews/2026-12-06-critic-pilot20-r2/check.py").read().split("tau = np.linspace(0, tmax, 301)")[0])
tau = np.linspace(0, tmax, 301)
for lab, drop in [("18 minus t055-t070", [0, 1, 9, 10, 11, 12]), ("18 all", [0, 1])]:
    ii = np.setdiff1d(np.arange(n), drop)
    Ws = np.array([np.interp(tau, T[i]["t"], T[i]["W"]) for i in ii]); F = Ws.sum(0) / Ws[:, 0].sum(); k = F > 1e-3
    for x0 in ([0.3, 0.7, 1.0], [0.5, 0.5, 2.0], [0.6, 0.3, 0.5], [0.4, 1.0, 5.0], [0.0, 0.58, 0.5]):
        r = least_squares(lambda p: np.log(Fmod(tau[k], p)[0]) - np.log(F[k]), x0=x0, bounds=([0, 0, 0.01], [5, 5, 50]))
        p = r.x; mg = (p[1]*A-(p[1]-p[0])*p[2]*(1-np.exp(-A/p[2])))/A
        print(lab, x0, "cost", f"{r.cost:.5f}", "p", np.round(p, 3), f"<g>={mg:.4f}")
    print(lab, " model-free -ln(sumD3/sumD0+)/3 =", round(est(ii, tau, 'Bfree'), 4), " sum W0/sum D0+ =", round(W0[ii].sum()/D0[ii].sum(), 3))
