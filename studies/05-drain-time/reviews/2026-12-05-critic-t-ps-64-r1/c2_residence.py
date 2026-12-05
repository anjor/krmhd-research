"""Critic: residence time int_0^inf exp(-int_0^th gamma) dth for gamma = g0 + (g1-g0)(1-exp(-th/tc)), by quad and by
a series route: S = exp(-g1 th) exp(a(1-e^{-th/tc})), a=(g1-g0)tc; expand exp(-a e^{-th/tc}) in powers."""
import json, math
import numpy as np
from scipy.integrate import quad, solve_ivp
P = "/Users/anjor/repos/anjor/krmhd-research/paper/phase-velocity-slices/data/"
def T_quad(g0, g1, tc):
    f = lambda th: math.exp(-(g1 * th - (g1 - g0) * tc * (1 - math.exp(-th / tc))))
    return quad(f, 0, np.inf, limit=500)[0]
def T_series(g0, g1, tc):
    # S = e^{a} e^{-g1 th} sum_k (-a)^k e^{-k th/tc}/k!  -> int = e^a sum_k (-a)^k/k! / (g1 + k/tc)
    a = (g1 - g0) * tc
    return math.exp(a) * sum((-a) ** k / math.factorial(k) / (g1 + k / tc) for k in range(120))
def T_ode(g0, g1, tc):
    # dS/dth = -gamma S, dI/dth = S; integrate to large th
    g = lambda th: g0 + (g1 - g0) * (1 - math.exp(-th / tc))
    sol = solve_ivp(lambda th, y: [-g(th) * y[0], y[0]], [0, 80 / g1], [1.0, 0.0], rtol=1e-11, atol=1e-14)
    return sol.y[1, -1]
gp = json.load(open(P + "h1_age_model.json"))["gamma_params"]
print("2a params", gp)
print("2a quad", T_quad(gp["g0"], gp["g1"], gp["t_c"]), "series", T_series(gp["g0"], gp["g1"], gp["t_c"]),
      "ode", T_ode(gp["g0"], gp["g1"], gp["t_c"]))
print("2a with rounded paper values 0.03,0.67,0.76:", T_quad(0.03, 0.67, 0.76))
f = json.load(open(P + "h1_beta_scan.json"))["fit_sat_age"]
print("2b params", f)
print("2b quad", T_quad(f["g0"], f["g1"], f["xc"]), "series", T_series(f["g0"], f["g1"], f["xc"]),
      "ode", T_ode(f["g0"], f["g1"], f["xc"]))
print("2b with rounded text values 0.29,0.69,1.43:", T_quad(0.29, 0.69, 1.43))
print("uniform 1/g1:", 1 / gp["g1"], 1 / f["g1"], " 1/g0:", 1 / gp["g0"], 1 / f["g0"])
