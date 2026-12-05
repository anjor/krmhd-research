"""Crossover fit of T(N) at beta_i = 0.3, M = 64 with the exponent free: what the four points say about c_inf.

Form: c_T(k_d) = 2 c_inf / [1 + sqrt(1 + (k_c/k_d)^p)], DSY (2005) eq. (3.1) written for the residence time, with
R_lambda ∝ k_d^(p/2); p = 4/3 is the K41 map, and an E_A ∝ k^-alpha spectrum gives p = 3 - alpha. c_T = T/tau_nl,
k_d the mean k_perp of the E_A dissipation spectrum (units of k_1). The error of c_T is the larger of the 4- and
5-block standard errors of 1/T over the final 50 tau_A, computed here from the raw series (tau_nl held at its window
mean). Intervals of c_inf from the chi^2 profile over k_c and p (0.8 <= p <= 2), at Delta chi^2 = 1 and 4.
Reads saved diagnostics only.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "paper/phase-velocity-slices/data"
RUNS = ["P1_forced-beta0p3-m64_20261018_144656", "P1_forced-beta0p3-n96_20261019_200712",
        "P1_forced-beta0p3-n128_20261018_184515", "P1_forced-beta0p3-n256_20261031_115113"]
C_T = np.array([13.152, 16.443, 18.420, 24.623])     # derivations/t-series-check.py, route 1
RES = json.loads((ROOT / "studies/05-drain-time/analysis/resolution_vs_n.json").read_text())
KD = np.array([r["kd_EA"] * r["n_edge"] for r in RES])
WIDTH = 50.0


def inv_T(ts: dict, a: float, b: float) -> float:
    """1/T = median over 2 <= m <= 16 of D_perp(m)/W(m) over [a, b] (1/tau_A)."""
    t = ts["t"]
    i0, i1 = int(np.searchsorted(t, a - 1e-9)), int(np.searchsorted(t, b + 1e-9)) - 1
    dt = np.diff(t[i0:i1 + 1])
    W = np.tensordot(dt, 0.5 * (ts["pWm"][i0:i1] + ts["pWm"][i0 + 1:i1 + 1]), axes=(0, 0)) / dt.sum()
    D = ts["acc_loss_eta"][i0 + 1:i1 + 1].sum(0) / dt.sum()
    m = np.arange(len(W))
    return float(np.median((D / W)[(m >= 2) & (m <= 16)]))


def rel_se(rid: str, nb: int) -> float:
    """Relative block standard error of 1/T with nb blocks of the final 50 tau_A."""
    z = np.load(DATA / rid / f"{rid}.npz")
    ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    b = float(ts["t"][-1])
    a = float(ts["t"][np.searchsorted(ts["t"], b - WIDTH - 1e-12)])
    e = np.linspace(a, b, nb + 1)
    v = np.array([inv_T(ts, e[k], e[k + 1]) for k in range(nb)])
    return float(v.std(ddof=1) / np.sqrt(nb) / v.mean())


def model(kd, c, kc, p):
    return 2 * c / (1 + np.sqrt(1 + (kc / kd) ** p))


def prof_kc(c: float, p: float, sig: np.ndarray) -> float:
    f = lambda lk: float(np.sum(((model(KD, c, np.exp(lk), p) - C_T) / sig) ** 2))
    return float(minimize_scalar(f, bounds=(np.log(1e-3), np.log(1e8)), method="bounded",
                                 options={"xatol": 1e-9}).fun)


def main() -> None:
    se = np.array([[rel_se(r, nb) for nb in (4, 5)] for r in RUNS])
    sig = C_T * se.max(axis=1)
    print("rel se of 1/T (4, 5 blocks):", np.round(se, 4).tolist())
    print("sigma of c_T (larger):", np.round(sig, 3).tolist())
    ps = np.arange(0.8, 2.0001, 0.02)
    cs = np.concatenate([np.linspace(15, 60, 451), np.geomspace(60, 5000, 300)[1:]])
    grid = np.array([[prof_kc(c, p, sig) for p in ps] for c in cs])
    prof = grid.min(axis=1)
    i = int(np.argmin(prof))
    print(f"best: c_inf = {cs[i]:.1f}, p = {ps[np.argmin(grid[i])]:.2f}, chi2 = {prof[i]:.2f} (1 dof)")
    for d in (1.0, 4.0):
        inside = cs[prof <= prof[i] + d]
        hi = "unbounded (past 5000)" if inside.max() >= cs[-1] else f"{inside.max():.1f}"
        print(f"Delta chi2 = {d:.0f}: c_inf from {inside.min():.1f} to {hi}")
    j = int(np.argmin(np.abs(ps - 4 / 3)))
    pf = grid[:, j]
    k = int(np.argmin(pf))
    for d in (1.0, 4.0):
        inside = cs[pf <= pf[k] + d]
        print(f"p = 4/3 with these errors: best {cs[k]:.1f}, chi2 {pf[k]:.2f}; Delta chi2 = {d:.0f}: "
              f"{inside.min():.1f} to {inside.max():.1f}")


if __name__ == "__main__":
    main()
