"""Crossover fit of the drain time T(N) at beta_i = 0.3, M = 64: the limit c_inf = T_inf/tau_nl and its interval.

Form: the Sc = 1 scalar-dissipation crossover of Donzis, Sreenivasan & Yeung (2005, eq. 3.1), written for the
residence time and mapped onto the dissipation wavenumber by R_lambda ∝ k_d^(2/3) (an assumption, unchecked for r = 2
hyper-diffusion):  c_T(k_d) = 2 c_inf / [1 + sqrt(1 + (k_c/k_d)^(4/3))].  c_T = T/tau_nl (dimensionless), k_d the mean
k_perp of the E_A dissipation spectrum in units of k_1. Weighted least squares with the four-block errors of c_T;
the interval of c_inf from the profile of chi^2 (k_c refitted at each c_inf), Delta chi^2 = 1 and 4.
Reads saved diagnostics only.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
RES = json.loads((ROOT / "studies/05-drain-time/analysis/resolution_vs_n.json").read_text())
P1 = json.loads((ROOT / "paper/phase-velocity-slices/data/h1_resolution_n.json").read_text())["0.3"]["T_of_N"]
C_T = np.array([13.152, 16.443, 18.420, 24.623])      # derivations/t-series-check.py, route 1 (c_T at 64-256^3)
SIG = np.array(P1["sigma"], dtype=float)
KD = np.array([r["kd_EA"] * r["n_edge"] for r in RES])


def model(kd: np.ndarray, c_inf: float, kc: float) -> np.ndarray:
    """c_T at dissipation wavenumber kd for limit c_inf and crossover wavenumber kc."""
    return 2 * c_inf / (1 + np.sqrt(1 + (kc / kd) ** (4 / 3)))


def chi2(c_inf: float, kc: float) -> float:
    return float(np.sum(((model(KD, c_inf, kc) - C_T) / SIG) ** 2))


def profile(c_inf: float) -> tuple[float, float]:
    """Minimum chi^2 over kc at fixed c_inf, and the kc that gives it."""
    r = minimize_scalar(lambda lk: chi2(c_inf, np.exp(lk)), bounds=(np.log(1e-2), np.log(1e6)), method="bounded",
                        options={"xatol": 1e-10})
    return float(r.fun), float(np.exp(r.x))


def main() -> None:
    print("k_d/k_1:", np.round(KD, 1), " c_T:", C_T, " sigma:", np.round(SIG, 3))
    grid = np.concatenate([np.linspace(20, 100, 1601), np.linspace(100, 2000, 1901)])
    prof = np.array([profile(c)[0] for c in grid])
    i = int(np.argmin(prof))
    best = minimize_scalar(lambda c: profile(c)[0], bounds=(grid[max(i - 5, 0)], grid[min(i + 5, len(grid) - 1)]),
                           method="bounded")
    c0 = float(best.x)
    x0, kc0 = profile(c0)
    print(f"best: c_inf = {c0:.2f}, k_c = {kc0:.1f} k_1, chi2 = {x0:.2f} (2 dof)")
    print("fit at each N:", np.round(model(KD, c0, kc0), 2))
    for d in (1.0, 4.0):
        inside = grid[prof <= x0 + d]
        hi = "open above (beyond 2000)" if inside.max() >= grid[-1] else f"{inside.max():.1f}"
        print(f"Delta chi2 = {d:.0f}: c_inf from {inside.min():.1f} to {hi}")
    print(f"prediction at 512^3 (k_d = {KD[-1] * 2 ** 1.2:.0f} k_1 if k_d grows 2.3x per doubling): "
          f"{model(KD[-1] * 2 ** 1.2, c0, kc0):.2f}")


if __name__ == "__main__":
    main()
