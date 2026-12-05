"""How much T/T_ps moves under a common age-dependent sink when the sink's profile changes with resolution.

A common sink gamma(theta) (1/tau_A) removes free energy of age theta (tau_A) alike for the passive scalar and the
streaming moments (H1). The scalar's residence time is T_ps = int_0^inf S dtheta with S = exp(-int_0^theta gamma).
T is 1/median_{2<=m<=16} gamma(theta_m), with theta_m = sqrt(2m)/(s kappa_1) the age at which free energy reaches m
(a crude stand-in for D_perp(m)/W(m), which averages gamma over the ages present at m). gamma is P1's 64^3 fit,
gamma0 + (gamma1 - gamma0)(1 - exp(-theta/theta_c)). Box units: L = 1, k_1 = 2 pi; s = beta_i^(1/2).
"""
import json
from pathlib import Path

import numpy as np

P = json.loads((Path(__file__).resolve().parents[3] / "paper/phase-velocity-slices/data/h1_s0.json").read_text())
G0, G1, TC = (P["predicted"]["age_sink_params"][k] for k in ("g0", "g1", "t_c"))
S_SPEED = 0.3 ** 0.5
KAPPA1 = 1.14 * 2 * np.pi
THETA_M = np.sqrt(2 * np.arange(2, 17)) / (S_SPEED * KAPPA1)


def gamma(theta: np.ndarray, lam: float = 1.0, g1: float = G1) -> np.ndarray:
    """Sink rate at age theta, stretched in time by lam (gamma(theta/lam)/lam)."""
    x = theta / lam
    return (G0 + (g1 - G0) * (1 - np.exp(-x / TC))) / lam


def t_ps(lam: float = 1.0, g1: float = G1) -> float:
    """Residence time int S dtheta."""
    th = np.linspace(0, 200 * lam, 400001)
    g = gamma(th, lam, g1)
    cum = np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(th))])
    return float(np.trapezoid(np.exp(-cum), th))


def t_window(lam: float = 1.0, g1: float = G1) -> float:
    """1/median of gamma over the ages of 2 <= m <= 16."""
    return float(1 / np.median(gamma(THETA_M, lam, g1)))


if __name__ == "__main__":
    print(f"ages of 2<=m<=16: {THETA_M[0]:.2f}-{THETA_M[-1]:.2f} tau_A; theta_c = {TC:.3f}")
    print("stretch lam : T_ps, T, T/T_ps (relative to lam = 1)")
    r1 = t_window() / t_ps()
    for lam in (1.0, 1.25, 1.5, 1.75, 2.0):
        tp, tw = t_ps(lam), t_window(lam)
        print(f"  {lam:4.2f} : {tp:.3f}, {tw:.3f}, {tw/tp:.3f} ({tw/tp/r1:.3f})")
    print("gamma1 alone lowered by f : T_ps, T, T/T_ps (relative)")
    for f in (1.0, 0.8, 0.65, 0.5):
        tp, tw = t_ps(g1=G1 * f), t_window(g1=G1 * f)
        print(f"  {f:4.2f} : {tp:.3f}, {tw:.3f}, {tw/tp:.3f} ({tw/tp/r1:.3f})")
