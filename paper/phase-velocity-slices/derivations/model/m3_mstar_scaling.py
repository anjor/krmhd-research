"""m3_mstar_scaling: checks the estimate of the break, eq:mstar-scaling of section 4.2 (tc:scales), and the same
estimate in the introduction: with kappa ~ k_z,out and T = c_T tau_nl, s kappa T = c_T beta_i^(1/2)/chi and
m_* = (s kappa T)^2/2 ~ (c_T^2/2) beta_i/chi^2; with c_T ~ 1 this is the phase-mixing threshold
kappa v_th ~ sqrt(m) k_perp u_perp and, at chi ~ 1, m ~ beta_i; and c_T = 11-16 at chi ~ 1 puts the break at
60 to 130 times beta_i.

A  eq:mstar-scaling in sections/*.tex is the form transcribed here.
B  SymPy, dimensional variables v_A, v_th, k_perp, k_z, u (outer scale), kappa, c_T:
   B1 s kappa T in the paper's units (time in units of 1/v_A per unit length, i.e. the dimensionless kappa v_th T)
      with s = v_th/v_A, T = c_T tau_nl, tau_nl = 1/(k_perp u), chi = k_perp u/(k_z v_A), kappa = k_z:
      kappa v_th T = c_T beta_i^(1/2)/chi with beta_i = (v_th/v_A)^2;
   B2 m_* = (s kappa T)^2/2 = (c_T^2/2) beta_i/chi^2 (eq:mstar-scaling with kappa = k_z,out);
   B3 c_T = 1: sqrt(2 m_*) = kappa v_th/(k_perp u), the threshold kappa v_th ~ sqrt(m) k_perp u_perp; with
      chi = 1 also m_* = beta_i/2 ~ beta_i;
   B4 c_T = 11 and 16 at chi = 1 give m_*/beta_i = 60.5 and 128, printed as 60 to 130.
Planted error (run once with --plant): s = beta_i in place of beta_i^(1/2); B1, B2 and B4 must FAIL.

Run from the repository root:
    uv run python paper/phase-velocity-slices/derivations/model/m3_mstar_scaling.py [--plant]
Exit status 1 if any check fails.
"""
from __future__ import annotations

import sympy as sp

from mcore import PLANT, Checker, check_transcription, section

C = Checker("m3_mstar_scaling")

section("A  the equation as printed")
check_transcription(C, "eq:mstar-scaling", r"m_*\approx\frac{c_T^2}{2}\,\frac{\beta_i}{\chi^2} .")

section("B  SymPy: the estimate")
vA, vth, kp, kz, u, cT, kap, beta = sp.symbols("v_A v_th k_perp k_z u c_T kappa beta_i", positive=True)
s = beta if PLANT else vth / vA                       # planted: s = beta_i instead of beta_i^(1/2)
tau_nl = 1 / (kp * u)
T = cT * tau_nl
chi = kp * u / (kz * vA)
skT = (s * kap * vA * T).subs(kap, kz)                # kappa v_th T with kappa = k_z,out
target = cT * sp.sqrt(beta) / chi
on_beta = {vth: sp.sqrt(beta) * vA}                   # beta_i = (v_th/v_A)^2
C.check("B1 s kappa T = c_T beta_i^(1/2)/chi (kappa = k_z,out, T = c_T tau_nl)",
        sp.simplify(skT.subs(on_beta) - target) == 0, f"s kappa T = {sp.simplify(skT.subs(on_beta))}")
mstar = skT ** 2 / 2
C.check("B2 m_* = (s kappa T)^2/2 = (c_T^2/2) beta_i/chi^2",
        sp.simplify(mstar.subs(on_beta) - cT ** 2 / 2 * beta / chi ** 2) == 0)
thr = sp.sqrt(2 * (s * kap * vA * tau_nl) ** 2 / 2)   # sqrt(2 m_*) at c_T = 1, general kappa
C.check("B3 c_T = 1: sqrt(2 m_*) = kappa v_th/(k_perp u) (threshold kappa v_th ~ sqrt(m) k_perp u_perp)",
        sp.simplify(thr - kap * vth / (kp * u)) == 0, f"sqrt(2 m_*) = {sp.simplify(thr)}")
C.check("B3 c_T = 1, chi = 1: m_* = beta_i/2 ~ beta_i",
        sp.simplify((cT ** 2 / 2 * beta / chi ** 2).subs({cT: 1}).subs(kp, kz * vA / u) - beta / 2) == 0)
per_beta = [sp.simplify((mstar.subs(on_beta) / beta).subs({cT: c}).subs(kp, kz * vA / u)) for c in (11, 16)]
numeric = all(v.is_number for v in per_beta)
vals = [float(v) if v.is_number else float("nan") for v in per_beta]
C.check("B4 c_T = 11-16 at chi = 1: m_*/beta_i = 60.5-128, printed as 60 to 130",
        numeric and abs(vals[0] - 60.5) < 1e-12 and abs(vals[1] - 128) < 1e-12
        and abs(vals[0] / 60 - 1) < 0.02 and abs(vals[1] / 130 - 1) < 0.02, f"{per_beta[0]} and {per_beta[1]}")

C.finish()
