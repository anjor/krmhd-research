"""m4_age_sink: checks the two-channel model with a sink that depends on the age of the free energy: eq:Wage of
section 4.4 (tc:limits) and the unlabelled age-model equation of section 5.5 (sim:beta),
    W(m) = eps int P(kappa) int_0^inf E_m(theta; kappa) S(theta) d theta d kappa,  S = exp(-int_0^theta gamma),
with D_perp(m) the same integral with gamma S in place of S; that for gamma = 1/T it is the uniform-sink model of
appendix D; and the residence time int_0^inf S d theta of a passive scalar removed at the rate gamma(theta).

A  eq:Wage and the section 5.5 equation in sections/*.tex are the forms transcribed here.
B  SymPy, continuum, large m:
   B1 gamma = 1/T turns eq:Wage into eq:Wmodel;
   B2 eq:Wage solves the continuity equation with the sink at the age of the free energy at m,
      dPi/dm = -gamma(theta_m) W(m), Pi = s kappa sqrt(2m) W, theta_m = sqrt(2m)/(s kappa) (eq:age), Pi(0) = eps,
      for an arbitrary gamma.
C  The section 5.5 equation for one kappa, the forced hierarchy of appendix D (Lambda = sqrt5, M = 64, hypercollision
   rates nu (m/M)^6), the fitted gamma(theta) = g0 + (g1 - g0)(1 - exp(-theta/tc)), g0 = 0.03, g1 = 0.67,
   tc = 0.76 (section 5.5):
   C1 S = 1 (no sink), Lambda = inf, nu = 0: eps int_0^inf E_m d theta = eq:linforced, with E_m the Poisson weight
      of lam = (s kappa theta)^2/2 (SymPy, general m);
   C2 gamma = 1/T: the age integral, by quadrature over theta of E_m(theta) e^{-theta/T} from the eigen-expansion of
      the hierarchy, equals the Lyapunov steady state of appD:linear with the damping 1/(2T) (Bartels-Stewart) and the
      long-time limit of a direct time integration of the covariance equation dC/dt = -L C - C L^H + q e_0 e_0^T;
   C3 age-dependent gamma: the age integral by quadrature equals a direct integration through age of the hierarchy
      with the sink, dC/d theta = -L_0 C - C L_0^H - gamma(theta) C, C(0) = q e_0 e_0^T, for W(m) and D_perp(m);
   C4 budget: sum_m D_perp(m) + sum_m D_nu(m) = eps (the sink and the hypercollisions remove all injected free
      energy); D_perp(m)/W(m) lies between g0 and g1 at every m;
   C5 Lambda = inf, nu = 0, large m: eps int_0^inf E_m S d theta -> eq:Wage, S(theta_m) eps/(s kappa sqrt(2m)), as
      ell_c = s kappa tc grows (theta_m from tc/2 to 4 tc).
D  Residence time of a scalar (s = 0, E_0 = 1 at every age): W(0)/D_perp(0) = int S d theta, because
   int gamma S d theta = 1; it equals the mean age at removal int theta gamma S d theta. With the printed
   g0 = 0.03, g1 = 0.67, tc = 0.76 it is 2.081 tau_A, and over the rounding intervals of the three parameters
   2.061-2.102, which contains the 2.09 tau_A that the text gives from the unrounded fit.
Planted error (run once with --plant): eq:Wage with the age sqrt(m)/(s kappa) in place of sqrt(2m)/(s kappa);
B1, B2 and C5 must FAIL.

Run from the repository root:
    uv run python paper/phase-velocity-slices/derivations/model/m4_age_sink.py [--plant]
Exit status 1 if any check fails.
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import sympy as sp
from scipy import integrate

from mcore import (PLANT, SQRT5, Checker, S_age, check_transcription, gamma_age, hypercoll, lyapunov, L_matrix,
                   poisson_E, rel, section, unit_injection, weights)

warnings.filterwarnings("ignore", message=".*eigenvalue pair.*")
C = Checker("m4_age_sink")
G0, G1, TC = 0.03, 0.67, 0.76                         # the fit of section 5.5 (tau_A units)

# ----------------------------------------------------------------------------------------------------------------
section("A  the equations as printed")
check_transcription(C, "eq:Wage", r"W(m)=\frac{\eps}{s\kappa\sqrt{2m}}\exp\!\Big(-\int_0^{\sqrt{2m}/(s\kappa)}"
                                  r"\gamma(\vartheta)\,\dd\vartheta\Big),")
check_transcription(C, None, r"W(m)=\eps\int P(\kappa)\int_0^\infty E_m(\vartheta;\kappa)\,S(\vartheta)\,"
                             r"\dd\vartheta\,\dd\kappa ,", contains=r"E_m(\vartheta;\kappa)")

# ----------------------------------------------------------------------------------------------------------------
section("B  SymPy: eq:Wage")
m, s, k, T, eps, th = sp.symbols("m s kappa T epsilon theta", positive=True)
gam = sp.Function("gamma")
age_m = (sp.sqrt(m) if PLANT else sp.sqrt(2 * m)) / (s * k)
W_age = eps / (s * k * sp.sqrt(2 * m)) * sp.exp(-sp.Integral(gam(th), (th, 0, age_m)))
W_model = eps / (s * k * sp.sqrt(2 * m)) * sp.exp(-sp.sqrt(2 * m) / (s * k * T))
W_unif = W_age.subs(gam(th), 1 / T).doit()
C.check("B1 gamma = 1/T: eq:Wage = eq:Wmodel", sp.simplify(W_unif - W_model) == 0)
Pi = s * k * sp.sqrt(2 * m) * W_age
theta_m = sp.sqrt(2 * m) / (s * k)
res = sp.simplify(sp.diff(Pi, m) + gam(theta_m) * W_age)
C.check("B2 dPi/dm = -gamma(theta_m) W with Pi = s kappa sqrt(2m) W, theta_m = sqrt(2m)/(s kappa)", res == 0,
        f"residual {res}")
C.check("B2 Pi(0) = eps", sp.simplify(Pi.subs(m, 0).doit() - eps) == 0)

# ----------------------------------------------------------------------------------------------------------------
section("C  the section 5.5 equation and the forced hierarchy with a sink")
x = sp.symbols("x", positive=True)                     # x = s kappa theta
mm_ = sp.symbols("m", integer=True, nonnegative=True)
poisson = sp.exp(-x ** 2 / 2) * (x ** 2 / 2) ** mm_ / sp.factorial(mm_)
I = sp.simplify(sp.integrate(poisson, (x, 0, sp.oo)))
lin = sp.gamma(mm_ + sp.Rational(1, 2)) / (sp.sqrt(2) * sp.factorial(mm_))
C.check("C1 S = 1: int_0^inf Poisson_m((s kappa theta)^2/2) s kappa d theta = Gamma(m+1/2)/(sqrt2 m!) "
        "(eq:linforced)", sp.simplify(sp.gammasimp(I - lin)) == 0, f"integral = {I}")

skap, M, Lam = 2.0, 64, SQRT5
nu = hypercoll(M, 5.0, 6)
p = weights(M, Lam)


def age_integral(S, thmax: float = 80.0) -> tuple[np.ndarray, np.ndarray]:
    """W(m) and D_perp(m) (eps = 1) of the section 5.5 equation for one kappa, by adaptive quadrature over theta of
    E_m(theta) S(theta) and E_m gamma S, with E_m from the eigen-expansion of the hierarchy."""
    W = integrate.quad_vec(lambda t: unit_injection(skap, M, Lam, nu, np.array([t]))[0] * S(t), 0, thmax,
                           epsabs=1e-14, epsrel=1e-11, points=[0.5, 1, 2, 4, 8])[0]
    return W


Tu = 2.5
W_q = age_integral(lambda t: math.exp(-t / Tu))
W_l, _, _ = lyapunov(skap, M, Lam, Tu, nu)
C.check("C2 gamma = 1/T: age integral by quadrature = Lyapunov steady state of appD:linear", rel(W_q, W_l) < 1e-8,
        f"max rel diff {rel(W_q, W_l):.1e}")
L = L_matrix(skap, M, Lam, Tu, nu)
Q = np.zeros((M + 1, M + 1), complex)
Q[0, 0] = 1 / p[0]


def cov_rhs(t: float, y: np.ndarray) -> np.ndarray:
    """dC/dt = -L C - C L^H + Q, flattened (real and imaginary parts)."""
    Cm = (y[: (M + 1) ** 2] + 1j * y[(M + 1) ** 2:]).reshape(M + 1, M + 1)
    d = -L @ Cm - Cm @ L.conj().T + Q
    return np.concatenate([d.real.ravel(), d.imag.ravel()])


sol = integrate.solve_ivp(cov_rhs, (0, 60 * Tu), np.zeros(2 * (M + 1) ** 2), method="DOP853", rtol=1e-10,
                          atol=1e-14)
Cend = (sol.y[: (M + 1) ** 2, -1] + 1j * sol.y[(M + 1) ** 2:, -1]).reshape(M + 1, M + 1)
W_t = p * np.real(np.diag(Cend))
C.check("C2 gamma = 1/T: direct time integration of dC/dt = -L C - C L^H + q e_0 e_0^T to t = 60 T -> same W(m)",
        rel(W_t, W_l) < 1e-7, f"max rel diff {rel(W_t, W_l):.1e} ({sol.t.size} steps)")

S = lambda t: float(S_age(np.array(t), G0, G1, TC))                          # noqa: E731
GS = lambda t: float(gamma_age(np.array(t), G0, G1, TC) * S_age(np.array(t), G0, G1, TC))  # noqa: E731
W_a = age_integral(S)
D_a = age_integral(GS)
L0 = L_matrix(skap, M, Lam, None, nu)
n2 = (M + 1) ** 2


def cohort_rhs(t: float, y: np.ndarray) -> np.ndarray:
    """Through age: dC/d theta = -L_0 C - C L_0^H - gamma(theta) C, with running integrals of p_m C_mm and of
    gamma p_m C_mm appended."""
    Cm = (y[:n2] + 1j * y[n2:2 * n2]).reshape(M + 1, M + 1)
    g = float(gamma_age(np.array(t), G0, G1, TC))
    d = -L0 @ Cm - Cm @ L0.conj().T - g * Cm
    diag = p * np.real(np.diag(Cm))
    return np.concatenate([d.real.ravel(), d.imag.ravel(), diag, g * diag])


y0 = np.zeros(2 * n2 + 2 * (M + 1))
y0[0] = 1 / p[0]
sol = integrate.solve_ivp(cohort_rhs, (0, 80.0), y0, method="DOP853", rtol=1e-10, atol=1e-15)
W_c = sol.y[2 * n2:2 * n2 + M + 1, -1]
D_c = sol.y[2 * n2 + M + 1:, -1]
C.check("C3 age-dependent gamma: age integral by quadrature = direct integration through age of the hierarchy "
        "with the sink (W)", rel(W_a, W_c) < 1e-6, f"max rel diff {rel(W_a, W_c):.1e}")
C.check("C3 same for D_perp(m)", rel(D_a, D_c) < 1e-6, f"max rel diff {rel(D_a, D_c):.1e}")
Dnu = 2 * nu * W_a
tot = float(D_a.sum() + Dnu.sum())
C.check("C4 sum_m D_perp + sum_m D_nu = eps (all injected free energy is removed)", abs(tot - 1) < 1e-8,
        f"{D_a.sum():.6f} + {Dnu.sum():.6f} = {tot:.10f}")
ratio = D_a / W_a
C.check("C4 g0 < D_perp(m)/W(m) < g1 at every m", bool(np.all(ratio > G0) and np.all(ratio < G1)),
        f"{ratio.min():.3f} .. {ratio.max():.3f}; m = 0, 1, 2: {np.round(ratio[:3], 3)}")

W_age_num = sp.lambdify((m, s, k, eps), W_age.subs(sp.Integral(gam(th), (th, 0, age_m)),
                        G1 * age_m - (G1 - G0) * TC * (1 - sp.exp(-age_m / TC))), "numpy")
devs = []
for ellc in (5.0, 10.0, 20.0, 40.0):
    sk = ellc / TC
    ths = np.linspace(TC / 2, 4 * TC, 12)
    mms = np.unique(np.round((sk * ths) ** 2 / 2).astype(int))
    vals = []
    for q in mms:
        xc = math.sqrt(2 * q)
        f = lambda xx: float(poisson_E(int(q), np.array([xx]))[0, 0] * S(xx / sk)) / sk   # noqa: E731
        vals.append(integrate.quad(f, 0, xc + 40, points=[xc], limit=400, epsabs=0, epsrel=1e-11)[0])
    devs.append(float(np.max(np.abs(np.array(vals) / W_age_num(mms.astype(float), sk, 1.0, 1.0) - 1))))
C.check("C5 Lambda = inf, large m: the section 5.5 integral -> eq:Wage as ell_c = s kappa tc grows",
        devs[-1] < 2e-3 and all(b < a for a, b in zip(devs, devs[1:])),
        "max |ratio - 1| = " + ", ".join(f"{d:.1e}" for d in devs) + " at ell_c = 5, 10, 20, 40")

# ----------------------------------------------------------------------------------------------------------------
section("D  residence time of a passive scalar (s = 0)")
intS = integrate.quad(S, 0, np.inf, epsabs=0, epsrel=1e-12)[0]
intGS = integrate.quad(GS, 0, np.inf, epsabs=0, epsrel=1e-12)[0]
mean_age = integrate.quad(lambda t: t * GS(t), 0, np.inf, epsabs=0, epsrel=1e-12)[0]
C.check("D  s = 0: int gamma S = 1, so W(0)/D_perp(0) = int S d theta", abs(intGS - 1) < 1e-10,
        f"int gamma S = {intGS:.12f}, W(0)/D_perp(0) = {intS / intGS:.4f}")
C.check("D  int S d theta = mean age at removal int theta gamma S d theta", abs(intS - mean_age) < 1e-9,
        f"{intS:.6f} and {mean_age:.6f}")
corners = []
for d in itertools.product((-0.005, 0.005), repeat=3):
    g0, g1, tc = G0 + d[0], G1 + d[1], TC + d[2]
    corners.append(integrate.quad(lambda t: float(S_age(np.array(t), g0, g1, tc)), 0, np.inf)[0])
C.check("D  printed g0, g1, tc give int S = 2.081 tau_A; over their rounding intervals 2.061-2.102, which contains "
        "the 2.09 tau_A of the text", min(corners) <= 2.09 <= max(corners),
        f"int S = {intS:.4f}; range {min(corners):.4f} .. {max(corners):.4f}")

C.finish()
