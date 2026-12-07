"""m1_uniform_sink: checks the two-channel model with a uniform sink, as printed in section 4.1-4.2 of the paper
(sec:twochannel) and in the introduction: the continuity equation in m (eq:Wbalance), its solution (eq:Wmodel, and
eq:intro-W, which is the same formula), the age reading of the exponential (eq:age), the break m_* (eq:mstar), the
local slope, and that the forced linear hierarchy of appendix D (appD:linear) with the damping 1/(2T) reproduces
eq:Wmodel at large m.

A  The equations as printed: eq:Wbalance, eq:Wmodel, eq:intro-W, eq:age and eq:mstar in sections/*.tex are the
   forms transcribed here (FAILs if the paper's equation changes, until this script is updated).
B  SymPy, continuum, large m, no collisions:
   B1 W(m) of eq:Wmodel with Pi = s kappa sqrt(2m) W (eq:pmflux at m >> 1) solves dPi/dm = -W/T, and
      W/T = Pi/(s kappa T sqrt(2m)) (both equalities of eq:Wbalance);
   B2 Pi(0) = eps and ln[Pi(m)/Pi(0)] = -sqrt(2m)/(s kappa T) (the text after eq:Wbalance);
   B3 dsolve of dPi/dm = -Pi/(s kappa T sqrt(2m)) with Pi(0) = eps gives eq:Wmodel through W = Pi/(s kappa sqrt(2m));
   B4 limits: T -> inf gives eps/(s kappa sqrt(2m)), the large-m form of eq:linforced (whose ratio to the exact
      Gamma form tends to 1); at m >> m_*, d ln W / d sqrt(m) -> -sqrt2/(s kappa T) (exponential in sqrt m);
   B5 the free energy moves at dm/dt = s kappa sqrt(2m), reaches m at the age theta_m = sqrt(2m)/(s kappa)
      (eq:age), and exp(-theta_m/T) is the exponential of eq:Wmodel; sqrt(2m) W falls by e over ell_* = s kappa T;
   B6 m_* = ell_*^2/2 = (s kappa T)^2/2 is the moment reached at the age T; the local slope
      d ln W/d ln m = -(1 + sqrt(m/m_*))/2, which is -1 at m_* and -3/2 at 4 m_*; |slope + 1| <= 0.15 holds over
      0.49 <= m/m_* <= 1.69, a factor of 3.4 in m.
C  The forced linear hierarchy with a uniform sink (appD:linear), stationary covariance by Bartels-Stewart:
   C1 the ladder matrix used here is GANDALF's (krmhd.hermite.compute_streaming_matrix, M = 10, Lambda = sqrt5, inf);
   C2 Lambda = inf, no collisions: W(m) equals the closed form
      W(m) = eps/(s kappa) (2m)!/(2^m m!) e^{1/(4 ell^2)} D_{-2m-1}(1/ell)   (ell = s kappa T; mpmath, D = parabolic
      cylinder function), i.e. eps int_0^inf Poisson_m((s kappa theta)^2/2) e^{-theta/T} d theta;
   C3 the steady budget with the flux of appendix D, Pi_{m+1/2} - Pi_{m-1/2} = -W(m)/T (Pi_{-1/2} = p_0 q = eps):
      the discrete form of eq:Wbalance, and the sign of the flux formula;
   C4 Lambda = inf: W(m)/eq:Wmodel -> 1 on m_*/4 <= m <= 4 m_* as ell_* grows (ell_* = 4 ... 64, closed form);
   C5 Lambda = +-sqrt5 (as in the runs): W(m)/eq:Wmodel is flat on m_* <= m <= 4 m_*, and its offset from 1 falls
      as 1/ell_* (ell_* = 6 and 12); printed for reference;
   C6 the continuity equation with the exact c_m of eq:cm, Pi_{m+1/2} = s kappa c_m W(m) and
      Pi_{m+1/2} - Pi_{m-1/2} = -W(m)/T: for T -> inf it gives eq:linforced exactly; for finite T it tends to
      eq:Wmodel at large ell_*.
Planted error (run once with --plant): eq:Wmodel with sqrt(m) in place of sqrt(2m) in the exponent; B, C4 and C6 must
FAIL.

Run from the repository root:
    uv run python paper/phase-velocity-slices/derivations/model/m1_uniform_sink.py [--plant]
Exit status 1 if any check fails.
"""
from __future__ import annotations

import math
import warnings

import mpmath as mp
import numpy as np
import sympy as sp

from mcore import PLANT, SQRT5, Checker, check_transcription, hypercoll, ladder, lyapunov, rel, section

warnings.filterwarnings("ignore", message=".*eigenvalue pair.*")
C = Checker("m1_uniform_sink")

# ----------------------------------------------------------------------------------------------------------------
section("A  the equations as printed")
check_transcription(C, "eq:Wbalance",
                    r"\frac{\dd\Pi}{\dd m}=-\frac{W(m)}{T}=-\frac{\Pi(m)}{s\kappa T\sqrt{2m}} .")
check_transcription(C, "eq:Wmodel",
                    r"W(m)=\frac{\eps}{s\kappa\sqrt{2m}}\exp\!\Big(-\frac{\sqrt{2m}}{s\kappa T}\Big).")
check_transcription(C, "eq:intro-W",
                    r"W(m)=\frac{\eps}{s\kappa\sqrt{2m}}\exp\!\Big(-\frac{\sqrt{2m}}{s\kappa T}\Big),")
check_transcription(C, "eq:age", r"\vartheta_m=\frac{\sqrt{2m}}{s\kappa} .")
check_transcription(C, "eq:mstar", r"m_*=\frac{\ell_*^2}{2}=\frac{(s\kappa T)^2}{2},")

# ----------------------------------------------------------------------------------------------------------------
section("B  SymPy: the continuity equation, its solution, limits, age and slope")
m, s, k, T, eps, t = sp.symbols("m s kappa T epsilon t", positive=True)
ell = s * k * T
W_paper = eps / (s * k * sp.sqrt(2 * m)) * sp.exp(-sp.sqrt(2 * m) / (s * k * T))          # eq:Wmodel = eq:intro-W
W = eps / (s * k * sp.sqrt(2 * m)) * sp.exp(-sp.sqrt(m) / (s * k * T)) if PLANT else W_paper
Pi = s * k * sp.sqrt(2 * m) * W


def zero(e: sp.Expr) -> bool:
    """True if the expression simplifies to 0."""
    return sp.simplify(e) == 0


C.check("B1 dPi/dm + W/T = 0 with Pi = s kappa sqrt(2m) W", zero(sp.diff(Pi, m) + W / T),
        f"residual {sp.simplify(sp.diff(Pi, m) + W / T)}")
C.check("B1 W/T = Pi/(s kappa T sqrt(2m))", zero(W / T - Pi / (s * k * T * sp.sqrt(2 * m))))
C.check("B2 Pi(0) = eps", zero(sp.limit(Pi, m, 0, "+") - eps))
C.check("B2 ln[Pi/Pi(0)] = -sqrt(2m)/(s kappa T)", zero(sp.expand_log(sp.log(Pi / eps), force=True)
                                                       + sp.sqrt(2 * m) / (s * k * T)))
Pf = sp.Function("Pi")
sol = sp.dsolve(sp.Eq(Pf(m).diff(m), -Pf(m) / (s * k * T * sp.sqrt(2 * m))), Pf(m), ics={Pf(0): eps})
C.check("B3 dsolve of eq:Wbalance with Pi(0) = eps gives eq:Wmodel", zero(sol.rhs / (s * k * sp.sqrt(2 * m)) - W),
        f"Pi(m) = {sol.rhs}")
C.check("B4 T -> inf: W -> eps/(s kappa sqrt(2m)) (m^{-1/2} of linear phase mixing)",
        zero(sp.limit(W, T, sp.oo) - eps / (s * k * sp.sqrt(2 * m))))
lin = eps / (s * k) * sp.gamma(m + sp.Rational(1, 2)) / (sp.sqrt(2) * sp.factorial(m))       # eq:linforced
C.check("B4 eq:linforced / [eps/(s kappa sqrt(2m))] -> 1 as m -> inf",
        zero(sp.limit(lin / (eps / (s * k * sp.sqrt(2 * m))), m, sp.oo) - 1))
r = sp.symbols("r", positive=True)                                                           # r = sqrt(m)
dlnW = sp.diff(sp.log(W.subs(m, r ** 2)), r)
C.check("B4 m >> m_*: d ln W/d sqrt(m) -> -sqrt2/(s kappa T)", zero(sp.limit(dlnW, r, sp.oo) + sp.sqrt(2) / ell),
        f"limit {sp.limit(dlnW, r, sp.oo)}")
mf = sp.Function("m")
age = sp.dsolve(sp.Eq(mf(t).diff(t), s * k * sp.sqrt(2 * mf(t))), mf(t))
sols = age if isinstance(age, list) else [age]
ok_age = any(zero(sp.simplify(e.rhs.subs(sp.Symbol("C1"), 0)) - (s * k * t) ** 2 / 2) for e in sols)
C.check("B5 dm/dt = s kappa sqrt(2m), m(0) = 0 gives m = (s kappa t)^2/2", ok_age, f"{[e.rhs for e in sols]}")
theta_m = sp.sqrt(2 * m) / (s * k)                                                           # eq:age
C.check("B5 theta_m = sqrt(2m)/(s kappa) inverts m = (s kappa theta)^2/2", zero(theta_m.subs(m, (s * k * t) ** 2 / 2) - t))
C.check("B5 exp(-theta_m/T) is the exponential of eq:Wmodel",
        zero(W * s * k * sp.sqrt(2 * m) / eps - sp.exp(-theta_m / T)))
x = sp.symbols("x", positive=True)                                                           # x = sqrt(2m)
sW = (sp.sqrt(2 * m) * W).subs(m, x ** 2 / 2)
C.check("B5 sqrt(2m) W falls by e over ell_* = s kappa T in sqrt(2m)", zero(sW.subs(x, x + ell) / sW - sp.exp(-1)))
mstar = ell ** 2 / 2                                                                         # eq:mstar
C.check("B6 m_* = (s kappa T)^2/2 is reached at the age T", zero(theta_m.subs(m, mstar) - T))
slope = sp.simplify(m * sp.diff(sp.log(W), m))
C.check("B6 d ln W/d ln m = -(1 + sqrt(m/m_*))/2", zero(slope + (1 + sp.sqrt(m / mstar)) / 2), f"slope = {slope}")
C.check("B6 slope = -1 at m = m_*", zero(slope.subs(m, mstar) + 1))
C.check("B6 slope = -3/2 at m = 4 m_*", zero(slope.subs(m, 4 * mstar) + sp.Rational(3, 2)))
u = sp.symbols("u", positive=True)                                                           # u = m/m_*
sl_u = sp.simplify(slope.subs(m, u * mstar))
lo = sp.nsolve(sl_u + 1 - sp.Rational(15, 100), u, 0.5)
hi = sp.nsolve(sl_u + 1 + sp.Rational(15, 100), u, 1.7)
C.check("B6 |slope + 1| <= 0.15 for 0.49 <= m/m_* <= 1.69, a factor 3.4 in m (single kappa)",
        abs(float(lo) - 0.49) < 1e-12 and abs(float(hi) - 1.69) < 1e-12 and round(float(hi / lo), 1) == 3.4,
        f"{float(lo):.4f} .. {float(hi):.4f}, factor {float(hi / lo):.4f}")

W_num = sp.lambdify((m, s, k, T, eps), W, "numpy")


def model(mm: np.ndarray, ell_: float) -> np.ndarray:
    """The checked form of eq:Wmodel with s kappa = 1, eps = 1 and T = ell."""
    return W_num(np.asarray(mm, float), 1.0, 1.0, float(ell_), 1.0)


# ----------------------------------------------------------------------------------------------------------------
section("C  the forced linear hierarchy with the uniform sink (appD:linear)")
try:
    from krmhd.hermite import compute_streaming_matrix
    okA = all(np.allclose(np.asarray(compute_streaming_matrix(10, lam if lam else float("inf"))), ladder(10, lam),
                          atol=1e-14) for lam in (SQRT5,))
    okA &= np.allclose(ladder(10, None), ladder(10, None).T)
    C.check("C1 ladder matrix = GANDALF's compute_streaming_matrix (M = 10, Lambda = sqrt5); symmetric at Lambda = inf",
            okA)
except ImportError:
    C.check("C1 krmhd importable", False, "krmhd not installed")

mp.mp.dps = 30


def closed(mm: int, ell_: float) -> float:
    """W(m) of the forced hierarchy at Lambda = inf with sink 1/T, s kappa = 1, eps = 1, untruncated ladder."""
    return float(mp.gamma(2 * mm + 1) / (2 ** mm * mp.factorial(mm)) * mp.e ** (1 / (4 * mp.mpf(ell_) ** 2))
                 * mp.pcfd(-2 * mm - 1, 1 / mp.mpf(ell_)))


Wl, Pil, _ = lyapunov(1.0, 900, None, 4.0)
cl = np.array([closed(mm, 4.0) for mm in range(61)])
C.check("C2 Lambda = inf, ell = 4, M = 900: Lyapunov W(m) = closed form, m <= 60", rel(Wl[:61], cl) < 2e-6,
        f"max rel diff {rel(Wl[:61], cl):.2e} (truncation at M)")
Pim = np.concatenate([[1.0], Pil])
res = np.max(np.abs(Pim[1:61] - Pim[:60] + Wl[:60] / 4.0))
C.check("C3 Pi_{m+1/2} - Pi_{m-1/2} = -W(m)/T with Pi of appendix D and Pi_{-1/2} = eps", res < 1e-12,
        f"max residual {res:.1e}")
for lam in (SQRT5, -SQRT5):
    nu6 = hypercoll(600, 200.0, 24)
    Wf, Pif, Cf = lyapunov(1.0, 600, lam, 6.0, nu6)
    Pim = np.concatenate([[1.0], Pif])
    res = np.max(np.abs(Pim[1:200] - Pim[:199] + Wf[:199] / 6.0 + 2 * nu6[:199] * Wf[:199]))
    C.check(f"C3 same at Lambda = {lam:+.4f} (injection rate p_0 q = eps; with D_nu = 2 nu_m W)", res < 1e-12, f"max residual {res:.1e}")

devs = []
for ell_ in (4, 8, 16, 32, 64):
    ms_ = ell_ ** 2 / 2
    mm = np.arange(max(1, math.ceil(ms_ / 4)), int(4 * ms_) + 1)
    rr = np.array([closed(int(q), ell_) for q in mm]) / model(mm, ell_)
    devs.append(float(np.max(np.abs(rr - 1))))
    print(f"    ell_* = {ell_:2d}: hierarchy / eq:Wmodel on [m_*/4, 4 m_*] = {rr.min():.5f} .. {rr.max():.5f}")
C.check("C4 Lambda = inf: hierarchy / eq:Wmodel -> 1 on [m_*/4, 4 m_*], error falling as 1/ell_*^2",
        all(b < a for a, b in zip(devs, devs[1:])) and devs[-1] < 5e-4 and devs[2] < 6e-3,
        "max |ratio - 1| = " + ", ".join(f"{d:.1e}" for d in devs))
for lam in (SQRT5, -SQRT5):
    offs, flat = [], []
    for ell_, M in ((6, 500), (12, 1000)):
        Wf, _, _ = lyapunov(1.0, M, lam, float(ell_), hypercoll(M, 200.0, 24))
        ms_ = ell_ ** 2 / 2
        mm = np.arange(int(ms_), int(4 * ms_) + 1)
        rr = Wf[mm] / model(mm, ell_)
        offs.append(1 - float(rr.mean()))
        flat.append(float(rr.max() / rr.min() - 1))
    ratio = offs[1] / offs[0]
    C.check(f"C5 Lambda = {lam:+.4f}: hierarchy / eq:Wmodel flat on [m_*, 4 m_*] (within 2%), offset from 1 falling "
            f"as 1/ell_*", max(flat) < 0.02 and 0.4 < ratio < 0.6,
            f"offset {offs[0]:+.4f} at ell_* = 6, {offs[1]:+.4f} at 12 (ratio {ratio:.2f}); spread {max(flat):.4f}")


def cm_exact(mm: np.ndarray) -> np.ndarray:
    """c_m = sqrt2 m!/Gamma(m + 1/2) of eq:cm (Lambda = inf)."""
    return np.sqrt(2) * np.exp(np.array([math.lgamma(q + 1) - math.lgamma(q + 0.5) for q in mm]))


def discrete(ell_: float, M: int) -> np.ndarray:
    """W(m) from Pi_{m+1/2} = c_m W(m) and Pi_{m+1/2} - Pi_{m-1/2} = -W(m)/T (s kappa = 1, eps = 1, T = ell)."""
    c = cm_exact(np.arange(M + 1))
    Wd = np.zeros(M + 1)
    Wd[0] = 1 / (c[0] + 1 / ell_)
    for q in range(1, M + 1):
        Wd[q] = Wd[q - 1] * c[q - 1] / (c[q] + 1 / ell_)
    return Wd


mm = np.arange(0, 200)
Wd = discrete(np.inf, 199)
lin_num = np.exp(np.array([math.lgamma(q + 0.5) - math.lgamma(q + 1) for q in mm])) / np.sqrt(2)
C.check("C6 exact c_m, T -> inf: W(m) = Gamma(m+1/2)/(sqrt2 m!) (eq:linforced), m < 200", rel(Wd, lin_num) < 1e-12,
        f"max rel diff {rel(Wd, lin_num):.1e}")
devs = []
for ell_ in (8, 16, 32):
    ms_ = ell_ ** 2 / 2
    mm = np.arange(math.ceil(ms_ / 4), int(4 * ms_) + 1)
    devs.append(rel(discrete(float(ell_), int(4 * ms_))[mm], model(mm, ell_)))
C.check("C6 exact c_m, finite T: W(m)/eq:Wmodel -> 1 on [m_*/4, 4 m_*] as ell_* grows",
        all(b < a for a, b in zip(devs, devs[1:])) and devs[-1] < 0.01,
        "max |ratio - 1| = " + ", ".join(f"{d:.1e}" for d in devs) + " at ell_* = 8, 16, 32")

C.finish()
