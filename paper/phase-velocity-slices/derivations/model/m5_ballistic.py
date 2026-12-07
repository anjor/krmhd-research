"""m5_ballistic: checks the ballistic solution along curved initial field lines, lag:ballistic of section 3.1
(fr:solution): for Lambda = inf and without collisions, L is multiplication by u, and
    G(X_t(xi), u, t) = G(xi_{-sut}, u, 0),
where X_t is the flow map of the E x B flow and xi_l is the point reached from xi by following the field line of
bhat(., 0) through a distance l in z; in a straight initial field this is G(xi - sut zhat, u, 0).

The check builds G from this formula for a flow and a field that are exact solutions of the ideal induction equation
and verifies that it solves the kinetic equation of one slice at Lambda = inf,
    d_t G + {Phi, G} + s u grad_par G = 0,   grad_par = d_z + {Psi, .},   {f, h} = f_x h_y - f_y h_x,
with u_perp = zhat x grad Phi and b_perp = zhat x grad Psi (the conventions of derivations/dynamics/dcore.py, checked
against GANDALF in d01). The flow is the 3D twisting flow Phi = Omega(z) r^2/2 of d00 E3, whose flow map rotates each
plane z by Omega(z) t, and Psi(t) = Psi0(Rot(-Omega t) x_perp, z) + t Omega'(z) r^2/2 is Cauchy's solution for any
Psi0 (d00 E3 (a), (b)).

A  lag:ballistic in sections/*.tex is the form transcribed here.
B  Uniform initial twist Psi0 = q r^2/2, whose field lines are helices, xi_l = (Rot(q l) xi_perp, xi_z + l): the
   residual of the kinetic equation, differentiated exactly by SymPy, vanishes at random points (to 1e-12), for a
   non-axisymmetric G(., u, 0) and a z-dependent Omega(z); with q = 0 (straight initial field) the formula is
   G(xi - sut zhat, u, 0) and the residual vanishes too.
C  A general initial field, Psi0 = 0.3 sin x cos(0.8 y + 0.5 z) + 0.2 cos(1.3 x - 0.4 y) sin z, whose field lines are
   integrated numerically (DOP853, rtol 1e-13): the residual by fourth-order finite differences is at the level of
   the differencing error (< 1e-7) at random points, against terms of order one.
D  Controls that must not solve the equation (they PASS when their residual is large): the straight-line formula
   G(xi - sut zhat, u, 0) in the curved field of C, and the Eulerian formula G(x - sut zhat, u, 0) that ignores the
   flow.
Planted error (run once with --plant): xi_{+sut} in place of xi_{-sut}; B and C must FAIL.

Run from the repository root:
    uv run python paper/phase-velocity-slices/derivations/model/m5_ballistic.py [--plant]
Exit status 1 if any check fails.
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from mcore import PLANT, Checker, check_transcription, section

C = Checker("m5_ballistic")
SIGN = 1 if PLANT else -1                              # xi_{SIGN s u t}; the paper has -sut
rng = np.random.default_rng(20261207)

section("A  the equation as printed")
check_transcription(C, "lag:ballistic",
                    r"G\big(\boldsymbol X_t(\boldsymbol\xi),u,t\big)=G\big(\boldsymbol\xi_{-sut},u,0\big),")

x, y, z, t, s, u = sp.symbols("x y z t s u", real=True)


def br(a: sp.Expr, b: sp.Expr) -> sp.Expr:
    """Poisson bracket {a, b} = a_x b_y - a_y b_x."""
    return sp.diff(a, x) * sp.diff(b, y) - sp.diff(a, y) * sp.diff(b, x)


def rot(ang: sp.Expr, a: sp.Expr, b: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """Rotate (a, b) by the angle ang."""
    return sp.cos(ang) * a - sp.sin(ang) * b, sp.sin(ang) * a + sp.cos(ang) * b


Om = 0.7 + 0.5 * sp.sin(z)                             # Omega(z)
Phi = Om * (x ** 2 + y ** 2) / 2


def G0(a: sp.Expr, b: sp.Expr, c: sp.Expr) -> sp.Expr:
    """A smooth, non-axisymmetric initial slice G(., u, 0)."""
    return sp.exp(-(a ** 2 + b ** 2) / 4) * sp.cos(2 * c + a) + 0.3 * sp.sin(b * c) + 0.2 * a * b ** 2


def residual(G: sp.Expr, Psi: sp.Expr) -> sp.Expr:
    """d_t G + {Phi, G} + s u (d_z G + {Psi, G})."""
    return sp.diff(G, t) + br(Phi, G) + s * u * (sp.diff(G, z) + br(Psi, G))


section("B  helical initial field lines (exact derivatives)")
pts = rng.uniform([-1.5, -1.5, 0, 0.1, 0.3, -2], [1.5, 1.5, 2 * np.pi, 1.5, 1.2, 2], size=(25, 6))
for q in (0.9, 0.0):
    Psi0 = lambda a, b, c: q * (a ** 2 + b ** 2) / 2                                    # noqa: E731
    xr, yr = rot(-Om * t, x, y)                                                          # X_t^{-1}(x)
    ell = SIGN * s * u * t
    fx, fy = rot(q * ell, xr, yr)                                                        # xi_ell, helical lines
    G = G0(fx, fy, z + ell)
    Psi = Psi0(xr, yr, z) + t * sp.diff(Om, z) * (x ** 2 + y ** 2) / 2
    R = sp.lambdify((x, y, z, t, s, u), residual(G, Psi), "numpy")
    scale = sp.lambdify((x, y, z, t, s, u), sp.Abs(sp.diff(G, t)) + sp.Abs(br(Phi, G)), "numpy")
    r = np.array([abs(R(*p)) for p in pts])
    sc = np.array([scale(*p) for p in pts])
    what = "helical lines (q = 0.9)" if q else "straight initial field (q = 0): G(xi - sut zhat, u, 0)"
    C.check(f"B  {what}: kinetic-equation residual vanishes", r.max() < 1e-12,
            f"max |residual| {r.max():.1e} against terms of size {np.median(sc):.2f}")

section("C  a general initial field, numerical field lines")
Psi0e = 0.3 * sp.sin(x) * sp.cos(0.8 * y + 0.5 * z) + 0.2 * sp.cos(1.3 * x - 0.4 * y) * sp.sin(z)
dPx = sp.lambdify((x, y, z), sp.diff(Psi0e, x), "numpy")
dPy = sp.lambdify((x, y, z), sp.diff(Psi0e, y), "numpy")
OmN = sp.lambdify(z, Om, "numpy")
dOmN = sp.lambdify(z, sp.diff(Om, z), "numpy")
G0N = sp.lambdify((x, y, z), G0(x, y, z), "numpy")
xr, yr = rot(-Om * t, x, y)
PsiT = Psi0e.subs({x: xr, y: yr}, simultaneous=True) + t * sp.diff(Om, z) * (x ** 2 + y ** 2) / 2
PsiTx = sp.lambdify((x, y, z, t), sp.diff(PsiT, x), "numpy")
PsiTy = sp.lambdify((x, y, z, t), sp.diff(PsiT, y), "numpy")


def follow(a: float, b: float, c: float, ell: float) -> tuple[float, float, float]:
    """xi_ell: follow the field line of bhat(., 0) = zhat + zhat x grad Psi0 from (a, b, c) through ell in z."""
    if ell == 0:
        return a, b, c
    f = lambda zz, w: [-dPy(w[0], w[1], zz), dPx(w[0], w[1], zz)]                      # noqa: E731
    sol = solve_ivp(f, (c, c + ell), [a, b], method="DOP853", rtol=1e-13, atol=1e-15)
    return sol.y[0, -1], sol.y[1, -1], c + ell


def G_num(X: float, Y: float, Z: float, Tt: float, s_: float, u_: float, mode: str = "paper") -> float:
    """G(x, u, t) from the ballistic formula (mode "paper"), or from the controls "straight" (xi - sut zhat in the
    curved field) and "euler" (x - sut zhat, ignoring the flow)."""
    ang = -OmN(Z) * Tt
    a, b = np.cos(ang) * X - np.sin(ang) * Y, np.sin(ang) * X + np.cos(ang) * Y
    ell = SIGN * s_ * u_ * Tt if mode == "paper" else -s_ * u_ * Tt
    if mode == "paper":
        return G0N(*follow(a, b, Z, ell))
    if mode == "straight":
        return G0N(a, b, Z + ell)
    return G0N(X, Y, Z + ell)


def fd_residual(p: np.ndarray, mode: str = "paper") -> tuple[float, float]:
    """Residual of the kinetic equation at p = (x, y, z, t, s, u) by fourth-order central differences, and the size
    of its largest term."""
    h = 2e-3
    X, Y, Z, Tt, s_, u_ = p

    def d(i: int) -> float:
        e = np.zeros(4)
        e[i] = h
        f = lambda k: G_num(*(np.array([X, Y, Z, Tt]) + k * e), s_, u_, mode)          # noqa: E731
        return (-f(2) + 8 * f(1) - 8 * f(-1) + f(-2)) / (12 * h)

    Gx, Gy, Gz, Gt = d(0), d(1), d(2), d(3)
    Phx, Phy = OmN(Z) * X, OmN(Z) * Y
    Px, Py = PsiTx(X, Y, Z, Tt), PsiTy(X, Y, Z, Tt)
    terms = [Gt, Phx * Gy - Phy * Gx, s_ * u_ * Gz, s_ * u_ * (Px * Gy - Py * Gx)]
    return abs(sum(terms)), max(abs(v) for v in terms)


pts = rng.uniform([-1.2, -1.2, 0, 0.2, 0.4, -1.8], [1.2, 1.2, 2 * np.pi, 1.2, 1.0, 1.8], size=(8, 6))
res = np.array([fd_residual(p) for p in pts])
C.check("C  general Psi0: residual of the ballistic formula at the level of the differencing error",
        res[:, 0].max() < 1e-7, f"max |residual| {res[:, 0].max():.1e}, largest term {res[:, 1].max():.2f}")

section("D  controls that must fail to solve the equation")
for mode, what in (("straight", "straight-line formula G(xi - sut zhat, u, 0) in the curved field of C"),
                   ("euler", "Eulerian formula G(x - sut zhat, u, 0), ignoring the flow")):
    rc = np.array([fd_residual(p, mode) for p in pts[:4]])
    C.check(f"D  {what} does not solve it", rc[:, 0].max() > 1e-2, f"max |residual| {rc[:, 0].max():.2f}")

C.finish()
