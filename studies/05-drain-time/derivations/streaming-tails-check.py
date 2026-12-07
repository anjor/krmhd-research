"""Check script for derivations/streaming-tails.md: each step, on a linear system with a fixed operator L, computed
exactly (Lyapunov equation for the forced state, matrix exponentials for the tail and the cohort).

The system is a toy of the compressive sector: a state g over n_k perpendicular shells and n_m Hermite moments, free
energy W = |g|^2/2, an antisymmetric operator A (advection between neighbouring shells, streaming between neighbouring
moments) that conserves W, a perpendicular sink K_perp = diag(eta k^4) and a collisional sink K_nu = diag(nu (m/M)^6),
forced in one direction b at rate eps by white noise: dg = (A - K_perp - K_nu) g dt + sqrt(2 eps) b dB.
The losses are D_x = g^T K_x g, so dW/dt = eps - D_perp - D_nu.

Prints PASS or FAIL per check and exits 1 on any FAIL. Usage: uv run python derivations/streaming-tails-check.py
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, solve_continuous_lyapunov

FAILS: list[str] = []


def check(name: str, a: float, b: float, rtol: float = 1e-6, atol: float = 1e-10) -> None:
    """Print PASS when a and b agree to rtol (relative) or atol (absolute), FAIL with both values otherwise."""
    ok = abs(a - b) <= max(rtol * max(abs(a), abs(b)), atol)
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": {a:.10g} against {b:.10g}"))
    if not ok:
        FAILS.append(name)


def toy(n_k: int = 4, n_m: int = 6, eta: float = 0.005, nu: float = 5.0, c_adv: float = 1.0, s_str: float = 1.2,
        adv: bool = True, stream: bool = True, k_perp_scale: float | None = None, adv_m_slope: float = 0.5) -> dict:
    """The toy's operators. Index (k, m) -> k * n_m + m; k = 1..n_k, m = 0..n_m-1.
    k_perp_scale: when given, K_perp = k_perp_scale * identity (a limit check).
    adv_m_slope: the advection between shells is c_adv (1 + adv_m_slope m/(n_m - 1)), so it depends on m and does not
    commute with the streaming. With adv_m_slope = 0 the operator is a Kronecker sum over (k, m), the streaming commutes
    with the perpendicular dynamics (the frozen-flux case), and gamma_perp does not depend on the streaming."""
    n = n_k * n_m
    idx = lambda k, m: k * n_m + m  # noqa: E731
    A = np.zeros((n, n))
    for k in range(n_k):
        for m in range(n_m):
            if adv and k + 1 < n_k:  # advection between shells k and k+1
                c = c_adv * (1 + adv_m_slope * m / (n_m - 1))
                A[idx(k + 1, m), idx(k, m)] += c
                A[idx(k, m), idx(k + 1, m)] -= c
            if stream and m + 1 < n_m:  # streaming between m and m+1, the Hermite weight sqrt((m+1)/2)
                w = s_str * np.sqrt((m + 1) / 2)
                A[idx(k, m + 1), idx(k, m)] += w
                A[idx(k, m), idx(k, m + 1)] -= w
    kk = np.repeat(np.arange(1, n_k + 1), n_m).astype(float)
    mm = np.tile(np.arange(n_m), n_k).astype(float)
    Kp = np.diag(eta * kk**4) if k_perp_scale is None else k_perp_scale * np.eye(n)
    Kn = np.diag(nu * (mm / (n_m - 1)) ** 6)
    b = np.zeros(n)
    b[idx(0, 0)] = 1.0  # forced: m = 0 in the first shell
    return dict(A=A, Kp=Kp, Kn=Kn, L=A - Kp - Kn, b=b)


def exact(sys_: dict, eps: float = 0.3) -> dict:
    """Forced steady covariance, and functions of the tail age tau and the cohort age a."""
    L, Kp, Kn, b = sys_["L"], sys_["Kp"], sys_["Kn"], sys_["b"]
    Sig = solve_continuous_lyapunov(L, -2 * eps * np.outer(b, b))
    tail = lambda tau: expm(L * tau) @ Sig @ expm(L * tau).T  # noqa: E731
    gh = np.sqrt(2.0) * b  # unit free energy, |gh|^2 / 2 = 1
    coh = lambda a: expm(L * a) @ gh  # noqa: E731
    return dict(
        eps=eps,
        Wbar=lambda tau: 0.5 * np.trace(tail(tau)),
        Dp=lambda tau: np.trace(Kp @ tail(tau)),
        Dn=lambda tau: np.trace(Kn @ tail(tau)),
        S=lambda a: 0.5 * coh(a) @ coh(a),
        lp=lambda a: coh(a) @ Kp @ coh(a),
        ln=lambda a: coh(a) @ Kn @ coh(a),
    )


def d(f, x: float, h: float = 1e-4) -> float:
    """Central difference."""
    return (f(x + h) - f(x - h)) / (2 * h)


def perp_survival_estimator(E: dict, upto: float = 3.0, n: int = 3001) -> float:
    """Step 9: -ln S_perp(upto) = -ln S(upto) + int_0^upto C'(tau)/S(tau) dtau, with S and C from the tail's losses."""
    tau = np.linspace(0.0, upto, n)
    S = np.array([(E["Dp"](t) + E["Dn"](t)) / E["eps"] for t in tau])
    C = np.array([E["Dn"](t) / E["eps"] for t in tau])
    dC = np.gradient(C, tau, edge_order=2)
    return float(-np.log(S[-1] / S[0]) + np.trapezoid(dC / S, tau))


def perp_survival_cohort(E: dict, upto: float = 3.0) -> float:
    """The definition: -ln S_perp(upto) = int_0^upto l_perp(a)/S(a) da, from the cohort."""
    return quad(lambda a: E["lp"](a) / E["S"](a), 0.0, upto, limit=200)[0]


def main() -> int:
    eps = 0.3
    E = exact(toy(), eps)
    BIG = 60.0
    # Step 4: the forced state is a sum of cohorts.
    check("step 4: W_ss = eps int_0^inf S", E["Wbar"](0.0), eps * quad(E["S"], 0, BIG, limit=400)[0], rtol=1e-6)
    check("step 4: Dperp_ss = eps int_0^inf l_perp", E["Dp"](0.0), eps * quad(E["lp"], 0, BIG, limit=400)[0], rtol=1e-6)
    check("step 4: Dnu_ss = eps int_0^inf l_nu", E["Dn"](0.0), eps * quad(E["ln"], 0, BIG, limit=400)[0], rtol=1e-6)
    for tau in (0.5, 1.5, 3.0):
        # Step 5: a tail keeps the cohorts of age >= tau.
        check(f"step 5: W(tau={tau}) = eps int_tau^inf S", E["Wbar"](tau), eps * quad(E["S"], tau, BIG, limit=400)[0])
        check(f"step 5: Dperp(tau={tau}) = eps int_tau^inf l_perp", E["Dp"](tau), eps * quad(E["lp"], tau, BIG, limit=400)[0])
        check(f"step 5: Dnu(tau={tau}) = eps int_tau^inf l_nu", E["Dn"](tau), eps * quad(E["ln"], tau, BIG, limit=400)[0])
        # Step 3: the cohort's budget.
        check(f"step 3: dS/da = -l_perp - l_nu at a={tau}", d(E["S"], tau), -E["lp"](tau) - E["ln"](tau), rtol=1e-6)
        # Step 6: the survival from the tail's losses.
        check(f"step 6: Dperp + Dnu = eps S at tau={tau}", E["Dp"](tau) + E["Dn"](tau), eps * E["S"](tau))
        # Step 7: the free energy decays at the total loss.
        check(f"step 7: dW/dtau = -(Dperp + Dnu) at tau={tau}", d(E["Wbar"], tau), -(E["Dp"](tau) + E["Dn"](tau)), rtol=1e-6)
        # Step 8: the perpendicular rate from the tail equals the cohort's.
        check(f"step 8: gamma_perp from the tail = l_perp/S at tau={tau}",
              -d(E["Dp"], tau) / (E["Dp"](tau) + E["Dn"](tau)), E["lp"](tau) / E["S"](tau), rtol=1e-6)
    check("step 6: Dperp + Dnu = eps at tau = 0 (the forced balance)", E["Dp"](0.0) + E["Dn"](0.0), eps)
    # Step 9: the one-derivative form of the perpendicular survival.
    est, coh = perp_survival_estimator(E), perp_survival_cohort(E)
    check("step 9: -ln S_perp(3) from the tail = int_0^3 l_perp/S", est, coh, rtol=1e-5)
    # Limits.
    E0 = exact(toy(nu=0.0), eps)
    check("limit nu = 0: -ln S_perp(3) = -ln S(3) (the scalar's route A)",
          perp_survival_estimator(E0), -np.log((E0["Dp"](3.0) + E0["Dn"](3.0)) / eps), rtol=1e-5)
    g = 0.37
    Eg = exact(toy(adv=False, stream=False, nu=0.0, k_perp_scale=g), eps)
    check("limit A = 0, K_perp = g I: <gamma_perp> = 2g", perp_survival_estimator(Eg) / 3.0, 2 * g, rtol=1e-5)
    Egn = exact(toy(adv=False, stream=False, nu=3.0, k_perp_scale=g), eps)
    check("limit K_perp = g I with collisions: <gamma_perp> = 2g", perp_survival_estimator(Egn) / 3.0, 2 * g, rtol=1e-4)
    Ec = exact(toy(adv_m_slope=0.0), eps)
    Es = exact(toy(adv_m_slope=0.0, stream=False, nu=0.0), eps)
    check("limit: streaming that commutes with the perpendicular dynamics leaves <gamma_perp> at the scalar's",
          perp_survival_estimator(Ec), perp_survival_estimator(Es), rtol=1e-5)
    S3 = (E["Dp"](3.0) + E["Dn"](3.0)) / eps
    print(f"toy (n_k 4, n_m 6, eta 0.005, nu 5, c_adv 1, adv_m_slope 0.5, s_str 1.2, fixed flow): <gamma_perp>_0-3 = {est / 3:.4f}, "
          f"<gamma_nu>_0-3 = {(-np.log(S3) - est) / 3:.4f}, S(3) = {S3:.4f}, Dnu/eps = {E['Dn'](0.0) / eps:.4f}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
