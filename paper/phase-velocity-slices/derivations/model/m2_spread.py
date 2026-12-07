"""m2_spread: checks the two-channel model with a spread of field-aligned wavenumbers, eq:Wspread of section 4.1
(sec:twochannel), and the statements made about it: that it is the P(kappa)-weighted sum of eq:Wmodel, that a spread
of kappa makes the decline more gradual because the largest kappa survives to the largest m, that the local slope
as a function of m/m_* (m_* at the mean kappa_1) depends only on the shape of P(kappa/kappa_1), and that the forced
linear hierarchy summed over P(kappa) reproduces eq:Wspread at large m.

A  eq:Wspread in sections/*.tex is the form transcribed here.
B  Quadrature of eq:Wspread (scipy.integrate.quad) against closed forms and limits:
   B1 a narrow P(kappa) (normal, width sigma about kappa_0 = 1.7) gives eq:Wmodel at kappa_0, with an error falling
      as sigma^2;
   B2 for kappa = 1/y with y Gamma-distributed (shape a, scale th), eq:Wspread is
      W(m) = eps a th / (s sqrt(2m)) [1 + th sqrt(2m)/(s T)]^-(a+1)   (a power law at large m: the large-kappa tail
      survives), and the quadrature matches it;
   B3 for P(kappa) uniform on [kappa_a, kappa_b], -d ln W / d sqrt(2m) tends to 1/(s kappa_b T) at large m (as
      1/sqrt(m)): the free energy at the largest kappa survives to the largest m;
   B4 the local slope d ln W/d ln m as a function of m/m_*, m_* = (s kappa_1 T)^2/2, is the same for two choices of
      (s, T, kappa_1) with the same shape of P(kappa/kappa_1);
   B5 the range of m/m_* where |slope + 1| <= 0.15 is a factor 3.449 in m for one kappa, and wider for every spread
      tried (uniform, Gamma and two-point P), tending to 3.449 as the spread vanishes.
C  The forced linear hierarchy (appD:linear, Lambda = inf, closed form of m1 C2) summed over a three-point P(kappa)
   gives eq:Wspread at large m: the ratio on [m_*/4, 4 m_*] tends to 1 as ell_* = s kappa_1 T grows.
Planted error (run once with --plant): eq:Wspread with 1/(s kappa^2 ...) in place of 1/(s kappa ...); B1, B2 and C
must FAIL.

Run from the repository root:
    uv run python paper/phase-velocity-slices/derivations/model/m2_spread.py [--plant]
Exit status 1 if any check fails.
"""
from __future__ import annotations

import math

import mpmath as mp
import numpy as np
from scipy import integrate, optimize, stats

from mcore import PLANT, Checker, check_transcription, section

C = Checker("m2_spread")


def integrand(kap: float, m: float, s: float, T: float) -> float:
    """The integrand of eq:Wspread without P(kappa), with eps = 1 (planted: an extra 1/kappa)."""
    w = 1 / (s * kap * math.sqrt(2 * m)) * math.exp(-math.sqrt(2 * m) / (s * kap * T))
    return w / kap if PLANT else w


def W_spread(P, lo: float, hi: float, m: float, s: float, T: float, points=None) -> float:
    """eq:Wspread by adaptive quadrature over kappa in [lo, hi] for the density P."""
    return integrate.quad(lambda q: P(q) * integrand(q, m, s, T), lo, hi, limit=400, epsabs=0, epsrel=1e-12,
                          points=points)[0]


def W_model(m: np.ndarray | float, s: float, kap: float, T: float) -> np.ndarray | float:
    """eq:Wmodel with eps = 1."""
    m = np.asarray(m, float)
    return 1 / (s * kap * np.sqrt(2 * m)) * np.exp(-np.sqrt(2 * m) / (s * kap * T))


# ----------------------------------------------------------------------------------------------------------------
section("A  the equation as printed")
check_transcription(C, "eq:Wspread", r"W(m)=\eps\int P(\kappa)\,\frac{1}{s\kappa\sqrt{2m}}"
                                     r"\exp\!\Big(-\frac{\sqrt{2m}}{s\kappa T}\Big)\,\dd\kappa ,")

# ----------------------------------------------------------------------------------------------------------------
section("B  quadrature of eq:Wspread against closed forms and limits")
s, T, k0 = 0.7, 9.0, 1.7
ms = np.array([1.0, 10.0, 50.0, 200.0, 800.0])
errs = []
for sig in (0.1, 0.03, 0.01):
    P = stats.norm(k0, sig).pdf
    Wq = np.array([W_spread(P, k0 - 12 * sig, k0 + 12 * sig, m, s, T, points=[k0]) for m in ms])
    errs.append(float(np.max(np.abs(Wq / W_model(ms, s, k0, T) - 1))))
C.check("B1 narrow P(kappa) about kappa_0: eq:Wspread -> eq:Wmodel(kappa_0), error ~ sigma^2",
        errs[-1] < 2e-3 and errs[0] / errs[1] > 8 and errs[1] / errs[2] > 8,
        "max rel error " + ", ".join(f"{e:.1e}" for e in errs) + " at sigma = 0.1, 0.03, 0.01")
a, th = 3.0, 0.4
P_ig = stats.invgamma(a, scale=1 / th).pdf          # kappa = 1/y, y ~ Gamma(a, scale th)
Wq = np.array([W_spread(P_ig, 0, np.inf, m, s, T) for m in ms])
Wc = a * th / (s * np.sqrt(2 * ms)) * (1 + th * np.sqrt(2 * ms) / (s * T)) ** (-(a + 1))
C.check("B2 kappa = 1/y, y ~ Gamma(a, th): quadrature = eps a th/(s sqrt(2m)) [1 + th sqrt(2m)/(s T)]^-(a+1)",
        float(np.max(np.abs(Wq / Wc - 1))) < 1e-9, f"max rel diff {float(np.max(np.abs(Wq / Wc - 1))):.1e}")
ka, kb = 0.5, 1.5
P_u = stats.uniform(ka, kb - ka).pdf
rates = []
for x in (40.0, 160.0, 640.0, 2560.0):                  # x = sqrt(2m)
    h = 1e-3 * x
    lw = [math.log(W_spread(P_u, ka, kb, (xx ** 2) / 2, s, T)) for xx in (x - h, x + h)]
    rates.append(-(lw[1] - lw[0]) / (2 * h) * s * kb * T)
C.check("B3 P uniform on [kappa_a, kappa_b]: -d ln W/d sqrt(2m) x s kappa_b T -> 1 at large m (largest kappa "
        "survives); the approach is ~ 1/sqrt(m)", abs(rates[-1] - 1) < 0.01
        and all(abs(b - 1) < abs(a - 1) for a, b in zip(rates, rates[1:])),
        ", ".join(f"{r:.4f}" for r in rates) + " at sqrt(2m) = 40, 160, 640, 2560")


def slope_vs_u(shape: list[tuple[float, float]], kap1: float, s_: float, T_: float, us: np.ndarray) -> np.ndarray:
    """d ln W/d ln m at m = u m_* for a discrete P with points (kappa/kappa_1, weight); m_* = (s kappa_1 T)^2/2."""
    mstar = (s_ * kap1 * T_) ** 2 / 2
    out = []
    for u in us:
        def lnW(lm: float) -> float:
            m = math.exp(lm)
            return math.log(sum(w * integrand(r * kap1, m, s_, T_) for r, w in shape))
        lm, h = math.log(u * mstar), 1e-5
        out.append((lnW(lm + h) - lnW(lm - h)) / (2 * h))
    return np.array(out)


shape = [(0.4, 0.2), (0.9, 0.5), (1.5, 0.3)]
norm = sum(r * w for r, w in shape)
shape = [(r / norm, w) for r, w in shape]                 # mean of kappa/kappa_1 = 1
us = np.array([0.1, 0.3, 1.0, 3.0, 10.0])
s1 = slope_vs_u(shape, 1.0, 1.0, 5.0, us)
s2 = slope_vs_u(shape, 2.7, 0.3, 40.0, us)
C.check("B4 slope against m/m_* depends only on the shape of P(kappa/kappa_1)", float(np.max(np.abs(s1 - s2))) < 1e-6,
        f"max difference {float(np.max(np.abs(s1 - s2))):.1e}; slopes {np.round(s1, 3)}")


def band(shape: list[tuple[float, float]] | None, dist=None) -> float:
    """Factor in m over which |d ln W/d ln m + 1| <= 0.15 around the crossing of -1 (m_* at kappa_1 = 1)."""
    s_, T_ = 1.0, 10.0
    mstar = (s_ * T_) ** 2 / 2

    def slope(u: float) -> float:
        lm, h = math.log(u * mstar), 1e-5
        if dist is None:
            f = lambda q: math.log(sum(w * integrand(r, math.exp(q), s_, T_) for r, w in shape))  # noqa: E731
        else:
            lo, hi = dist.support()
            f = lambda q: math.log(W_spread(dist.pdf, max(lo, 1e-6), min(hi, 60), math.exp(q), s_, T_))  # noqa: E731
        return (f(lm + h) - f(lm - h)) / (2 * h)

    u_lo = optimize.brentq(lambda u: slope(u) + 0.85, 1e-3, 1.0)
    u_hi = optimize.brentq(lambda u: slope(u) + 1.15, u_lo, 1e3)
    return u_hi / u_lo


single = band([(1.0, 1.0)])
C.check("B5 one kappa: |slope + 1| <= 0.15 over a factor 3.449 in m", abs(single - 1.69 / 0.49) < 1e-6,
        f"factor {single:.4f}")
spreads = {
    "uniform +-50%": band(None, stats.uniform(0.5, 1.0)),
    "uniform +-5%": band(None, stats.uniform(0.95, 0.1)),
    "Gamma shape 4": band(None, stats.gamma(4, scale=0.25)),
    "Gamma shape 16": band(None, stats.gamma(16, scale=1 / 16)),
    "two-point 0.5/1.5": band([(0.5, 0.5), (1.5, 0.5)]),
}
C.check("B5 a spread of kappa widens the range (decline more gradual), tending to 3.449 as the spread vanishes",
        all(v > single for v in spreads.values()) and abs(spreads["uniform +-5%"] - single) < 0.02
        and spreads["uniform +-50%"] > spreads["uniform +-5%"],
        ", ".join(f"{k} {v:.3f}" for k, v in spreads.items()))

# ----------------------------------------------------------------------------------------------------------------
section("C  the forced linear hierarchy summed over P(kappa) reproduces eq:Wspread at large m")
mp.mp.dps = 30


def hier(mm: int, skap: float, T_: float) -> float:
    """W(m) of the forced hierarchy at Lambda = inf with sink 1/T at s kappa = skap, eps = 1 (closed form, m1 C2)."""
    ell = skap * T_
    return float(mp.gamma(2 * mm + 1) / (2 ** mm * mp.factorial(mm)) * mp.e ** (1 / (4 * mp.mpf(ell) ** 2))
                 * mp.pcfd(-2 * mm - 1, 1 / mp.mpf(ell))) / skap


pts = [(0.6, 0.3), (1.0, 0.4), (1.4, 0.3)]                 # (kappa/kappa_1, weight), mean 1
devs = []
for ell in (6.0, 12.0, 24.0):
    mstar = ell ** 2 / 2
    mm = np.unique(np.linspace(math.ceil(mstar / 4), 4 * mstar, 25).astype(int))
    Wh = np.array([sum(w * hier(int(q), r, ell) for r, w in pts) for q in mm])
    Ws = np.array([sum(w * integrand(r, q, 1.0, ell) for r, w in pts) for q in mm])
    devs.append(float(np.max(np.abs(Wh / Ws - 1))))
C.check("C  sum over P(kappa) of the hierarchy / eq:Wspread -> 1 on [m_*/4, 4 m_*] as ell_* grows",
        devs[-1] < 0.01 and devs[0] > devs[1] > devs[2],
        "max |ratio - 1| = " + ", ".join(f"{d:.1e}" for d in devs) + " at ell_* = 6, 12, 24")

C.finish()
