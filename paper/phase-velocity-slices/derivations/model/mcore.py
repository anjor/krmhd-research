"""Shared helpers for the checks of the two-channel model (section 4 of the paper, sec:twochannel, and the age-model
equation of section 5.5): a pass/fail collector, the transcription check that ties each script to the equation as
printed in the .tex, the Hermite ladder of one compressive branch and the forced linear hierarchy with a sink.

Conventions (those of appendix D, appD:linear, and of GANDALF/krmhd 0.7.0):
  one field-aligned wavenumber kappa > 0, s = v_th/v_A = beta_i^(1/2), time in units of 1/(v_A k) as the reader
  chooses (only the products s kappa t and t/T enter);
  amplitudes g_m, m = 0..M, d g/dt = -L g + xi e_0,  L = i s kappa A + diag(1/(2T) + nu_m);
  A is the ladder matrix: A[m, m+1] = A[m+1, m] = sqrt((m+1)/2) except A[1, 0] = (1 - 1/Lambda)/sqrt2;
  free-energy weights p_0 = 1 - 1/Lambda, p_m = 1 (m >= 1), so P A is symmetric;
  W(m) = p_m C_mm with C = <g g^dagger>; the injection rate is p_0 q for white noise xi of intensity q;
  Pi_{m+1/2} = -2 s kappa p_m A[m, m+1] Im C[m+1, m];
  E_m(theta) = p_m |(exp(-L_0 theta) e_0 / sqrt(p_0))_m|^2 is the free energy at moment m of a unit injection at age
  theta, with L_0 = i s kappa A + diag(nu_m) (no sink).  At Lambda = inf and nu = 0 on an untruncated ladder,
  E_m(theta) is the Poisson weight exp(-lam) lam^m / m! with lam = (s kappa theta)^2 / 2.
"""
from __future__ import annotations

import math
import os
import re
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.special as sps

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(os.path.dirname(HERE))                    # paper/phase-velocity-slices
SECTIONS = os.path.join(PAPER, "sections")
SQRT5 = math.sqrt(5.0)

# --plant on the command line makes each script use a wrong form of the equation it checks; the checks must then FAIL.
PLANT = "--plant" in sys.argv


class Checker:
    """Collects PASS/FAIL checks; finish() exits with status 1 if any check failed."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.failed: list[str] = []
        self.n = 0
        self.t0 = time.time()
        if PLANT:
            print(f"== {name}: PLANTED ERROR (--plant): the checks of the planted form must FAIL", flush=True)

    def check(self, label: str, ok: bool, detail: str = "") -> bool:
        """Record one check and print [PASS] or [FAIL] with its label and detail."""
        self.n += 1
        ok = bool(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" :: {detail}" if detail else ""), flush=True)
        if not ok:
            self.failed.append(label)
        return ok

    def finish(self) -> None:
        """Print the summary and exit with status 1 if any check failed."""
        print(f"== {self.name}: {self.n - len(self.failed)}/{self.n} checks passed "
              f"({time.time() - self.t0:.1f} s)", flush=True)
        if self.failed:
            print("FAILED CHECKS:", *self.failed, sep="\n  ")
            sys.exit(1)


def section(title: str) -> None:
    """Print a section header."""
    print("=" * 100 + "\n" + title, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# The equation as printed
# ----------------------------------------------------------------------------------------------------------------
def _norm(tex: str) -> str:
    """LaTeX with comments removed and all whitespace dropped, for comparing an equation with its transcription."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    return re.sub(r"\s+", "", tex)


def tex_equation(label: str | None = None, contains: str | None = None) -> tuple[str, str]:
    """The body of the equation environment with \\label{label} (or, for an unlabelled equation, the one whose body
    contains `contains`) in the paper's sections, and the file it is in. Raises LookupError if there is none."""
    for fname in sorted(os.listdir(SECTIONS)):
        if not fname.endswith(".tex"):
            continue
        text = open(os.path.join(SECTIONS, fname), encoding="utf-8").read()
        for m in re.finditer(r"\\begin\{equation\}(.*?)\\end\{equation\}", text, flags=re.S):
            body = m.group(1)
            lab = re.search(r"\\label\{([^}]*)\}", body)
            if label is not None and lab and lab.group(1) == label:
                return re.sub(r"\\label\{[^}]*\}", "", body), fname
            if contains is not None and _norm(contains) in _norm(body):
                return re.sub(r"\\label\{[^}]*\}", "", body), fname
    raise LookupError(label or contains)


def check_transcription(C: Checker, label: str | None, transcribed: str, contains: str | None = None) -> None:
    """Check that the equation in the .tex is, up to whitespace, the LaTeX this script transcribes and checks.
    If the paper's equation changes, this FAILs until the script is brought up to date."""
    name = label or f"unlabelled equation containing {contains!r}"
    try:
        body, fname = tex_equation(label, contains)
    except LookupError:
        C.check(f"{name} is in the paper", False, "not found in sections/*.tex")
        return
    C.check(f"{name} as printed in sections/{fname} is the form checked here", _norm(body) == _norm(transcribed),
            f"tex: {' '.join(body.split())}")


# ----------------------------------------------------------------------------------------------------------------
# The hierarchy
# ----------------------------------------------------------------------------------------------------------------
def ladder(M: int, Lam: float | None) -> np.ndarray:
    """The (M+1) x (M+1) ladder matrix A of one branch; Lam = None means Lambda = inf."""
    A = np.zeros((M + 1, M + 1))
    for m in range(M):
        A[m, m + 1] = A[m + 1, m] = math.sqrt((m + 1) / 2)
    if Lam is not None:
        A[1, 0] = (1 - 1 / Lam) / math.sqrt(2)
    return A


def weights(M: int, Lam: float | None) -> np.ndarray:
    """Free-energy weights p_m: p_0 = 1 - 1/Lambda, p_m = 1 for m >= 1."""
    p = np.ones(M + 1)
    if Lam is not None:
        p[0] = 1 - 1 / Lam
    return p


def hypercoll(M: int, nu: float, n: int) -> np.ndarray:
    """GANDALF's normalised hypercollision rates nu (m/M)^n for m >= 2 (zero at m = 0, 1)."""
    m = np.arange(M + 1)
    r = nu * (m / M) ** n
    r[:2] = 0.0
    return r


def L_matrix(skappa: float, M: int, Lam: float | None, T: float | None, nu_m: np.ndarray | None) -> np.ndarray:
    """L = i s kappa A + diag(1/(2T) + nu_m) of appD:linear; T = None means no sink."""
    d = np.zeros(M + 1) if nu_m is None else nu_m.astype(float).copy()
    if T is not None:
        d = d + 1 / (2 * T)
    return 1j * skappa * ladder(M, Lam) + np.diag(d)


def lyapunov(skappa: float, M: int, Lam: float | None, T: float | None, nu_m: np.ndarray | None = None,
             eps: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stationary covariance of appD:linear with injection rate eps (q = eps/p_0), by Bartels-Stewart.
    Returns (W, Pi, C) with W(m) = p_m C_mm and Pi[m] = Pi_{m+1/2} = -2 s kappa p_m A[m, m+1] Im C[m+1, m]."""
    L = L_matrix(skappa, M, Lam, T, nu_m)
    p = weights(M, Lam)
    q = eps / p[0]
    Q = np.zeros((M + 1, M + 1), complex)
    Q[0, 0] = q
    C = sla.solve_continuous_lyapunov(L, Q)            # solves L C + C L^H = Q
    W = p * np.real(np.diag(C))
    A = ladder(M, Lam)
    Pi = np.array([-2 * skappa * p[m] * A[m, m + 1] * np.imag(C[m + 1, m]) for m in range(M)])
    return W, Pi, C


def unit_injection(skappa: float, M: int, Lam: float | None, nu_m: np.ndarray | None,
                   thetas: np.ndarray) -> np.ndarray:
    """E_m(theta) for each theta (rows) and m (columns): free energy at moment m of a unit injection into g_0 at age
    theta, evolved by L_0 = i s kappa A + diag(nu_m) (no sink), by eigen-expansion of L_0."""
    L0 = L_matrix(skappa, M, Lam, None, nu_m)
    p = weights(M, Lam)
    lam, V = sla.eig(L0)
    c = sla.solve(V, np.eye(M + 1)[:, 0] / math.sqrt(p[0]))
    g = (V[None, :, :] * (np.exp(-np.outer(thetas, lam)) * c[None, :])[:, None, :]).sum(axis=2)
    return p[None, :] * np.abs(g) ** 2


def poisson_E(m: np.ndarray | int, x: np.ndarray) -> np.ndarray:
    """Poisson weight exp(-lam) lam^m / m! with lam = x^2/2 (x = s kappa theta), for arrays m (rows) and x."""
    m = np.atleast_1d(np.asarray(m, float))[:, None]
    lam = np.atleast_1d(np.asarray(x, float))[None, :] ** 2 / 2
    return np.exp(sps.xlogy(m, lam) - lam - sps.gammaln(m + 1))


def S_age(theta: np.ndarray, g0: float, g1: float, tc: float) -> np.ndarray:
    """Survival S = exp(-int_0^theta gamma) for gamma = g0 + (g1 - g0)(1 - exp(-theta/tc)) (section 5.5)."""
    return np.exp(-g1 * theta + (g1 - g0) * tc * (1 - np.exp(-theta / tc)))


def gamma_age(theta: np.ndarray, g0: float, g1: float, tc: float) -> np.ndarray:
    """The age-dependent sink gamma(theta) = g0 + (g1 - g0)(1 - exp(-theta/tc)) of section 5.5."""
    return g0 + (g1 - g0) * (1 - np.exp(-theta / tc))


def rel(a: np.ndarray | float, b: np.ndarray | float) -> float:
    """Largest relative difference |a/b - 1|."""
    return float(np.max(np.abs(np.asarray(a) / np.asarray(b) - 1)))
