"""Second route for derivations/streaming-tails.md: a Monte Carlo of the forced toy and its forcing-off tails.

Independent of streaming-tails-check.py (no shared code): the operators are built with Kronecker products, the forced
state is reached by integrating the stochastic equation dg = L(t) g dt + sqrt(2 eps) b dB for R realisations, the
forcing is switched off, and the tails' mean losses D_perp(tau) and D_nu(tau) go into the estimator of step 9:
    -ln S_perp(3) = -ln S(3) + int_0^3 C'(tau)/S(tau) dtau,  S = (D_perp + D_nu)/eps,  C = D_nu/eps.
The truth it is compared with is the cohort's own perpendicular survival, int_0^3 <l_perp>/<S> da, from a unit of free
energy injected at the switch-off and carried by the same flow in each realisation.

Two flows: a fixed one, whose numbers match the check script's printed line, and one whose advection flips sign at
random (a telegraph process), so that L(t) is random in time as the turbulent flow is.
Prints the estimator, with its error over 10 batches of realisations, and the cohort's value; PASS when they agree to
3 errors. Usage: uv run python derivations/streaming-tails-route2.py
"""
from __future__ import annotations

import sys

import numpy as np

N_K, N_M = 4, 6
ETA, NU, C_ADV, SLOPE, S_STR, EPS = 0.005, 5.0, 1.0, 0.5, 1.2, 0.3


def operators() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advection (antisymmetric, between neighbouring shells, strength rising with m), streaming (antisymmetric,
    between neighbouring moments, Hermite weight sqrt((m+1)/2)), the two sinks, and the forced direction (m = 0, k = 1).
    State index: k * N_M + m."""
    Tk = np.diag(np.ones(N_K - 1), -1) - np.diag(np.ones(N_K - 1), 1)
    cm = np.diag(C_ADV * (1 + SLOPE * np.arange(N_M) / (N_M - 1)))
    A_adv = np.kron(Tk, cm)
    w = S_STR * np.sqrt(np.arange(1, N_M) / 2)
    Tm = np.diag(w, -1) - np.diag(w, 1)
    A_str = np.kron(np.eye(N_K), Tm)
    Kp = np.kron(np.diag(ETA * np.arange(1, N_K + 1.0) ** 4), np.eye(N_M))
    Kn = np.kron(np.eye(N_K), np.diag(NU * (np.arange(N_M) / (N_M - 1.0)) ** 6))
    b = np.zeros(N_K * N_M)
    b[0] = 1.0
    return A_adv, A_str, Kp, Kn, b


def run(random_flow: bool, R: int = 4000, dt: float = 2e-3, t_spin: float = 12.0, t_tail: float = 3.2,
        flip_rate: float = 2.0, seed: int = 7) -> dict:
    """Forced state, then the tail and the cohort. Returns the per-realisation series over the tail."""
    rng = np.random.default_rng(seed)
    A_adv, A_str, Kp, Kn, b = operators()
    n = b.size
    sig = np.ones(R) if not random_flow else rng.choice([-1.0, 1.0], size=R)

    def drift(x: np.ndarray, s: np.ndarray) -> np.ndarray:
        """L(t) x for each realisation (rows), with the advection's sign s per realisation."""
        return s[:, None] * (x @ A_adv.T) + x @ (A_str - Kp - Kn).T

    def rk4(x: np.ndarray, s: np.ndarray) -> np.ndarray:
        k1 = drift(x, s); k2 = drift(x + 0.5 * dt * k1, s)  # noqa: E702
        k3 = drift(x + 0.5 * dt * k2, s); k4 = drift(x + dt * k3, s)  # noqa: E702
        return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def flip(s: np.ndarray) -> np.ndarray:
        if not random_flow:
            return s
        return np.where(rng.random(R) < flip_rate * dt, -s, s)

    g = np.zeros((R, n))
    for _ in range(int(round(t_spin / dt))):
        g = rk4(g, sig) + np.sqrt(2 * EPS * dt) * rng.standard_normal(R)[:, None] * b[None, :]
        sig = flip(sig)
    h = np.tile(np.sqrt(2.0) * b, (R, 1))  # the cohort: unit free energy, injected now
    nt = int(round(t_tail / dt)) + 1
    out = {k: np.empty((nt, R)) for k in ("Dp", "Dn", "S", "lp")}
    for i in range(nt):
        out["Dp"][i] = np.einsum("ri,ij,rj->r", g, Kp, g)
        out["Dn"][i] = np.einsum("ri,ij,rj->r", g, Kn, g)
        out["S"][i] = 0.5 * np.einsum("ri,ri->r", h, h)
        out["lp"][i] = np.einsum("ri,ij,rj->r", h, Kp, h)
        g, h = rk4(g, sig), rk4(h, sig)
        sig = flip(sig)
    out["tau"] = np.arange(nt) * dt
    return out


def estimator(tau: np.ndarray, Dp: np.ndarray, Dn: np.ndarray, upto: float = 3.0, bin_w: float = 0.05) -> float:
    """Step 9 on mean losses, binned over bin_w before C is differenced."""
    edges = np.arange(0.0, upto + bin_w / 2, bin_w)
    S = np.array([(Dp + Dn)[np.abs(tau - e) <= bin_w / 2].mean() for e in edges]) / EPS
    C = np.array([Dn[np.abs(tau - e) <= bin_w / 2].mean() for e in edges]) / EPS
    dC = np.gradient(C, edges, edge_order=2)
    return float(-np.log(S[-1]) + np.trapezoid(dC / S, edges))


def main() -> int:
    bad = 0
    for random_flow in (False, True):
        o = run(random_flow)
        tau, R = o["tau"], o["Dp"].shape[1]
        est = estimator(tau, o["Dp"].mean(1), o["Dn"].mean(1))
        batches = np.array_split(np.arange(R), 10)
        eb = [estimator(tau, o["Dp"][:, j].mean(1), o["Dn"][:, j].mean(1)) for j in batches]
        err = np.std(eb, ddof=1) / np.sqrt(len(eb))
        sel = tau <= 3.0 + 1e-12
        coh = float(np.trapezoid(o["lp"][sel].mean(1) / o["S"][sel].mean(1), tau[sel]))
        ok = abs(est - coh) <= 3 * err
        bad += not ok
        name = "random (telegraph) flow" if random_flow else "fixed flow"
        print(f"{'PASS' if ok else 'FAIL'} {name}: <gamma_perp>_0-3 from the tails = {est / 3:.4f} +- {err / 3:.4f}, "
              f"from the cohort = {coh / 3:.4f}; S(0) from the tails = {(o['Dp'][0].mean() + o['Dn'][0].mean()) / EPS:.3f}")
    print(f"toy (n_k 4, n_m 6, eta {ETA}, nu {NU}, c_adv {C_ADV}, adv_m_slope {SLOPE}, s_str {S_STR}); R = 4000 per flow")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
