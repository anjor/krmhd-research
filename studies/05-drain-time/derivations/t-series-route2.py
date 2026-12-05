#!/usr/bin/env python
"""Route 2 for T(N) and m_*(N) at beta_i = 0.3 (derivations/t-series.md), from the k_perp-shell spectra.

Shares no code with t-series-check.py or with P1's analysis. The perpendicular sink of each moment is rebuilt from
the sampled free-energy spectrum W_m(k_perp) in integer shells (array ts__Wmk) and GANDALF's dissipation law: each
Fourier amplitude decays as exp[-eta (k_perp/k_max)^(2r) t], so the energy of moment m is lost at the rate
D_perp(m) = 2 eta sum_k (k_perp/k_max)^(2r) W_m(k), with k_max^2 = 2 [(N - 1)//3 k_1]^2 (the 2/3-rule corner used by
GANDALF). Each shell n is put at k_perp = n k_1. W(m) is the sum of the same spectrum over shells. Time averages are
trapezoidal in the sample times over the final 50 tau_A. 1/T is the median of D_perp/W over 2 <= m <= 16,
tau_nl = 1/(<k_perp,out> <u_out>), and m_* = ell^2/2 from an unweighted least-squares line of ln[W sqrt(2m)] against
sqrt(2m) over 2 <= m <= 32, solved here from the normal equations.

Usage, from the repository root: uv run python studies/05-drain-time/derivations/t-series-route2.py
Prints one row per run in the same format as t-series-check.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "paper" / "phase-velocity-slices" / "data"
RUNS = {64: "P1_forced-beta0p3-m64_20261018_144656", 96: "P1_forced-beta0p3-n96_20261019_200712",
        128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113"}


def tavg(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Trapezoidal time average of samples x (leading axis time) over the sample times t."""
    w = np.zeros_like(t)
    d = np.diff(t)
    w[:-1] += d / 2
    w[1:] += d / 2
    return np.tensordot(w, x, axes=(0, 0)) / w.sum()


def line_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of y against x, from the normal equations."""
    xm, ym = x.mean(), y.mean()
    return float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))


def one(N: int) -> tuple[float, float, float, float]:
    run = RUNS[N]
    meta = json.load(open(DATA / run / f"{run}.json"))
    eta = float(meta["config"]["stepper"]["eta"])
    r = int(meta["config"]["stepper"]["hyper_r"])
    L = float(meta["config"]["box"]["L"])
    k1 = 2 * np.pi / L
    with np.load(DATA / run / f"{run}.npz") as z:
        t, Wmk = z["ts__t"], z["ts__Wmk"]                 # Wmk: [samples, shells, moments]
        kout, uout = z["ts__kperp_out"], z["ts__u_out"]
    keep = t >= t[-1] - 50.0
    t, Wmk, kout, uout = t[keep], Wmk[keep], kout[keep], uout[keep]
    kmax2 = 2.0 * (((N - 1) // 3) * k1) ** 2
    kn = np.arange(Wmk.shape[1]) * k1
    rate = 2.0 * eta * (kn ** 2 / kmax2) ** r            # energy loss rate of shell n
    Wk = tavg(t, Wmk)                                     # [shells, moments]
    W = Wk.sum(0)
    D = (rate[:, None] * Wk).sum(0)
    m = np.arange(len(W))
    sel = (m >= 2) & (m <= 16)
    T = 1.0 / float(np.median(D[sel] / W[sel]))
    tau_nl = 1.0 / float(tavg(t, kout) * tavg(t, uout))
    fit = (m >= 2) & (m <= 32)
    x = np.sqrt(2.0 * m[fit])
    ell = -1.0 / line_slope(x, np.log(W[fit] * x))
    return T, tau_nl, T / tau_nl, ell ** 2 / 2


def main() -> None:
    print("route 2   N    T        tau_nl   c_T      m_*")
    for N in RUNS:
        T, tau, c, ms = one(N)
        print(f"route 2 {N:4d} {T:8.4f} {tau:8.5f} {c:8.3f} {ms:8.2f}")


if __name__ == "__main__":
    main()
