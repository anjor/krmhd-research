#!/usr/bin/env python
"""How the fit range of the beta_i = 0.3 point moves the exponent of m_* against beta_i (section 5.4, third referee
read, 2026-12-07, item 22).

The break m_* = ell_*^2/2 of the Hermite spectrum is measured at chi ~ 0.95 and 64^3 for beta_i = 0.05, 0.1 and 0.3
(table tab:mstar, figure fig:mstar a).  ell_* is the decay length of W(m) sqrt(2m) ~ exp(-sqrt(2m)/ell_*) (paper eq.
Wmodel) fitted over the window set by each run's own decay (h1lib.fit_decay_window), and the weighted power law
m_* ~ beta_i^a is fitted to the three points in ln m_*, with sigma(ln m_*) from the four block fits
(h1_mstar_scan.power_law).  At beta_i = 0.3 the point comes from the run at M = 192.

This script
  1. reads the three points, their block errors and the published fit from data/h1_mstar_scan.json;
  2. recomputes, from the window-averaged W(m)/eps of the beta_i = 0.3, M = 192 run (h1_compare_m.averages over its
     accepted window, as h1_run_numbers.numbers does), m_* fitted over 2 <= m <= m_hi for m_hi = 16, 32, 64 and 96,
     the fit ranges of .loop/results/numbers2-20261126.md (its line on the M = 192 run);
  3. refits the weighted power law with the value over 2 <= m <= 32 in place of the window value at beta_i = 0.3,
     with the same relative error, and prints both exponents, their standard errors and chi^2.
chi^2 has n - 2 = 1 degree of freedom for three points, so sqrt(chi^2) is the rms scatter of the points about the
power law in units of their block errors.

Reads data/h1_mstar_scan.json and the run directory data/P1_forced-beta0p3-m192_20261110_110132/ (git-ignored).
Writes nothing.

Usage (from the repository root):
    uv run python paper/phase-velocity-slices/analysis/h1_beta_exponent_range.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import p1lib as P  # noqa: E402
import h1lib as H  # noqa: E402
from h1_compare_m import averages  # noqa: E402
from h1_mstar_scan import power_law  # noqa: E402

RUN_M192 = "P1_forced-beta0p3-m192_20261110_110132"
FIT_TOPS = (16, 32, 64, 96)
SWAP_TOP = 32


def m_star_over(W_over_eps: np.ndarray, m_hi: int) -> float:
    """m_* = ell_*^2/2 with ell_* fitted to W(m) sqrt(2m) ~ exp(-sqrt(2m)/ell_*) over 2 <= m <= m_hi (dimensionless)."""
    return H.fit_decay(W_over_eps, 2, m_hi) ** 2 / 2.0


def main() -> int:
    scan = json.load(open(P.DATA / "h1_mstar_scan.json"))
    pts = sorted(scan["beta_scan"], key=lambda p: p["beta"])
    beta = [p["beta"] for p in pts]
    mstar = [p["m_star_win"] for p in pts]
    sig = [p["m_star_win_sigma"] for p in pts]
    i03 = next(i for i, p in enumerate(pts) if abs(p["beta"] - 0.3) < 1e-9)
    if pts[i03]["run_id"] != RUN_M192:
        raise SystemExit(f"beta_i = 0.3 point is {pts[i03]['run_id']}, expected {RUN_M192}")

    print("beta-scan points (data/h1_mstar_scan.json, window fit):")
    for b, m, s, p in zip(beta, mstar, sig, pts):
        print(f"  beta_i = {b:<5} M = {p['M']:<4} m_* = {m:.2f} +- {s:.2f} (window 2..{p['fit_m_max']})")
    f0 = power_law(beta, mstar, sig)
    pub = scan["fit_beta"]
    print(f"published fit: exponent {pub['exponent']:.4f} +- {pub['exponent_se']:.4f}, chi^2 {pub['chi2']:.3f}, "
          f"{pub['n']} points ({pub['n'] - 2} degree of freedom)")
    print(f"refit here:    exponent {f0['exponent']:.4f} +- {f0['exponent_se']:.4f}, chi^2 {f0['chi2']:.3f}; "
          f"rms scatter / block error = sqrt(chi^2/dof) = {math.sqrt(f0['chi2'] / (f0['n'] - 2)):.2f}")

    acc = P.load_config("h1_acceptance.yaml")
    av = averages(RUN_M192, acc)
    W = np.array(av["W_over_eps"], dtype=float)
    tops = {m_hi: m_star_over(W, m_hi) for m_hi in FIT_TOPS}
    print(f"beta_i = 0.3, M = 192, window {av['window']}: m_* over 2 <= m <= m_hi:")
    print("  " + ", ".join(f"2..{k}: {v:.1f}" for k, v in tops.items()))

    alt = list(mstar)
    alt_sig = list(sig)
    alt[i03] = tops[SWAP_TOP]
    alt_sig[i03] = sig[i03] * alt[i03] / mstar[i03]          # same relative error
    f1 = power_law(beta, alt, alt_sig)
    print(f"with m_* = {alt[i03]:.1f} (fit over 2..{SWAP_TOP}) at beta_i = 0.3: exponent {f1['exponent']:.4f} "
          f"+- {f1['exponent_se']:.4f}, chi^2 {f1['chi2']:.3f}")
    print(f"shift of the exponent: {f1['exponent'] - f0['exponent']:+.4f}")
    print(f"model exponent (data/h1_mstar_scan.json fit_beta_model): {scan['fit_beta_model']['exponent']:.4f} "
          f"+- {scan['fit_beta_model']['exponent_se']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
