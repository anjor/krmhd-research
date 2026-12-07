#!/usr/bin/env python
"""Local slope of the uniform-sink model spectrum with a spread of field-aligned wavenumbers (section 4.1, eq.
Wspread; third referee read, 2026-12-07, item 18).

For one field-aligned wavenumber kappa the model spectrum (paper eq. Wmodel) is
    W(m) = eps/(s kappa sqrt(2m)) exp[-sqrt(2m)/(s kappa T)],
whose local slope d ln W/d ln m = -(1 + sqrt(m/m_*))/2 passes through -1 at m = m_* = (s kappa T)^2/2.  With a
distribution P(kappa) of field-aligned wavenumbers (eq. Wspread) the spectrum is the P-weighted sum of these.  Writing
x = sqrt(m/m_*) with m_* = (s kappa_1 T)^2/2 evaluated at the mean kappa_1 of P,
    W ∝ (1/x) sum_kappa P(kappa) (kappa_1/kappa) exp(-x kappa_1/kappa),
so the slope as a function of m/m_* depends only on the shape of P(kappa/kappa_1), not on s or T.  Free energy at
kappa = 0 does not phase mix and contributes nothing at m > 0.

P(kappa) is the measured field-aligned spectrum of the injected pattern (fresh realisations of the density forcing
traced along the field lines), averaged over the snapshots of a run, exactly as h1_pilot.py builds it
(mean over fieldlines_snap_*.npz of F__E_par on the grid kappa_par).  The script prints, for the runs at beta_i = 1,
64^3 (M = 32 and 64), kappa_1, the range of m/m_* over which |slope + 1| <= 0.15 and its width as a factor in m,
and the slope at m = m_*, 4 m_* and 16 m_*; for comparison, the single-kappa values.

Reads data/<run>/fieldlines_snap_*.npz (kappa_par, F__E_par; git-ignored).  Writes nothing.

Usage (from the repository root):
    uv run python paper/phase-velocity-slices/analysis/h1_slope_spread.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import p1lib as P  # noqa: E402

RUNS = {
    "beta_i = 1, 64^3, M = 32": "P1_forced-beta1_20261015_122613",
    "beta_i = 1, 64^3, M = 64": "P1_forced-beta1-m64_20261018_144645",
}
TOL = 0.15
K1 = 2.0 * math.pi                     # k_1 = 2 pi / L with L = 1


def traced_P(run_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Field-aligned wavenumbers kappa >= 0 (units of k_1) and the snapshot-mean spectrum P(kappa) of the injected
    pattern along the traced lines, normalised to unit sum (as h1_pilot.py)."""
    zs = [np.load(f) for f in sorted((P.DATA / run_id).glob("fieldlines_snap_*.npz"))]
    if not zs:
        raise SystemExit(f"no field-line snapshots for {run_id}")
    kap = np.asarray(zs[0]["kappa_par"], dtype=float) / K1
    PF = np.mean([z["F__E_par"] for z in zs], axis=0)
    return kap, PF / PF.sum()


def local_slope(kap: np.ndarray, Pk: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, float]:
    """d ln W/d ln m of eq. Wspread at m/m_* = r, with m_* at the mean kappa_1 of P; returns the slope and kappa_1."""
    k1 = float(np.sum(kap * Pk))
    keep = kap > 0
    q = kap[keep] / k1                                   # kappa/kappa_1
    w = Pk[keep] / q
    x = np.sqrt(r)[:, None]
    lnW = -np.log(x[:, 0]) + np.log(np.sum(w[None, :] * np.exp(-x / q[None, :]), axis=1))
    return np.gradient(lnW, np.log(r)), k1


def band(r: np.ndarray, slope: np.ndarray) -> tuple[float, float]:
    """The contiguous range of r around the crossing of -1 on which |slope + 1| <= TOL."""
    i0 = int(np.argmin(np.abs(slope + 1.0)))
    ok = np.abs(slope + 1.0) <= TOL
    lo = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = i0
    while hi < len(r) - 1 and ok[hi + 1]:
        hi += 1
    return float(r[lo]), float(r[hi])


def main() -> int:
    r = np.logspace(-3, 3, 6001)
    single = -0.5 * (1.0 + np.sqrt(r))
    lo, hi = band(r, single)
    print(f"single kappa: |slope + 1| <= {TOL} for {lo:.3f} <= m/m_* <= {hi:.3f}, a factor {hi / lo:.2f} in m; "
          f"slope at 1, 4, 16 m_*: -1.00, -1.50, -2.50")
    for label, rid in RUNS.items():
        kap, Pk = traced_P(rid)
        s, k1 = local_slope(kap, Pk, r)
        lo, hi = band(r, s)
        at = {f: float(np.interp(np.log(f), np.log(r), s)) for f in (1.0, 4.0, 16.0)}
        print(f"{label} ({rid}): kappa_1 = {k1:.3f} k_1; |slope + 1| <= {TOL} for {lo:.3f} <= m/m_* <= {hi:.3f}, "
              f"a factor {hi / lo:.2f} in m; slope at 1, 4, 16 m_*: "
              + ", ".join(f"{v:.2f}" for v in at.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
