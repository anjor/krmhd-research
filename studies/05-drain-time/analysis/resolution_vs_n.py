#!/usr/bin/env python
"""Where the perpendicular dissipation sits relative to the grid, in the four beta_i = 0.3 runs (64^3 to 256^3).

GANDALF damps each Fourier amplitude at the rate eta (k_perp/k_max)^(2r), with k_max^2 = 2 [(N - 1)//3 k_1]^2, so the
energy dissipation spectrum is D(k) = 2 eta (k/k_max)^(2r) E(k).  With eta fixed at 300 the damping at the grid scale
is the same at every N, while the nonlinear rate there grows with N.  For each run this prints, from the time-averaged
k_perp shell spectra over the final 50 tau_A (units v_A = L = 1, k_1 = 2 pi):
  - k_d/k_edge: the energy-weighted mean k_perp of D(k) for E_A and for W summed over 2 <= m <= 16, relative to the
    axis edge of the 2/3 box, k_edge = (N - 1)//3 k_1;
  - k_pk/k_edge: the shell where D(k) peaks;
  - the share of E_A and of W(2..16) in shells within 10% of k_edge or beyond it;
  - the spectral slope of E_A between 3 k_1 and 0.3 k_edge;
  - the compensated spectrum k^(5/3) E_A at 0.5, 0.7 and 0.9 k_edge relative to its mean over 3-8 k_1.
Shells are integer k_perp/k_1 bins (h1lib sampler); each is placed at its integer k_perp.  Reads
paper/phase-velocity-slices/data/<run>/<run>.npz and .json; writes studies/05-drain-time/analysis/resolution_vs_n.json.

Usage, from the repository root: uv run python studies/05-drain-time/analysis/resolution_vs_n.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "paper" / "phase-velocity-slices" / "data"
RUNS = {64: "P1_forced-beta0p3-m64_20261018_144656", 96: "P1_forced-beta0p3-n96_20261019_200712",
        128: "P1_forced-beta0p3-n128_20261018_184515", 256: "P1_forced-beta0p3-n256_20261031_115113"}


def tavg(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Trapezoidal time average over the sample times (leading axis of x)."""
    w = np.zeros_like(t)
    d = np.diff(t)
    w[:-1] += d / 2
    w[1:] += d / 2
    return np.tensordot(w, x, axes=(0, 0)) / w.sum()


def one(N: int) -> dict:
    run = RUNS[N]
    st = json.load(open(DATA / run / f"{run}.json"))["config"]["stepper"]
    eta, r = float(st["eta"]), int(st["hyper_r"])
    with np.load(DATA / run / f"{run}.npz") as z:
        t = z["ts__t"]
        keep = t >= t[-1] - 50.0
        EA = tavg(t[keep], z["ts__EAk"][keep])
        W = tavg(t[keep], z["ts__Wmk"][keep][:, :, 2:17].sum(-1))
    n = np.arange(len(EA), dtype=float)
    n_edge = (N - 1) // 3
    rate = 2 * eta * (n ** 2 / (2.0 * n_edge ** 2)) ** r
    out = dict(N=N, n_edge=n_edge)
    for name, E in (("EA", EA), ("W", W)):
        D = rate * E
        out[f"kd_{name}"] = float((n * D).sum() / D.sum() / n_edge)
        out[f"kpk_{name}"] = float(n[np.argmax(D)] / n_edge)
        out[f"edge_share_{name}"] = float(E[n >= 0.9 * n_edge].sum() / E.sum())
    sel = (n >= 3) & (n <= 0.3 * n_edge)
    out["slope_EA"] = float(np.polyfit(np.log(n[sel]), np.log(EA[sel]), 1)[0]) if sel.sum() >= 3 else float("nan")
    comp = n ** (5 / 3) * EA
    ref = comp[(n >= 3) & (n <= 8)].mean()
    for f in (0.5, 0.7, 0.9):
        out[f"comp_{f}"] = float(comp[int(round(f * n_edge))] / ref)
    return out


def main() -> None:
    rows = [one(N) for N in RUNS]
    print("  N  k_edge/k1  kd_EA  kpk_EA  kd_W  kpk_W  edge_EA   edge_W   slope  comp0.5 comp0.7 comp0.9")
    for o in rows:
        print(f"{o['N']:4d} {o['n_edge']:6d}   {o['kd_EA']:6.3f} {o['kpk_EA']:6.3f} {o['kd_W']:6.3f} {o['kpk_W']:6.3f} "
              f"{o['edge_share_EA']:.2e} {o['edge_share_W']:.2e} {o['slope_EA']:6.2f} {o['comp_0.5']:7.3f} "
              f"{o['comp_0.7']:7.3f} {o['comp_0.9']:7.3f}")
    (Path(__file__).with_suffix(".json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
