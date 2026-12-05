#!/usr/bin/env python
"""Route 1 for T_ps, the residence time of the passive-scalar control (derivations/t-ps.md), with P1's helpers.

For each run folder given: T_ps = W_0/D_perp,0 over the final --width tau_A (W_0 the time-weighted mean of p_0<g_0^2>,
D_perp,0 the accumulated exact hyper-diffusive loss of g_0 per unit time), its four-block standard error, and checks:
  step 2: g_1 and g_2 hold less than 1e-5 of the free energy;
  step 3: the free-energy budget of g_0 closes over the window, eps_g = D_perp,0 + D_nu,0 + dW_0/dt, to 1% of eps_g;
  step 5: |T_ps eps_g/W_0 - 1| below 5% (the steady-state budget);
  P1:     with --expect, T_ps reproduces a recorded value to 0.5% (P1's 64^3 control: 2.0434 at --width 100).
Prints PASS or FAIL per check and exits 1 on any FAIL.

Usage, from the repository root:
  uv run python studies/05-drain-time/derivations/t-ps-check.py <run folder> [<run folder> ...] --width 75
  uv run python studies/05-drain-time/derivations/t-ps-check.py paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653 --width 100 --expect 2.0434
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "paper" / "phase-velocity-slices" / "scripts"))
import p1lib as P  # noqa: E402,F401  (first: float64 JAX)
import h1lib as H  # noqa: E402

fails = 0


def check(name: str, ok: bool, detail: str) -> None:
    global fails
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    fails += 0 if ok else 1


def measure(folder: Path, width: float) -> dict:
    run = folder.name
    with np.load(folder / f"{run}.npz") as z:
        ts = {k[4:]: z[k] for k in z.files if k.startswith("ts__")}
    t, dts = ts["t"], ts["acc_sum_dt"]
    first = int(np.where(H.window_slice(t, width))[0][0])
    sel = np.zeros(len(t), dtype=bool)
    sel[first + 1:] = True
    Tw = float(dts[sel].sum())
    W = H.time_average(ts["pWm"], dts, first)
    Dp = ts["acc_loss_eta"][sel].sum(0) / Tw
    Dn = ts["acc_loss_nu"][sel].sum(0) / Tw
    eps = float(ts["acc_inj_g"][sel].sum() / Tw)
    dW0 = float((ts["pWm"][-1, 0] - ts["pWm"][first, 0]) / Tw)
    b = H.block_averages(t, dts, first, 4, dict(W=ts["pWm"]), dict(D_perp=ts["acc_loss_eta"]))
    Tb = b["W"][:, 0] / b["D_perp"][:, 0]
    return dict(run=run, window=(float(t[first]), float(t[-1])), W0=float(W[0]), Dp0=float(Dp[0]), Dn0=float(Dn[0]),
                eps=eps, dW0=dW0, T_ps=float(W[0] / Dp[0]), T_ps_se=float(Tb.std(ddof=1) / 2.0),
                hi_share=float(W[1:].sum() / W.sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--width", type=float, default=75.0)
    ap.add_argument("--expect", type=float, default=None)
    a = ap.parse_args()
    print("route 1   run                                         window        T_ps     se      W0/eps")
    rows = [measure(Path(r), a.width) for r in a.runs]
    for r in rows:
        print(f"route 1   {r['run']:42s} {r['window'][0]:6.2f}-{r['window'][1]:6.2f} {r['T_ps']:8.4f} {r['T_ps_se']:7.4f} "
              f"{r['W0'] / r['eps']:8.4f}")
    for r in rows:
        check(f"step 2 at {r['run']}", r["hi_share"] < 1e-5, f"share of g_1, g_2 {r['hi_share']:.1e}")
        res = (r["eps"] - r["Dp0"] - r["Dn0"] - r["dW0"]) / r["eps"]
        check(f"step 3 budget at {r['run']}", abs(res) < 0.01, f"residual {res:+.2e} of eps_g")
        q = r["T_ps"] * r["eps"] / r["W0"] - 1
        check(f"step 5 steady budget at {r['run']}", abs(q) < 0.05, f"T_ps eps/W_0 - 1 = {q:+.3e}")
        if a.expect is not None:
            check(f"P1 record at {r['run']}", abs(r["T_ps"] / a.expect - 1) < 5e-3, f"{r['T_ps']:.4f} vs {a.expect}")
    print("PASS" if fails == 0 else f"FAIL ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
