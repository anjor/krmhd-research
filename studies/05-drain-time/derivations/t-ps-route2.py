#!/usr/bin/env python
"""Route 2 for T_ps (derivations/t-ps.md, step 5): W_0 from the sampled k_perp-shell spectrum over eps_g.

No P1 code. W_0 is the trapezoidal time average over the final --width tau_A of the shell spectrum of g_0 summed over
shells (ts__Wmk[:, :, 0]); eps_g is the accumulated injection into g_0 (ts__acc_inj_g) over the same samples divided by
the elapsed time. In a steady state with one sink, T_ps = W_0/eps_g.
Usage, from the repository root: uv run python studies/05-drain-time/derivations/t-ps-route2.py <run folder> ... --width 75
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def one(folder: Path, width: float) -> tuple[str, float, float, float]:
    run = folder.name
    with np.load(folder / f"{run}.npz") as z:
        t, Wk, inj = z["ts__t"], z["ts__Wmk"][:, :, 0].sum(1), z["ts__acc_inj_g"]
    i0 = int(np.argmax(t >= t[-1] - width))
    tt, w = t[i0:], Wk[i0:]
    W0 = float(np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(tt)) / (tt[-1] - tt[0]))
    eps = float(inj[i0 + 1:].sum() / (tt[-1] - tt[0]))
    return run, tt[0], W0 / eps, W0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--width", type=float, default=75.0)
    a = ap.parse_args()
    print("route 2   run                                         from      T_ps     W0")
    for r in a.runs:
        run, t0, T, W0 = one(Path(r), a.width)
        print(f"route 2   {run:42s} {t0:7.2f} {T:8.4f} {W0:8.4f}")


if __name__ == "__main__":
    main()
