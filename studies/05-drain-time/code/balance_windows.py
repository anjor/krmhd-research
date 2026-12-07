"""The E_A balance gate's quantity |<inj> - <diss>|/<inj> (h1lib.gate_energy_balance, which leaves out the storage
term dE_A) over windows of a given length, for a forced run's time series and for the tails, with the storage share
dE_A/inj on each; shows whether the gate's value over a window depends on the window's length.
Usage (from the study folder):
    uv run python code/balance_windows.py <window tau_A> <control run folder> [<tail run folder> ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def series(run: Path) -> dict[str, np.ndarray]:
    with np.load(run / f"{run.name}.npz") as z:
        return {k[4:]: z[k] for k in z.files if k.startswith("ts__")}


def windows(ts: dict[str, np.ndarray], L: float, t0: float) -> list[tuple[float, float, float, float]]:
    """(start, |inj - diss|/inj, dE/inj, |inj - diss - dE|/inj) over back-to-back windows of length L from t0."""
    t = ts["t"]
    out = []
    a = t0
    while a + L <= t[-1] + 1e-9:
        i, j = int(np.searchsorted(t, a - 1e-9)), int(np.searchsorted(t, a + L - 1e-9))
        sl = slice(i + 1, j + 1)
        inj, diss = float(ts["acc_inj_A"][sl].sum()), float(ts["acc_loss_A"][sl].sum())
        dE = float(ts["E"][j] - ts["E"][i])
        out.append((a, abs(inj - diss) / inj, dE / inj, abs(inj - diss - dE) / inj))
        a += L
    return out


def main() -> None:
    L, control, tails = float(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
    ts = series(control)
    w = windows(ts, L, float(ts["t"][-1]) - 50.0)
    r = np.array([x[1] for x in w])
    print(f"{control.name}: {len(w)} windows of {L} tau_A in the final 50: |inj - diss|/inj median {np.median(r):.3f}, "
          f"max {r.max():.3f}, {np.mean(r > 0.05):.0%} above 0.05; with dE_A, max {max(x[3] for x in w):.1e}")
    w50 = windows(ts, 50.0, float(ts["t"][-1]) - 50.0)[0]
    print(f"  over the 50 tau_A window: {w50[1]:.3f}")
    for p in tails:
        x = windows(series(p), L, 0.0)[0]
        print(f"{p.name}: |inj - diss|/inj {x[1]:.3f}, dE_A/inj {x[2]:+.3f}, with dE_A {x[3]:.1e}")


if __name__ == "__main__":
    main()
