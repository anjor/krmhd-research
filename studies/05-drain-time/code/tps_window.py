"""The passive scalar's residence time T_ps = <W_0>/<D_perp,0> (tau_A) over a chosen window of its forced run, with the
standard error of its block values (claim C1's definition; code/block_tps.py does the same on a control's final window).

Used to normalise each half of the 64^3 scalar's 20 forcing-off tails by the T_ps of the forced window its start states
come from (referee on C3's update of 8 December (2), point 1).
<W_0> is time-weighted over the samples whose interval closes inside the window; <D_perp,0> is the loss accumulated
exactly over the same intervals divided by their total time. Each block's T_ps is the same ratio over its own part.
Usage: uv run python studies/05-drain-time/code/tps_window.py <run folder> <t0> <t1> [<blocks>, default 5]
"""
import sys
from pathlib import Path

import numpy as np


def tps(t: np.ndarray, W: np.ndarray, dt: np.ndarray, loss: np.ndarray, lo: float, hi: float) -> float:
    """<W_0>/<D_perp,0> over the sample intervals that close in (lo, hi]."""
    s = (t > lo + 1e-9) & (t <= hi + 1e-9)
    return float(np.sum(W[s] * dt[s]) / np.sum(loss[s]))


def main() -> None:
    d, t0, t1 = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    nb = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    with np.load(d / f"{d.name}.npz") as z:
        t, W, dt, loss = z["ts__t"], z["ts__pWm"][:, 0], z["ts__acc_sum_dt"], z["ts__acc_loss_eta"][:, 0]
    T = tps(t, W, dt, loss, t0, t1)
    edges = np.linspace(t0, t1, nb + 1)
    b = np.array([tps(t, W, dt, loss, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])])
    se = float(b.std(ddof=1) / np.sqrt(nb))
    print(f"{d.name}: t = {t0:g}-{t1:g}: T_ps = {T:.4f} +- {se:.4f} ({nb} blocks: {', '.join(f'{x:.3f}' for x in b)})")


if __name__ == "__main__":
    main()
