"""Block statistics of the passive scalar's residence time T_ps (tau_A) on a control's window.

T_ps per block is <W_0>_b / <D_perp,0>_b and <W_0>_b / <inj_g>_b (ratios of block means; W_0 time-weighted, the
loss and injection accumulated exactly per sample interval), and the time-weighted E_A per block. Prints, for 4 and 5
blocks, the block values, their standard error relative to the mean, and the block check (max - min)/mean of
acceptance.yaml (limit 0.20, 4 blocks, read on T_ps = W/D and E_A since the check-in of 6 December), with PASS or FAIL.
Usage: uv run python studies/05-drain-time/code/block_tps.py <run folder> <window tau_A>
"""
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    d, width = Path(sys.argv[1]), float(sys.argv[2])
    with np.load(d / f"{d.name}.npz") as z:
        t, W, dt, EA = z["ts__t"], z["ts__pWm"][:, 0], z["ts__acc_sum_dt"], z["ts__E"]
        loss, inj = z["ts__acc_loss_eta"][:, 0], z["ts__acc_inj_g"]
    a = t[-1] - width
    for nb in (4, 5):
        edges = np.linspace(a, t[-1], nb + 1)
        out = {"W/D": [], "W/inj": [], "E_A": []}
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (t > lo + 1e-9) & (t <= hi + 1e-9)          # intervals closing inside the block
            Wm = np.sum(0.5 * (W[np.where(s)[0] - 1] + W[s]) * dt[s]) / dt[s].sum()
            out["W/D"].append(Wm / (loss[s].sum() / dt[s].sum()))
            out["W/inj"].append(Wm / (inj[s].sum() / dt[s].sum()))
            out["E_A"].append(np.sum(0.5 * (EA[np.where(s)[0] - 1] + EA[s]) * dt[s]) / dt[s].sum())
        for k, v in out.items():
            v = np.array(v)
            print(f"{nb} blocks {k:5s}: {np.round(v, 3).tolist()}  mean {v.mean():.4f}  rel se {v.std(ddof=1) / np.sqrt(nb) / v.mean():.4f}"
                  f"  (max-min)/mean {(v.max() - v.min()) / v.mean():.3f}"
                  + (f"  {'PASS' if (v.max() - v.min()) / v.mean() <= 0.20 else 'FAIL'}" if nb == 4 and k != "W/inj" else ""))


if __name__ == "__main__":
    main()
