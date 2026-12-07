"""Start states for the forcing-off tails at 128^3 and 256^3, written next to the controls' snapshots on the volume.

Each snapshot snap_<k>.npz of a control (zp, zm, g as complex64, and t) whose time lies in [t_min, t_max] is written
as a restart-format file (zp, zm, g as complex128, t, n = 0, and the forcing keys of the run's final restart.npz,
copied in only because the driver's loader reads them; the tails do not keep them), named n<N>_t<TTT>.npz.
Runs on Modal's CPU function next to the data (paper/phase-velocity-slices/scripts/modal_analysis.py), as in
    uv run python paper/phase-velocity-slices/scripts/modal_analysis.py --app gandalf-krmhd-b200-cu13 \\
        --subdir 05-drain-time/tail-states-n256 -- studies/05-drain-time/code/tail_states_modal.py \\
        /results/05-drain-time/control-s0-n256/<raw run folder> /results/05-drain-time/tail-states-n256 256 45 90
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def main() -> int:
    src, out, N, t_min, t_max = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    out.mkdir(parents=True, exist_ok=True)
    with np.load(src / "restart.npz") as r:
        keys = dict(key_A=r["key_A"], key_g=r["key_g"])
    done = 0
    for f in sorted(src.glob("snap_*.npz")):
        with np.load(f) as z:
            t = float(z["t"])
            if not (t_min - 1e-6 <= t <= t_max + 1e-6):
                continue
            name = out / f"n{N}_t{round(t):03d}.npz"
            np.savez(name, zp=z["zp"].astype(complex), zm=z["zm"].astype(complex), g=z["g"].astype(complex),
                     t=np.asarray(t), n=np.asarray(0), **keys)
            w0 = float(np.sum(np.abs(z["g"][..., 0]) ** 2))
        print(f"{f.name} -> {name.name}: t = {t:.4f}, sum |g_0|^2 = {w0:.6e} (unnormalised)", flush=True)
        done += 1
    print(f"{done} start states in {out}", flush=True)
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
