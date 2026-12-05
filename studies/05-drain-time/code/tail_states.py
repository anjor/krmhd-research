"""Start states for the 64^3 forcing-off tails: restart-format files from P1's s = 0 run (P1_forced-s0dt_20261126_195653).

Snapshots at t = 20, 40, 60, 80 tau_A (snap_003, 007, 011, 015; complex64) and the final restart (t = 103) are written
as complex128 files with the fields zp, zm (Elsasser potentials), g (Hermite moments 0..2) and t. The forcing PRNG keys
of the final restart are copied in only because the driver's loader reads them; the tails do not keep them.
Writes studies/05-drain-time/data/tail_states/n64_t<TTT>.npz (git-ignored).
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "paper/phase-velocity-slices/data/P1_forced-s0dt_20261126_195653"
OUT = ROOT / "studies/05-drain-time/data/tail_states"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rst = np.load(SRC / "restart.npz")
    for k in (3, 7, 11, 15):
        z = np.load(SRC / f"snap_{k:03d}.npz")
        t = float(z["t"])
        np.savez(OUT / f"n64_t{round(t):03d}.npz", zp=z["zp"].astype(complex), zm=z["zm"].astype(complex),
                 g=z["g"].astype(complex), t=np.asarray(t), n=np.asarray(0), key_A=rst["key_A"], key_g=rst["key_g"])
        print(f"n64_t{round(t):03d}.npz  t = {t:.3f}  W0 = {np.sum(np.abs(z['g'][..., 0]) ** 2):.4e} (unnormalised)")
    np.savez(OUT / "n64_t103.npz", **{k: rst[k] for k in rst.files})
    print(f"n64_t103.npz  t = {float(rst['t']):.3f}")


if __name__ == "__main__":
    main()
