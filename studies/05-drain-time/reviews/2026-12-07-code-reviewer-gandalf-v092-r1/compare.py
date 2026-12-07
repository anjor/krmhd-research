"""Relative 2-norm differences of the end fields of step_compare.py runs, against v0.8.1's default run."""
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
ref = np.load(d / "old_default.npz")
for f in sorted(d.glob("new_*.npz")):
    z = np.load(f)
    row = []
    for k in ("zp", "zm", "g"):
        row.append(f"{k} {np.linalg.norm(z[k] - ref[k]) / np.linalg.norm(ref[k]):.1e}")
    # Hermitian check on g at kx = 0 plane: g(-ky,-kz) = conj g(ky,kz); k = 0 mode real
    g = z["g"]
    k0 = np.max(np.abs(g[0, 0, 0, :].imag))
    gx0 = g[:, :, 0, :]
    flip = np.conj(np.roll(gx0[::-1, ::-1, :], shift=(1, 1), axis=(0, 1)))
    herm = np.linalg.norm(gx0 - flip) / np.linalg.norm(gx0)
    print(f"{f.stem} vs old_default: " + ", ".join(row) + f"; max|Im g(k=0)| {k0:.1e}; kx=0 Hermitian defect {herm:.1e}")
