"""Reviewer, round 2: Hermitian symmetry of the k_x = 0 plane and a real k = 0 mode, in the final z+, g of the check's
v0.9.2 m64 runs (plain, in-place, chunked FFT). Usage: reality_m64.py <check scratch folder>"""
import sys
from pathlib import Path
import numpy as np
tmp = Path(sys.argv[1])
for run in ("new_m64", "new_m64-in-place", "new_m64-fft-chunk"):
    d = next(x for x in (tmp / run).iterdir() if x.is_dir())
    with np.load(d / "restart.npz") as z:
        for k in ("zp", "g"):
            a = np.asarray(z[k])
            p = a[:, :, 0]                                   # k_x = 0 plane, axes (k_z, k_y, ...)
            mirror = np.conj(np.roll(p[::-1, ::-1], 1, axis=(0, 1)))
            herm = np.linalg.norm(p - mirror) / max(np.linalg.norm(p), 1e-300)
            print(run, k, a.shape, "k=0 |Im|max", float(np.max(np.abs(np.imag(a[0, 0, 0])))), "kx=0 Hermitian rel", f"{herm:.1e}")
