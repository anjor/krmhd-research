"""Compare two restart files field by field: the relative 2-norm difference ||a - b|| / ||b|| of zp, zm and g, and
their times and step counts. For the 512^3 M = 2 timing stretch on GANDALF v0.9.2 against the same stretch on v0.8.1
(same driver, config and forcing seeds), the GPU check the code reviewer asked for in round 2
(reviews/2026-12-07-code-reviewer-gandalf-v092-r2.md): the CPU cross-version check cannot see a GPU-only error.
The files are several GB each, so it runs on Modal's CPU function next to the data:
    uv run python paper/phase-velocity-slices/scripts/modal_analysis.py --app gandalf-krmhd-b200-cu13 \\
        --subdir 05-drain-time/timing/compare-v092 -- studies/05-drain-time/code/compare_restarts_modal.py \\
        /results/<new run>/restart.npz /results/<reference run>/restart.npz
Prints one line per field and exits 0; the judgement is in the journal.
"""
from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    a_path, b_path = sys.argv[1], sys.argv[2]
    with np.load(a_path) as a, np.load(b_path) as b:
        n = lambda z: int(z["n"]) if "n" in z.files else -1  # noqa: E731
        print(f"t: {float(a['t']):.12g} against {float(b['t']):.12g}; n: {n(a)} against {n(b)}")
        for k in ("zp", "zm", "g"):
            x, y = np.asarray(a[k]), np.asarray(b[k])
            assert x.shape == y.shape, (k, x.shape, y.shape)
            ny = float(np.linalg.norm(y.ravel()))
            d = float(np.linalg.norm((x - y).ravel())) / max(ny, 1e-300)
            del x, y
            print(f"{k}: relative difference {d:.3e} (||ref|| {ny:.6e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
