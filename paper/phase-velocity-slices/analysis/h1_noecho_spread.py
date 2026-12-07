#!/usr/bin/env python
"""Snapshot spread of the headline no-echo ratio (third referee read, round 2, its condition).

For each run of h1_noecho.py, the paired ratio R(m) = sum_s Pi(m; t_s) / (s c_m sum_s kappa_1(m; t_s) W(m; t_s)),
over the snapshot times t_s at which kappa_1(m) is traced, is divided by the uniform-sink model's ratio (the
model's own flux over its phase-mixing flux, from h1_analysis.json).  A return flux from high to low m would make
this ratio fall as m grows.  We give, from a delete-one-snapshot jackknife:
  - the ratio at m = 8 and at m = M/2 with its standard error;
  - the change of the ratio from m = 8 to m = M/2, D = R(M/2)/R_model(M/2) - R(8)/R_model(8), with its error;
  - the least-squares slope of R/R_model against m over 8 <= m <= M/2, per 10 moments, with its error.
The jackknife over snapshots treats snapshots 5-50 tau_A apart as independent; the free energy's correlation time
is a few tau_A (data/h1_s0.json gives 4.8 tau_A for the passive scalar), so the errors are if anything small.

Reads what h1_noecho.py reads.  Writes data/h1_noecho_spread.json and prints one line per run.
Usage (from the repository root):
    uv run python paper/phase-velocity-slices/analysis/h1_noecho_spread.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

import h1_noecho as NE  # noqa: E402

P = NE.P


def per_run(label: str) -> dict:
    """Jackknife statistics of the paired ratio over the uniform-sink model's ratio for one run."""
    rid = NE.RUNS[label]
    an = json.load(open(P.DATA / rid / "h1_analysis.json"))
    cfg = json.load(open(P.DATA / rid / f"{rid}.json"))["config"]
    M = int(cfg["velocity"]["M"])
    s = np.sqrt(P.parse_number(cfg["velocity"]["beta_i"]))
    model = np.array(an["no_echo"]["model_Pi_over_noecho"], dtype=float)
    c_m = np.array(an["no_echo"]["coefficient_c_m"], dtype=float)
    with np.load(P.DATA / rid / f"{rid}.npz") as z:
        t, Pi_t, W_t = z["ts__t"], z["ts__Pi_fa"], z["ts__pWm"]
    snaps = [np.load(f) for f in sorted((P.DATA / rid).glob("fieldlines_snap_*.npz"))]
    idx = [int(np.argmin(np.abs(t - float(z["t"])))) for z in snaps]
    nums = np.array([Pi_t[i] for i in idx])
    dens = np.array([s * c_m * z["kappa1_m_par"][:-1] * W_t[i][:-1] for i, z in zip(idx, snaps)])
    m = np.arange(M)
    sel = (m >= 8) & (m <= M // 2)

    def stats(keep: np.ndarray) -> np.ndarray:
        r = nums[keep].sum(0) / dens[keep].sum(0) / model
        slope = np.polyfit(m[sel], r[sel], 1)[0] * 10.0
        return np.array([r[8], r[M // 2], r[M // 2] - r[8], slope])

    n = len(snaps)
    full = stats(np.ones(n, bool))
    jk = np.array([stats(np.arange(n) != k) for k in range(n)])
    se = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
    return dict(label=label, run_id=rid, N=int(cfg["box"]["N"]), M=M, beta=float(s * s), n_snapshots=n,
                r8=float(full[0]), r8_se=float(se[0]), rtop=float(full[1]), rtop_se=float(se[1]),
                change=float(full[2]), change_se=float(se[2]), slope10=float(full[3]), slope10_se=float(se[3]))


def main() -> int:
    out = {}
    for label in NE.RUNS:
        try:
            d = per_run(label)
        except FileNotFoundError as e:
            print(f"{label}: missing {e}")
            continue
        out[label] = d
        print(f"{label:9s} N={d['N']:3d} M={d['M']:3d} beta={d['beta']:.3g} snaps={d['n_snapshots']:2d}  "
              f"R/Rmod m=8 {d['r8']:.3f}+-{d['r8_se']:.3f}  m=M/2 {d['rtop']:.3f}+-{d['rtop_se']:.3f}  "
              f"change {d['change']:+.3f}+-{d['change_se']:.3f}  slope/10m {d['slope10']:+.4f}+-{d['slope10_se']:.4f}")
    (P.DATA / "h1_noecho_spread.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
