"""The 64^3 scalar's split between the two halves of its forced run, and what it does to the bound on r_dir at M = 64
(referee on C3's update of 8 December (2), points 1 and 2).

Reads tail_sink.json (code/tail_sink.py, route A') for the scalar's first ten tails (start states t = 10-55) and its
last ten (t = 60-103), each normalised by its own half's T_ps (code/tps_window.py) and both by the pooled T_ps, and
stail_sink.json (code/stail_sink.py) for the 20 M = 64 streaming tails. Prints:
  * the scalar's split, Delta_sc = <gamma_sc>(first) - <gamma_sc>(second), with its error, on each half's T_ps (the two
    T_ps independent, errors in quadrature) and on the pooled T_ps (its error common to both halves and taken out);
  * the Birge ratio B = |Delta_sc|/err of each, the scalar's error scaled by max(1, B), and the resulting r_dir error,
    95% interval and bound on |r_dir - 1| (t at the streaming side's blocks - 1 degrees of freedom), as was done for
    the M = 192 split;
  * the power: the probability that the 95% interval excludes 1 if the true r_dir were 0.90 or 0.93, with the error as
    measured and as scaled (normal sampling of r_dir about its true value with the stated error).
Usage: uv run python studies/05-drain-time/code/scalar_split.py <scalar first-half dir> <scalar second-half dir>
       <scalar first-half pooled dir> <scalar second-half pooled dir> <streaming stail_sink dir> [--blocks-dof K]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import norm
from scipy.stats import t as student_t

A = 3.0   # tau_A: ages 0..A


def g(d: Path) -> tuple[float, float, dict]:
    """route A' <gamma_sc>, its error, and the json, from a tail_sink output folder."""
    j = json.loads((d / "tail_sink.json").read_text())
    r = j["routes"]["A'"]
    return r["mean_gamma"], r["err"], j


def main() -> int:
    args = sys.argv[1:]
    dof_override = None
    if "--blocks-dof" in args:
        k = args.index("--blocks-dof")
        dof_override = int(args[k + 1])
        del args[k:k + 2]
    w1, w2, p1, p2, st = (Path(a) for a in args)
    g1, e1, _ = g(w1)
    g2, e2, _ = g(w2)
    q1, f1, j1 = g(p1)
    q2, f2, _ = g(p2)
    common = j1["T_ps_err"] / j1["T_ps"] / A                     # the pooled T_ps's share of each half's error
    f1j, f2j = (f1 ** 2 - common ** 2) ** 0.5, (f2 ** 2 - common ** 2) ** 0.5
    s = json.loads((st / "stail_sink.json").read_text())
    rs = s["routes"]["A'"]
    gp, ep, gsc, esc = rs["gamma_perp"], rs["err"], rs["gamma_sc"], rs["gamma_sc_err"]
    r = gsc / gp
    dof = dof_override if dof_override is not None else s["dof"]
    t95 = float(student_t.ppf(0.975, dof))
    print(f"streaming (M = 64): <gamma_perp> = {gp:.4f} +- {ep:.4f}; scalar (20 tails): <gamma_sc> = {gsc:.4f} +- "
          f"{esc:.4f}; r_dir = {r:.3f}; dof {dof}, t = {t95:.3f}")
    rows = []
    for label, a, ea, b, eb in (("each half's T_ps", g1, e1, g2, e2), ("pooled T_ps", q1, f1j, q2, f2j)):
        d, e = a - b, (ea ** 2 + eb ** 2) ** 0.5
        B = abs(d) / e
        print(f"scalar split on {label}: {a:.4f} +- {ea:.4f} (t = 10-55) against {b:.4f} +- {eb:.4f} (t = 60-103); "
              f"Delta = {d:+.4f} +- {e:.4f}, {B:.1f} sigma; Birge ratio {B:.2f}")
        rows.append((label, B))
    for label, B in [("as measured", 1.0)] + [(f"scalar error scaled by the split on {lab}", max(1.0, B)) for lab, B in rows]:
        es = esc * B
        rerr = r * ((es / gsc) ** 2 + (ep / gp) ** 2) ** 0.5
        lo, hi = r - t95 * rerr, r + t95 * rerr
        bound = max(abs(lo - 1), abs(hi - 1))
        pw = {rt: float(norm.cdf((1 - t95 * rerr - rt) / rerr)) for rt in (0.90, 0.93)}
        print(f"{label}: scalar error {es:.4f}; r_dir = {r:.3f} +- {rerr:.3f}, 95% {lo:.3f}-{hi:.3f}, bound {bound:.3f}; "
              f"P(interval excludes 1 | r = 0.90) = {pw[0.90]:.2f}, | r = 0.93) = {pw[0.93]:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
