"""The closure dependence of the streaming free energy's perpendicular sink at 64^3: the difference
Delta = <gamma_perp>(M = 64) - <gamma_perp>(M = 192) over ages 0..3 tau_A (claim C3; check-in of 7 December (4),
decision 2(a)), by each route of code/stail_sink.py (A', A) and by route W (code/stail_route_w.py).

The two cases are independent ensembles (other parents, other tails), so the error of Delta is the two jackknife
errors in quadrature (each already holds its parent's T_st or eps error). The 95% interval is Delta +- t s with t at
the smaller ensemble's jackknife blocks - 1 degrees of freedom, as for r_dir (the judgment call of 7 December, 22:44,
accepted at the check-in of 7 December (4)). "Resolved" when the interval excludes 0.
Usage (from the repository root):
    uv run python studies/05-drain-time/code/closure_diff.py <M = 64 stail_sink dir> <M = 192 stail_sink dir>
        [--labels <first>,<second>] [--shared-parent]
With --labels the two ensembles are named as given (the same difference between any two independent ensembles, such
as the M = 64 tails of two windows of the forced run, check-in of 8 December, decision 2(a)); the default names are
M = 64 and M = 192.
With --shared-parent the two ensembles were normalised by the same forced parent (the same T_st for route A', the same
eps for route A), so that normalisation's error is common to both and cancels in Delta: it is taken out of each
ensemble's error before the quadrature, leaving the jackknife errors (critic on the M = 64 windows, 8 December, point
7). Route W's errors are jackknife errors only, so it is unchanged.
Each dir holds stail_sink.json, and route_w.txt when route W was run there.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from scipy.stats import t as student_t

AGES = 3.0   # tau_A: the ages 0..3 over which <gamma_perp> is averaged (stail_sink.py's A)


def route_w(d: Path) -> tuple[float, float] | None:
    """<gamma_perp> and its error from route W's printout, when present."""
    f = d / "route_w.txt"
    if not f.exists():
        return None
    m = re.search(r"streaming \(\d+ tails\): T = [\d.]+, <gamma_perp> = ([\d.]+) \+- ([\d.]+)", f.read_text())
    return (float(m.group(1)), float(m.group(2))) if m else None


def main() -> int:
    args = sys.argv[1:]
    names = ["M = 64", "M = 192"]
    shared = "--shared-parent" in args
    if shared:
        args.remove("--shared-parent")
    if "--labels" in args:
        k = args.index("--labels")
        names = args[k + 1].split(",")
        del args[k:k + 2]
    d64, d192 = Path(args[0]), Path(args[1])
    n1, n2 = names
    j64, j192 = (json.loads((d / "stail_sink.json").read_text()) for d in (d64, d192))
    dof = min(j64["blocks"], j192["blocks"]) - 1
    t95 = float(student_t.ppf(0.975, dof))
    print(f"{n1}: {len(j64['tails'])} tails in {j64['blocks']} blocks; {n2}: {len(j192['tails'])} tails in "
          f"{j192['blocks']} blocks; dof {dof}, t = {t95:.3f}")
    pairs = {name: ((j64["routes"][name]["gamma_perp"], j64["routes"][name]["err"]),
                    (j192["routes"][name]["gamma_perp"], j192["routes"][name]["err"])) for name in ("A'", "A")}
    if shared:
        if j64["parent"] != j192["parent"]:
            raise SystemExit(f"--shared-parent: the parents differ ({j64['parent']} against {j192['parent']})")
        pr = j64["parent_rates"]
        common = {"A'": pr["T_st_err"] / pr["T_st"] / AGES, "A": pr["eps_err"] / pr["eps"] / AGES}
        pairs = {name: ((g1, (e1 ** 2 - common[name] ** 2) ** 0.5), (g2, (e2 ** 2 - common[name] ** 2) ** 0.5))
                 for name, ((g1, e1), (g2, e2)) in pairs.items()}
        print(f"shared parent: the normalisation's error ({common["A'"]:.4f} in route A', {common['A']:.4f} in route A) "
              "is taken out of each side")
    w64, w192 = route_w(d64), route_w(d192)
    if w64 and w192:
        pairs["W"] = (w64, w192)
    for name, ((g1, e1), (g2, e2)) in pairs.items():
        delta, err = g1 - g2, (e1 ** 2 + e2 ** 2) ** 0.5
        lo, hi = delta - t95 * err, delta + t95 * err
        tag = "resolved" if lo > 0 or hi < 0 else "not resolved"
        print(f"route {name}: <gamma_perp> {g1:.4f} +- {e1:.4f} ({n1}), {g2:.4f} +- {e2:.4f} ({n2}); "
              f"Delta = {delta:+.4f} +- {err:.4f}, 95% {lo:+.4f} to {hi:+.4f}: {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
