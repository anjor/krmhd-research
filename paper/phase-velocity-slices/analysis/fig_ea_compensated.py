#!/usr/bin/env python
"""Figure: the compensated Alfvenic spectrum k_perp^{5/3} E_A(k_perp) at beta_i = 0.3, M = 64, on 64^3, 96^3, 128^3
and 256^3 grid points (third referee read, round 2, item 19).

E_A(k_perp) is the window-averaged Alfvenic energy spectrum that the runs save (ts__EAk in <run>/<run>.npz), with
each shell sum corrected for the number of lattice modes in the shell, exactly as analysis/h1_ea_slopes.py computes
it (its function slopes, key compensated_n53_Ec); this script calls that function and adds nothing to the numbers.
Each curve is divided by its value at k_perp = 4 k_1, and the band marks +-20% about that value, the criterion that
sections 5.1 and 5.6 use for the range over which the compensated spectrum is flat. The script prints, for each run,
the largest k_perp/k_1 up to which the curve stays within the band from k_perp = 2 k_1.

Reads the four runs' .npz and .json files and configs/h1_acceptance.yaml. Writes figures/h1_ea_compensated.{pdf,png}
and nothing else.
Usage (from the repository root):
    uv run python paper/phase-velocity-slices/analysis/fig_ea_compensated.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import figstyle as FS  # noqa: E402
import h1_ea_slopes as EA  # noqa: E402

P = EA.P
RUNS = ("b03_M64", "b03_N96", "b03_N128", "b03_N256")   # labels of h1_ea_slopes.RUNS: beta_i = 0.3, M = 64
K_REF = 4          # normalising shell, k_perp/k_1
BAND = 0.20        # +-20% about the value at K_REF


def compensated(label: str, acc: dict) -> tuple[int, np.ndarray, np.ndarray]:
    """(N, k_perp/k_1, k_perp^{5/3} E_A / its value at K_REF) for one run, from h1_ea_slopes.slopes."""
    d = EA.slopes(EA.RUNS[label], acc)
    c = d["compensated_n53_Ec"]
    k = np.array([int(s) for s in c], dtype=float)
    e = np.array([c[s] for s in c], dtype=float)
    return int(d["N"]), k, e / c[str(K_REF)]


def flat_top(k: np.ndarray, r: np.ndarray) -> int:
    """Largest k_perp/k_1 such that every shell from 2 up to it lies within the band about the value at K_REF."""
    top = 2
    for kk, rr in zip(k, r):
        if kk < 2:
            continue
        if abs(rr - 1.0) > BAND:
            break
        top = int(kk)
    return top


def main() -> int:
    acc = P.load_config("h1_acceptance.yaml")
    curves = [compensated(lab, acc) for lab in RUNS]
    for N, k, r in curves:
        print(f"{N:4d}^3: k_perp^(5/3) E_A within {BAND:.0%} of its value at k_perp = {K_REF} k_1 over "
              f"2 <= k_perp/k_1 <= {flat_top(k, r)}")
    style = FS.style_config()
    pal = style["palette"]
    styles = ("--", ":", "-.", "-")

    def draw(plt):
        fig, a = plt.subplots(1, 1, figsize=(style["single_width_in"], 2.5))
        a.axhspan(1.0 - BAND, 1.0 + BAND, color="0.88", lw=0, zorder=0)
        for (N, k, r), ls, c in zip(curves, styles, pal):
            s = (k >= 1) & (r > 0)
            a.plot(k[s], r[s], ls, color=c, lw=1.1, label=rf"${N}^3$")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(1, 140)
        a.set_ylim(0.02, 2.0)
        a.set_xlabel(r"$k_\perp/k_1$")
        a.set_ylabel(r"$k_\perp^{5/3}E_A(k_\perp)$, normalised")
        a.legend(loc="lower left", frameon=False)
        return fig

    mode = FS.render(draw, "h1_ea_compensated", style)
    print(f"wrote {FS.FIG_DIR / 'h1_ea_compensated'}.pdf/.png ({mode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
