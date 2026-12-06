"""How many forcing-off tails reach the pass rule of age_sink_match at each N, and what they cost.

sigma_r / r = sqrt( e_S^2 / (3<gamma>)^2 + e_st^2 ), with e_S the relative error of the scalar's S(3) and e_st the
relative block error of the streaming <gamma> over 0..3 tau_A (runs/age_fit_blocks.json). <gamma> = -ln S(3)/3, so a
relative error e_S of S(3) gives a relative error e_S/(3<gamma>) of <gamma>. For n tails:
  route A : e_S^2 = x_A^2 / n,              x_A  the per-tail relative scatter of D(3)/eps
  route A': e_S^2 = x_A'^2 / n + e_T^2,     x_A' that of T_ps D(3)/W0(0), e_T the relative error of T_ps
x_A and x_A' come from the 64^3 pilot (runs/pilot-tails-n64/tail_sink.json) and are assumed to hold at every N.
The match needs sigma_r <= 0.05 at r = 1 (delta = 0.10, two sigma).
"""
import json
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
pilot = json.loads((STUDY / "runs/pilot-tails-n64/tail_sink.json").read_text())
blocks = {v["N"]: v for v in json.loads((STUDY / "runs/age_fit_blocks.json").read_text()).values()}
x = {"A": pilot["per_tail"]["S(3) = D(3)/eps"]["rel_scatter"], "A'": pilot["per_tail"]["T_ps D(3)/W0(0)"]["rel_scatter"]}
e_T = pilot["T_ps_err"] / pilot["T_ps"]
# $ for 90 tau_A of the M = 2 control, measured: 6641 s on an A100 at 128^3 and 59462 s on a B200 at 256^3 (whole-run
# wall time, 6 December), at $2.10-2.20 and $6.25-7.50 an hour. (The launch estimates were $4-11 and $40-50.)
cost90 = {64: (0.0, 0.0), 128: (6641 / 3600 * 2.10, 6641 / 3600 * 2.20), 256: (59462 / 3600 * 6.25, 59462 / 3600 * 7.50)}
COMPILE_H = 0.1                                                    # h of compile and start per Modal call
RATE = {128: 2.15, 256: 6.9}                                       # $/h, A100 40 GB and B200 on Modal (lab/compute.md)
SIG = 0.05


def sigma_r(N: int, route: str, n: float) -> float:
    g, e_st = blocks[N]["mean_gamma"], blocks[N]["err"] / blocks[N]["mean_gamma"]
    e_S2 = x[route] ** 2 / n + (e_T ** 2 if route == "A'" else 0.0)
    return float(np.sqrt(e_S2 / (3 * g) ** 2 + e_st ** 2))


def n_needed(N: int, route: str) -> float:
    g, e_st = blocks[N]["mean_gamma"], blocks[N]["err"] / blocks[N]["mean_gamma"]
    room = (SIG ** 2 - e_st ** 2) * (3 * g) ** 2 - (e_T ** 2 if route == "A'" else 0.0)
    return float("inf") if room <= 0 else float(np.ceil(x[route] ** 2 / room))


print(f"per-tail scatter: A {x['A']:.3f}, A' {x['A\'']:.3f}; e_T = {e_T:.3f}")
for N in (64, 128, 256):
    g = blocks[N]["mean_gamma"]
    print(f"\n{N}^3: <gamma>_st = {g:.3f} (+-{100 * blocks[N]['err'] / g:.1f}%), S(3) = {np.exp(-3 * g):.3f}, "
          f"amplification 1/(3<gamma>) = {1 / (3 * g):.2f}")
    for route in ("A", "A'"):
        n = n_needed(N, route)
        s = ", ".join(f"n={k}: {sigma_r(N, route, k):.3f}" for k in (3, 5, 10, 20))
        line = f"  route {route:2s}: tails for sigma_r <= {SIG}: {n:.0f};  sigma_r {s}"
        if N in RATE and np.isfinite(n):
            lo, hi = cost90[N]
            for L in (4.0, 15.0):
                line += f";  {L:.0f} tau_A tails ${n * (L / 90 * lo + COMPILE_H * RATE[N]):.0f}-{n * (L / 90 * hi + COMPILE_H * RATE[N]):.0f}"
        print(line)
